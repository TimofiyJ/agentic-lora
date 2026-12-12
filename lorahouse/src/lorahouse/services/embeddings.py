"""Card and query embeddings (bge-small, 384-d) and the ``embed_card`` job handler (spec §11).

Backends:
    ``fastembed``: ONNX ``BAAI/bge-small-en-v1.5`` on CPU (optional extra ``embed``),
        loaded lazily once per process.
    ``fake``: deterministic feature hashing of word tokens, for tests and dev.

Job contract: ``enqueue(session, "embed_card", {"adapter_id": "<uuid>", "version_id": "<uuid> | null"})``.
The handler embeds the adapter's current card and stores ``adapters.embedding``; it
never changes the adapter status.
"""

import hashlib
import math
import re
import threading
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import structlog
from fastapi import FastAPI
from sqlalchemy.orm import Session

from lorahouse import readiness
from lorahouse.config import Settings, get_settings
from lorahouse.models import EMBEDDING_DIM, Adapter, Job
from lorahouse.worker.registry import PermanentJobError, handler

if TYPE_CHECKING:
    from fastembed import TextEmbedding

log = structlog.get_logger(__name__)

EMBED_CARD_KIND = "embed_card"
LEGACY_EMBED_KIND = "embed"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Turns card and query text into unit-length vectors of ``dim`` floats."""

    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed card texts."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (with the model's query instruction, if any)."""
        ...

    def ready(self) -> bool:
        """Load the model if needed and report whether it can embed."""
        ...


class FakeEmbedder:
    """Deterministic hashing embedder: cosine roughly tracks shared words.

    Args:
        dim: Vector size.
    """

    name = "fake-hashing"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed card texts."""
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query (no instruction prefix)."""
        return self._vector(text)

    def ready(self) -> bool:
        """Always ready."""
        return True


class FastEmbedEmbedder:
    """``fastembed`` ONNX backend; the model loads on first use.

    Args:
        model_name: fastembed model id, e.g. ``BAAI/bge-small-en-v1.5``.
        query_prefix: Instruction prepended to queries (bge retrieval prefix).
    """

    dim = EMBEDDING_DIM

    def __init__(self, model_name: str, query_prefix: str = BGE_QUERY_PREFIX) -> None:
        self.name = model_name
        self.query_prefix = query_prefix if "bge" in model_name.lower() else ""
        self._model: "TextEmbedding | None" = None
        self._lock = threading.Lock()

    def _load(self) -> "TextEmbedding":
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from fastembed import TextEmbedding
                    except ImportError as exc:
                        raise RuntimeError("fastembed is not installed; install the 'embed' extra") from exc
                    log.info("embed_model_loading", model=self.name)
                    self._model = TextEmbedding(model_name=self.name)
        return self._model

    def _run(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for arr in self._load().embed(list(texts)):
            vec = [float(x) for x in arr]
            if len(vec) != self.dim:
                raise RuntimeError(f"{self.name} returned {len(vec)} dims, expected {self.dim}")
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed card texts (fastembed truncates at 512 tokens)."""
        return self._run(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with the bge retrieval instruction."""
        return self._run([self.query_prefix + text])[0]

    def ready(self) -> bool:
        """Load the model (blocking on first call)."""
        self._load()
        return True


_cache: dict[tuple[str, str], Embedder] = {}
_cache_lock = threading.Lock()
_override: Embedder | None = None


def use_embedder(embedder: Embedder | None) -> None:
    """Force every caller in this process to use ``embedder`` (None restores settings-based selection).

    Args:
        embedder: The embedder to use, e.g. a :class:`FakeEmbedder` in tests.
    """
    global _override
    _override = embedder


def get_embedder(settings: Settings | None = None) -> Embedder:
    """Return the process-wide embedder for the configured backend and model.

    Args:
        settings: Settings; read from the environment when omitted.

    Returns:
        A cached embedder (the override from :func:`use_embedder`, if set).
    """
    if _override is not None:
        return _override
    settings = settings or get_settings()
    key = (settings.embed_backend, settings.embed_model)
    with _cache_lock:
        embedder = _cache.get(key)
        if embedder is None:
            embedder = FakeEmbedder() if settings.embed_backend == "fake" else FastEmbedEmbedder(settings.embed_model)
            _cache[key] = embedder
    return embedder


def card_text(adapter: Adapter) -> str:
    """Build the text embedded for an adapter card (spec §11).

    Description, tags and avoid_when are deliberately left out; they feed lexical search.

    Args:
        adapter: The adapter.

    Returns:
        ``"{summary}\\nUse when: {a; b}\\nExamples: {x | y}"``.
    """
    use_when = "; ".join(adapter.card_use_when or [])
    examples = " | ".join(adapter.card_example_inputs or [])
    return f"{adapter.card_capability_summary}\nUse when: {use_when}\nExamples: {examples}"


def embed_adapter(adapter: Adapter, embedder: Embedder | None = None) -> None:
    """Compute and set ``adapter.embedding`` from its current card (caller flushes/commits).

    Args:
        adapter: The adapter to embed.
        embedder: Embedder; the process default when omitted.
    """
    embedder = embedder or get_embedder()
    adapter.embedding = embedder.embed_documents([card_text(adapter)])[0]


@handler(EMBED_CARD_KIND)
def handle_embed_card(session: Session, job: Job) -> None:
    """Worker handler for ``embed_card`` (payload ``{"adapter_id", "version_id"}``).

    Args:
        session: Transaction the worker commits on success.
        job: The claimed job.

    Raises:
        PermanentJobError: If the payload is malformed or the adapter is gone.
    """
    payload = job.payload or {}
    try:
        adapter_id = uuid.UUID(str(payload["adapter_id"]))
    except (KeyError, ValueError) as exc:
        raise PermanentJobError(f"invalid embed_card payload: {payload!r}") from exc
    adapter = session.get(Adapter, adapter_id)
    if adapter is None:
        raise PermanentJobError(f"adapter {adapter_id} not found")
    embed_adapter(adapter)
    session.flush()
    log.info("card_embedded", adapter_id=str(adapter_id), card_revision=adapter.card_revision)


handler(LEGACY_EMBED_KIND)(handle_embed_card)


def _embeddings_ready(app: FastAPI) -> bool:
    return get_embedder(app.state.settings).ready()


readiness.register_check("embeddings", _embeddings_ready)
