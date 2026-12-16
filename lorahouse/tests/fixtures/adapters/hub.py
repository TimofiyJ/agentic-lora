"""In-memory fake of the Hugging Face Hub HTTP API, installed as ``huggingface_hub``'s HTTP transport.

Covers what LoRA House calls: ``model_info`` (with ``blobs``), ``resolve`` with
``Range`` reads, ``create_repo``, ``preupload`` and ``commit``.
"""

import base64
import hashlib
import json
import re
import secrets
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx2
from huggingface_hub import set_client_factory
from huggingface_hub.utils._http import default_client_factory

ENDPOINT = "https://hub.test"


@dataclass
class FakeRepo:
    """One model repo at a single commit."""

    sha: str
    files: dict[str, bytes]
    sizes: dict[str, int] = field(default_factory=dict)
    card: dict[str, Any] = field(default_factory=dict)
    private: bool = False
    gated: bool | str = False


@dataclass
class FakeHub:
    """Fake Hub; ``fail`` maps a URL regex to a list of statuses to return first."""

    repos: dict[str, FakeRepo] = field(default_factory=dict)
    requests: list[httpx2.Request] = field(default_factory=list)
    created: list[dict[str, Any]] = field(default_factory=list)
    commits: list[dict[str, Any]] = field(default_factory=list)
    fail: dict[str, list[int]] = field(default_factory=dict)

    def add(self, repo_id: str, files: dict[str, bytes], **kwargs: Any) -> FakeRepo:
        """Add (or replace) a repo; returns it with a fresh SHA unless ``sha`` is given."""
        repo = FakeRepo(sha=kwargs.pop("sha", secrets.token_hex(20)), files=dict(files), **kwargs)
        self.repos[repo_id] = repo
        return repo

    def add_folder(self, repo_id: str, subfolder: str | None, files: dict[str, bytes], **kwargs: Any) -> FakeRepo:
        """Add a repo whose adapter lives in ``subfolder``; header-only safetensors get their declared size."""
        from tests.fixtures.adapters.factory import declared_size

        prefix = f"{subfolder}/" if subfolder else ""
        sizes = kwargs.pop("sizes", {})
        weights = files.get("adapter_model.safetensors")
        if weights is not None and len(weights) > 8:
            try:
                sizes.setdefault(prefix + "adapter_model.safetensors", declared_size(weights))
            except (ValueError, KeyError):
                pass
        return self.add(repo_id, {prefix + k: val for k, val in files.items()}, sizes=sizes, **kwargs)

    def paths(self) -> list[str]:
        """Request lines seen so far, e.g. ``GET /api/models/a/b`` (with Range when present)."""
        return [
            f"{r.method} {r.url.path}" + (f" [{r.headers['range']}]" if "range" in r.headers else "")
            for r in self.requests
        ]

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        url = str(request.url)
        for pattern, statuses in self.fail.items():
            if statuses and re.search(pattern, url):
                return httpx2.Response(statuses.pop(0), json={"error": "injected failure"})
        path = request.url.path
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)(?:/revision/([^/]+))?", path):
            return self._model_info(m.group(1), m.group(2), "blobs" in request.url.params)
        if m := re.fullmatch(r"/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", path):
            return self._resolve(m.group(1), m.group(2), m.group(3), request.headers.get("range"))
        if path == "/api/repos/create" and request.method == "POST":
            return self._create(json.loads(request.content))
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)/preupload/([^/]+)", path):
            files = json.loads(request.content)["files"]
            return httpx2.Response(200, json={"files": [{"path": f["path"], "uploadMode": "regular", "shouldIgnore": False} for f in files]})
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)/commit/([^/]+)", path):
            return self._commit(m.group(1), request.content)
        return httpx2.Response(500, json={"error": f"fake hub: unhandled {request.method} {path}"})

    def _missing(self, code: str) -> httpx2.Response:
        return httpx2.Response(404, headers={"X-Error-Code": code}, json={"error": code})

    def _model_info(self, repo_id: str, revision: str | None, blobs: bool) -> httpx2.Response:
        repo = self.repos.get(repo_id)
        if repo is None or repo.private:
            return httpx2.Response(401, headers={"X-Error-Code": "RepoNotFound"}, json={"error": "Repository not found"})
        if revision not in (None, "main", repo.sha):
            return self._missing("RevisionNotFound")
        siblings = []
        for name, data in sorted(repo.files.items()):
            size = repo.sizes.get(name, len(data))
            entry: dict[str, Any] = {"rfilename": name}
            if blobs:
                entry.update(size=size, blobId=hashlib.sha1(data).hexdigest())
                if name.endswith(".safetensors"):
                    entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest(), "size": size, "pointerSize": 134}
            siblings.append(entry)
        return httpx2.Response(200, json={
            "_id": repo.sha[:24], "id": repo_id, "modelId": repo_id, "author": repo_id.split("/")[0], "sha": repo.sha,
            "private": repo.private, "gated": repo.gated, "disabled": False, "tags": [], "downloads": 0, "likes": 0,
            "library_name": "peft", "cardData": repo.card, "siblings": siblings,
            "lastModified": "2026-01-01T00:00:00.000Z", "createdAt": "2026-01-01T00:00:00.000Z",
        })  # fmt: skip

    def _resolve(self, repo_id: str, revision: str, filename: str, range_header: str | None) -> httpx2.Response:
        repo = self.repos.get(repo_id)
        if repo is None or repo.private:
            return httpx2.Response(401, headers={"X-Error-Code": "RepoNotFound"})
        if revision not in ("main", repo.sha):
            return self._missing("RevisionNotFound")
        if filename not in repo.files:
            return self._missing("EntryNotFound")
        data = repo.files[filename]
        if range_header and (m := re.fullmatch(r"bytes=(\d+)-(\d+)", range_header)):
            start, end = int(m.group(1)), int(m.group(2))
            return httpx2.Response(206, content=data[start : end + 1])
        return httpx2.Response(200, content=data)

    def _create(self, body: dict[str, Any]) -> httpx2.Response:
        repo_id = f"{body.get('organization') or 'me'}/{body['name']}"
        self.created.append(body)
        if repo_id in self.repos:
            return httpx2.Response(409, json={"error": "You already created this model repo", "url": f"{ENDPOINT}/{repo_id}"})
        self.repos[repo_id] = FakeRepo(sha=secrets.token_hex(20), files={}, private=bool(body.get("private")) or body.get("visibility") == "private")
        return httpx2.Response(200, json={"url": f"{ENDPOINT}/{repo_id}", "name": repo_id})

    def _commit(self, repo_id: str, raw: bytes) -> httpx2.Response:
        repo = self.repos.setdefault(repo_id, FakeRepo(sha="0" * 40, files={}))
        lines = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        files: dict[str, bytes] = {}
        for line in lines:
            if line.get("key") == "file":
                value = line["value"]
                files[value["path"]] = base64.b64decode(value["content"])
        repo.files.update(files)
        repo.sha = secrets.token_hex(20)
        self.commits.append({"repo": repo_id, "files": files, "header": lines[0].get("value", {}), "oid": repo.sha})
        return httpx2.Response(200, json={"commitUrl": f"{ENDPOINT}/{repo_id}/commit/{repo.sha}", "commitOid": repo.sha, "pullRequestUrl": None})


@contextmanager
def installed(hub: FakeHub) -> Iterator[FakeHub]:
    """Route every ``huggingface_hub`` request (and LoRA House range reads) to ``hub``."""
    set_client_factory(lambda: httpx2.Client(transport=httpx2.MockTransport(hub), follow_redirects=True))
    try:
        yield hub
    finally:
        set_client_factory(default_client_factory)
