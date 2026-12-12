"""Live search with the real fastembed bge-small model (``LH_LIVE=1``; needs the ``embed`` extra and a model download)."""

import os

import pytest

from lorahouse.services import embeddings
from tests.helpers import seed_listed_adapter

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("LH_LIVE") != "1", reason="set LH_LIVE=1 to run live tests"),
]

CARDS = {
    "medical-qa": ("medical", "Answers medical questions about symptoms, diseases, medications and treatment.",
                   ["patient asks about a drug dosage", "differential diagnosis from symptoms"],
                   ["What are common side effects of metformin?", "Which tests confirm iron deficiency anemia?"]),
    "sql-writer": ("code", "Translates natural-language questions plus a schema into one SQL query.",
                   ["question answerable from relational tables"],
                   ["How many orders did each customer place last month?", "List employees hired after 2020"]),
    "contract-summarizer": ("legal", "Summarizes legal contracts into the key obligations and termination clauses.",
                            ["a long contract needs a short brief"],
                            ["Summarize this NDA", "What are the termination terms of this lease?"]),
    "python-coder": ("code", "Writes and fixes Python functions with type hints and docstrings.",
                     ["user wants a Python implementation"], ["Write a function to dedupe a list", "Fix this KeyError"]),
}


@pytest.fixture
def real_embedder():  # type: ignore[no-untyped-def]
    pytest.importorskip("fastembed")
    real = embeddings.FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
    embeddings.use_embedder(real)
    yield real
    embeddings.use_embedder(embeddings.FakeEmbedder())


def test_clinical_query_ranks_medical_first(client, app, settings, db_session, make_user, real_embedder) -> None:
    owner = make_user()
    for name, (domain, summary, use_when, examples) in CARDS.items():
        seed_listed_adapter(db_session, owner, name, summary=summary, domains=[domain], use_when=use_when,
                            examples=examples)
    db_session.commit()
    app.state.settings = settings.model_copy(update={"embed_backend": "fastembed"})
    items = client.get("/v1/adapters", params={"q": "answer clinical questions"}).json()["items"]
    assert items and items[0]["ref"] == "curated/medical-qa@1"
    assert items[0]["score"]["cosine"] >= settings.min_similarity
    sql = client.get("/v1/adapters", params={"q": "write a database query for monthly revenue"}).json()["items"]
    assert sql[0]["ref"] == "curated/sql-writer@1"
