"""GET /v1/adapters and GET /v1/adapters/{ns}/{name} over HTTP against pgvector, with the fake embedder."""

import pytest
from sqlalchemy import text

from lorahouse.models.enums import AdapterStatus, VersionStatus
from lorahouse.models.server_profile import ServerProfile
from tests.helpers import ATTN_MLP, LLAMA, assert_envelope, bearer, seed_listed_adapter

SQL_SUMMARY = "Translates natural language questions plus a schema into one SQL query."
MED_SUMMARY = "Answers clinical and medical questions about symptoms, drugs and diagnoses."
LEGAL_SUMMARY = "Summarizes legal contracts and court opinions into short plain briefs."


@pytest.fixture
def tune(app, settings):  # type: ignore[no-untyped-def]
    """Override ranking settings for this app: ``tune(min_similarity=0.1)``."""

    def _tune(**changes):  # type: ignore[no-untyped-def]
        app.state.settings = settings.model_copy(update={"min_similarity": 0.0, **changes})
        return app.state.settings

    _tune()
    return _tune


@pytest.fixture
def catalog(db_session, make_user):  # type: ignore[no-untyped-def]
    owner = make_user()
    seed = lambda name, **kw: seed_listed_adapter(db_session, owner, name, **kw)[0]  # noqa: E731
    data = {
        "owner": owner,
        "sql": seed(
            "qwen25-sql", summary=SQL_SUMMARY, task="text-to-sql", domains=["code"], tags=["sql", "postgres"],
            use_when=["user asks a question answerable from relational tables"],
            examples=["How many orders per customer? schema: orders(id, customer_id)", "list users older than 30"],
            version={"r": 32, "target_modules": ATTN_MLP}, eval={"value": 0.61, "base_value": 0.49},
        ),
        "med": seed(
            "qwen25-medical", summary=MED_SUMMARY, task="question-answering", domains=["medical"],
            tags=["clinical"], license="Apache-2.0", use_when=["clinical questions", "drug interactions"],
            examples=["what are symptoms of anemia", "can ibuprofen be taken with warfarin"],
            description="A medical assistant adapter tuned on clinical notes and USMLE style vignettes. " * 2,
        ),
        "legal": seed(
            "qwen25-legal", summary=LEGAL_SUMMARY, task="summarization", domains=["legal"], tags=["contracts"],
            license="CC-BY-NC-4.0", license_commercial=False, version={"r": 64},
            eval={"value": 0.2, "value_min": 0, "value_max": 1, "higher_is_better": False},
        ),
        "llama": seed(
            "llama-med", summary="Answers medical questions for the Llama base model.", base_model=LLAMA,
            task="question-answering", domains=["medical"], use_when=["clinical questions"],
        ),
        "huge": seed("qwen25-huge", summary="A very high rank general chat adapter.", task="chat",
                     version={"r": 256}),
        "unlisted": seed("qwen25-old-sql", summary=SQL_SUMMARY, task="text-to-sql", status=AdapterStatus.unlisted,
                         unlist_reason="superseded"),
        "pending": seed("qwen25-pending-sql", summary=SQL_SUMMARY, task="text-to-sql",
                        status=AdapterStatus.pending_review),
    }
    db_session.commit()
    return data


def refs(resp) -> list[str]:  # type: ignore[no-untyped-def]
    assert resp.status_code == 200, resp.text
    return [item["ref"] for item in resp.json()["items"]]


def test_query_ranks_relevant_first_with_breakdown(client, catalog, tune) -> None:
    s = tune(min_similarity=0.0)
    body = client.get("/v1/adapters", params={"q": "translate a question into a SQL query over a schema"}).json()
    items = body["items"]
    assert items[0]["ref"] == "curated/qwen25-sql@1"
    listed = {"curated/qwen25-sql@1", "curated/qwen25-medical@1", "curated/qwen25-legal@1", "curated/llama-med@1",
              "curated/qwen25-huge@1"}
    assert {i["ref"] for i in items} <= listed
    top = items[0]
    assert top["score"]["similarity"] == 1.0
    assert top["eval"] == {"metric": "acc", "dataset": "bench", "value": 0.61, "delta_vs_base": pytest.approx(0.12),
                           "source": "self_reported"}
    assert top["score"]["eval"] == pytest.approx(0.5 * 0.61 + 0.5 * (0.5 + 0.12))
    assert top["card"]["trust"] == "untrusted_user_content" and top["compat"] is None
    for item in items:
        sc = item["score"]
        assert 0 <= sc["similarity"] <= 1 and 0 <= sc["lexical"] <= 1
        expected = s.rank_w_sim * sc["similarity"] + s.rank_w_lex * sc["lexical"] + s.rank_w_eval * sc["eval"]
        assert sc["total"] == pytest.approx(expected, abs=1e-5)
    assert [i["score"]["total"] for i in items] == sorted((i["score"]["total"] for i in items), reverse=True)
    no_eval = next(i for i in items if i["ref"] == "curated/qwen25-medical@1")
    assert no_eval["eval"] is None and no_eval["score"]["eval"] == pytest.approx(s.eval_default)
    lower_better = next(i for i in items if i["ref"] == "curated/qwen25-legal@1")
    assert lower_better["score"]["eval"] == pytest.approx(0.8)


def test_lexical_signal_from_description_and_tags(client, catalog, tune) -> None:
    items = client.get("/v1/adapters", params={"q": "usmle vignettes"}).json()["items"]
    med = next(i for i in items if i["ref"] == "curated/qwen25-medical@1")
    assert med["score"]["lexical"] == 1.0
    assert all(i["score"]["lexical"] == 0.0 for i in items if i is not med)


def test_min_similarity_cuts_unrelated_results(client, catalog, tune) -> None:
    tune(min_similarity=0.3)
    assert refs(client.get("/v1/adapters", params={"q": "zebra volcano trumpet"})) == []
    hits = refs(client.get("/v1/adapters", params={"q": "clinical questions about drug interactions"}))
    assert hits[0] == "curated/qwen25-medical@1"
    assert all(i["score"]["cosine"] >= 0.3 for i in
               client.get("/v1/adapters", params={"q": "clinical questions about drug interactions"}).json()["items"])


def test_weights_come_from_settings(client, catalog, tune) -> None:
    tune(rank_w_sim=0.0, rank_w_lex=0.0, rank_w_eval=0.3)
    items = client.get("/v1/adapters", params={"q": "clinical questions"}).json()["items"]
    assert items[0]["ref"] == "curated/qwen25-legal@1"
    assert all(i["score"]["total"] == pytest.approx(0.3 * i["score"]["eval"]) for i in items)


def test_browse_without_query(client, db_session, catalog, tune) -> None:
    items = client.get("/v1/adapters").json()["items"]
    assert [i["ref"] for i in items] == [
        "curated/qwen25-legal@1", "curated/qwen25-sql@1",
        "curated/llama-med@1", "curated/qwen25-huge@1", "curated/qwen25-medical@1",
    ]
    assert all(i["score"]["similarity"] is None and i["score"]["lexical"] is None for i in items)
    assert all(i["score"]["total"] == i["score"]["eval"] for i in items)
    by_name = refs(client.get("/v1/adapters", params={"sort": "name"}))
    assert by_name == sorted(by_name)
    db_session.execute(
        text("UPDATE adapter_versions SET created_at = now() + interval '1 day' WHERE adapter_id = :id"),
        {"id": catalog["huge"].id},
    )
    newest = refs(client.get("/v1/adapters", params={"sort": "newest"}))
    assert newest[0] == "curated/qwen25-huge@1"


@pytest.mark.parametrize(
    "params,expected",
    [
        ({"base_model": LLAMA}, {"llama-med"}),
        ({"base_model": LLAMA.lower()}, {"llama-med"}),
        ({"task": "question-answering"}, {"qwen25-medical", "llama-med"}),
        ({"domain": ["legal", "code"]}, {"qwen25-legal", "qwen25-sql"}),
        ({"tag": ["sql", "postgres"]}, {"qwen25-sql"}),
        ({"tag": ["sql", "nope"]}, set()),
        ({"license": ["Apache-2.0", "CC-BY-NC-4.0"]}, {"qwen25-medical", "qwen25-legal"}),
        ({"commercial": "true", "task": "summarization"}, set()),
        ({"rank_min": 32, "rank_max": 64}, {"qwen25-sql", "qwen25-legal"}),
        ({"rank_min": 128}, {"qwen25-huge"}),
    ],
)
def test_filters(client, catalog, tune, params, expected) -> None:
    got = {r.split("/")[1].split("@")[0] for r in refs(client.get("/v1/adapters", params=params))}
    assert got == expected
    with_q = {r.split("/")[1].split("@")[0] for r in refs(client.get("/v1/adapters", params={**params, "q": "questions"}))}
    assert with_q <= expected


def test_only_listed_adapters_are_searchable(client, catalog, tune) -> None:
    all_refs = refs(client.get("/v1/adapters", params={"q": SQL_SUMMARY, "limit": 50}))
    assert "curated/qwen25-old-sql@1" not in all_refs and "curated/qwen25-pending-sql@1" not in all_refs


@pytest.mark.parametrize(
    "params,code",
    [
        ({"rank_min": 64, "rank_max": 8}, "invalid_filter"),
        ({"task": "astrology"}, "invalid_filter"),
        ({"domain": ["astrology"]}, "invalid_filter"),
        ({"cursor": "!!not-a-cursor"}, "invalid_filter"),
    ],
)
def test_invalid_filters(client, catalog, params, code) -> None:
    assert_envelope(client.get("/v1/adapters", params=params), 400, code)


@pytest.mark.parametrize("q", [None, "medical clinical sql legal chat adapter questions"])
def test_pagination_walks_every_result_once(client, catalog, tune, q) -> None:
    full = refs(client.get("/v1/adapters", params={"q": q, "limit": 50}))
    assert len(full) == 5
    seen: list[str] = []
    cursor = None
    while True:
        body = client.get("/v1/adapters", params={"q": q, "limit": 2, "cursor": cursor}).json()
        seen += [i["ref"] for i in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break
    assert seen == full


def test_latest_valid_version_is_searched(client, db_session, catalog, tune) -> None:
    from lorahouse.models import AdapterVersion

    v1 = db_session.query(AdapterVersion).filter_by(adapter_id=catalog["sql"].id).one()
    db_session.add(AdapterVersion(
        adapter_id=catalog["sql"].id, version=2, status=VersionStatus.validating, ingest_source="register",
        hf_repo_id="seed/repo", hf_subfolder="sql/v2", created_by=v1.created_by,
    ))
    db_session.flush()
    item = client.get("/v1/adapters", params={"task": "text-to-sql"}).json()["items"][0]
    assert item["ref"] == "curated/qwen25-sql@1" and item["rank"] == 32


def test_profile_filter_and_verdicts(client, db_session, catalog, make_api_key, make_user, tune) -> None:
    profile = ServerProfile(
        owner_id=catalog["owner"].id, name="vast", base_model="Qwen/Qwen2.5-7B-Instruct", max_lora_rank=64,
        max_loras=4, supported_target_modules=ATTN_MLP, controller_url="http://c:8001", runner_adapters_dir="/d",
        vllm_adapters_dir="/d", adapters_yaml_path="/a.yaml",
    )
    db_session.add(profile)
    db_session.flush()
    _, key = make_api_key(catalog["owner"], scopes=["read"])
    resp = client.get("/v1/adapters", params={"profile": str(profile.id)}, headers=bearer(key))
    by_ref = {i["ref"]: i["compat"] for i in resp.json()["items"]}
    assert set(by_ref) == {"curated/qwen25-sql@1", "curated/qwen25-medical@1", "curated/qwen25-legal@1"}
    assert by_ref["curated/qwen25-sql@1"] == {"profile": str(profile.id), "result": "pass", "reasons": []}
    q_refs = refs(client.get("/v1/adapters", params={"profile": str(profile.id), "q": "clinical"}, headers=bearer(key)))
    assert set(q_refs) <= set(by_ref)

    _, other_key = make_api_key(make_user(), scopes=["read"])
    assert_envelope(client.get("/v1/adapters", params={"profile": str(profile.id)}, headers=bearer(other_key)),
                    404, "profile_not_found")
    assert_envelope(client.get("/v1/adapters", params={"profile": str(profile.id)}), 404, "profile_not_found")


def test_detail(client, catalog, make_api_key) -> None:
    body = client.get("/v1/adapters/curated/qwen25-sql").json()
    assert body["ref"] == "curated/qwen25-sql@1" and body["rank"] == 32 and body["status"] == "listed"
    assert body["owner"] == catalog["owner"].hf_username
    assert body["card"]["example_inputs"][1] == "list users older than 30"
    assert body["card"]["trust"] == "untrusted_user_content" and body["trust"] == "untrusted_user_content"
    assert body["license_flags"] == {"commercial": True, "derivatives": False, "attribution": False}
    assert [v["version"] for v in body["versions"]] == [1] and body["versions"][0]["status"] == "valid"
    assert body["eval"]["value"] == 0.61 and body["card_revision"] == 1


def test_detail_visibility(client, catalog, make_api_key, make_user) -> None:
    unlisted = client.get("/v1/adapters/curated/qwen25-old-sql").json()
    assert unlisted["status"] == "unlisted" and unlisted["unlist_reason"] is None
    _, owner_key = make_api_key(catalog["owner"], scopes=["read"])
    assert client.get("/v1/adapters/curated/qwen25-old-sql", headers=bearer(owner_key)).json()["unlist_reason"] == "superseded"
    assert_envelope(client.get("/v1/adapters/curated/qwen25-pending-sql"), 404, "not_found")
    _, stranger_key = make_api_key(make_user(), scopes=["read"])
    assert_envelope(client.get("/v1/adapters/curated/qwen25-pending-sql", headers=bearer(stranger_key)), 404)
    assert client.get("/v1/adapters/curated/qwen25-pending-sql", headers=bearer(owner_key)).status_code == 200
    assert_envelope(client.get("/v1/adapters/curated/nope"), 404, "not_found")
