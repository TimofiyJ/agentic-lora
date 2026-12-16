"""POST /v1/compat verdicts and SQL/Python parity (search with a profile vs /v1/compat), over HTTP."""

import pytest

from lorahouse.models import ServerProfile
from lorahouse.models.enums import AdapterStatus
from tests.helpers import (
    ATTN_MLP,
    LLAMA,
    QWEN,
    assert_envelope,
    bearer,
    seed_listed_adapter,
)

INLINE = {"base_model": QWEN, "max_lora_rank": 64, "max_loras": 4, "supported_target_modules": ATTN_MLP}
BNB_ALIAS = "unsloth/qwen2.5-7b-instruct-bnb-4bit"

VARIANTS: dict[str, dict] = {
    "ok-attn": {"version": {"r": 16, "target_modules": ["q_proj", "v_proj"]}},
    "ok-full": {"version": {"r": 64, "target_modules": ATTN_MLP}},
    "llama": {"base_model": LLAMA},
    "rank-256": {"version": {"r": 256}},
    "rank-128": {"version": {"r": 128}},
    "dora": {"version": {"use_dora": True}},
    "lm-head": {"version": {"has_non_lora_tensors": True}},
    "mts": {"version": {"modules_to_save": ["lm_head"]}},
    "fused": {"version": {"target_modules": ["qkv_proj", "o_proj"]}},
    "regex": {"version": {"target_modules": [".*proj"], "config_json": {"target_modules": ".*proj"}}},
    "biased": {"version": {"bias": "lora_only"}},
    "revision": {"version": {"base_revision": "abc123"}},
    "big": {"version": {"size_bytes": 5_000_000}},
    "passthrough": {"version": {"r": 0, "target_modules": []}},
}


@pytest.fixture
def owner(make_user):  # type: ignore[no-untyped-def]
    return make_user()


@pytest.fixture
def variants(db_session, owner):  # type: ignore[no-untyped-def]
    for name, kw in VARIANTS.items():
        seed_listed_adapter(db_session, owner, f"v-{name}", **{k: (dict(v) if isinstance(v, dict) else v)
                                                              for k, v in kw.items()})
    db_session.commit()
    return {name: f"curated/v-{name}@1" for name in VARIANTS}


def compat(client, refs, headers=None, **body):  # type: ignore[no-untyped-def]
    resp = client.post("/v1/compat", json={"adapters": refs, **body}, headers=headers or {})
    assert resp.status_code == 200, resp.text
    return resp.json()


def verdicts(body) -> dict[str, tuple[str, list[str]]]:  # type: ignore[no-untyped-def]
    return {r["ref"]: (r["result"], [x["code"] for x in r["reasons"]]) for r in body["results"]}


def test_verdicts_inline_profile(client, variants) -> None:
    body = compat(client, list(variants.values()), profile={**INLINE, "base_revision": "main",
                                                           "max_adapter_bytes": 1_000_000})
    got = {name: verdicts(body)[ref] for name, ref in variants.items()}
    assert got["ok-attn"] == ("pass", [])
    assert got["ok-full"] == ("pass", [])
    assert got["llama"] == ("fail", ["base_model_mismatch"])
    assert got["rank-256"] == ("fail", ["rank_exceeds_max"])
    assert got["rank-128"] == ("fail", ["rank_exceeds_max"])
    assert got["dora"] == ("fail", ["dora_unsupported"])
    assert got["lm-head"] == ("fail", ["non_lora_tensors"])
    assert got["mts"] == ("fail", ["modules_to_save_unsupported"])
    assert got["fused"] == ("fail", ["target_module_unsupported"])
    assert got["regex"] == ("warn", ["target_modules_unverifiable"])
    assert got["biased"] == ("warn", ["lora_bias_requires_flag"])
    assert got["revision"] == ("warn", ["base_revision_mismatch"])
    assert got["big"] == ("fail", ["too_large"])
    assert got["passthrough"] == ("pass", [])
    pool = body["pool_level"]
    assert pool["count"] == len(VARIANTS) - 1 and pool["max_loras"] == 4
    assert pool["fits_max_loras"] is False and pool["single_base_model"] is False
    assert [r["code"] for r in pool["reasons"]] == ["exceeds_max_loras"]


def test_spec_examples(client, variants) -> None:
    body = compat(client, [variants["ok-full"], variants["llama"]], profile=INLINE)
    res = {r["ref"]: r for r in body["results"]}
    assert res[variants["ok-full"]]["result"] == "pass"
    assert res[variants["llama"]]["reasons"] == [
        {"code": "base_model_mismatch", "message": f"{LLAMA} != {QWEN}"}
    ]
    assert body["pool_level"] == {"fits_max_loras": True, "count": 2, "max_loras": 4, "single_base_model": False,
                                  "reasons": []}
    rank = compat(client, [variants["rank-256"]], profile=INLINE)["results"][0]
    assert rank["reasons"] == [{"code": "rank_exceeds_max", "message": "r=256 > max_lora_rank=64"}]
    fused = compat(client, [variants["fused"]], profile=INLINE)["results"][0]
    assert fused["reasons"][0]["message"] == "unsupported target modules: qkv_proj"


def test_no_module_list_warns(client, variants) -> None:
    body = compat(client, [variants["ok-attn"], variants["fused"]],
                  profile={"base_model": QWEN, "max_lora_rank": 64, "max_loras": 4})
    assert {r["result"] for r in body["results"]} == {"warn"}
    assert all(r["reasons"][0]["code"] == "target_modules_unverifiable" for r in body["results"])


def test_ref_resolution(client, db_session, owner, variants) -> None:
    from lorahouse.models import AdapterVersion

    v1 = db_session.query(AdapterVersion).filter_by(hf_subfolder="v-ok-attn/v1").one()
    db_session.add(AdapterVersion(
        adapter_id=v1.adapter_id, version=2, status="valid", ingest_source="register", hf_repo_id="seed/repo",
        hf_revision="b" * 40, hf_subfolder="v-ok-attn/v2", peft_type="LORA", r=256, lora_alpha=16,
        target_modules=["q_proj"], base_model_name_or_path=QWEN, safetensors_sha256="c" * 64, size_bytes=1,
        tensor_count=2, dtype="F16", config_json={}, created_by=owner.id,
    ))
    db_session.commit()
    body = compat(client, ["curated/v-ok-attn@1", "curated/v-ok-attn", "curated/v-ok-attn@latest"], profile=INLINE)
    assert [r["result"] for r in body["results"]] == ["pass", "fail", "fail"]
    assert_envelope(client.post("/v1/compat", json={"adapters": ["curated/v-ok-attn@9"], "profile": INLINE}), 404)
    assert_envelope(client.post("/v1/compat", json={"adapters": ["curated/missing"], "profile": INLINE}), 404)
    assert_envelope(client.post("/v1/compat", json={"adapters": ["Bad Ref"], "profile": INLINE}), 400, "invalid_ref")


def test_unreviewed_adapters_hidden_from_strangers(client, db_session, owner, make_user, make_api_key) -> None:
    seed_listed_adapter(db_session, owner, "pending-one", status=AdapterStatus.pending_review)
    db_session.commit()
    assert_envelope(client.post("/v1/compat", json={"adapters": ["curated/pending-one"], "profile": INLINE}), 404)
    _, key = make_api_key(owner, scopes=["read"])
    assert compat(client, ["curated/pending-one"], headers=bearer(key), profile=INLINE)["results"][0]["result"] == "pass"


def test_profile_choice_errors(client, variants, owner, make_user, make_api_key, db_session) -> None:
    profile = _profile(db_session, owner)
    both = {"adapters": [variants["ok-attn"]], "profile": INLINE, "profile_id": str(profile.id)}
    assert_envelope(client.post("/v1/compat", json=both), 400, "invalid_request")
    assert_envelope(client.post("/v1/compat", json={"adapters": [variants["ok-attn"]]}), 400, "invalid_request")
    by_id = {"adapters": [variants["ok-attn"]], "profile_id": str(profile.id)}
    assert_envelope(client.post("/v1/compat", json=by_id), 404, "profile_not_found")
    _, stranger = make_api_key(make_user(), scopes=["read"])
    assert_envelope(client.post("/v1/compat", json=by_id, headers=bearer(stranger)), 404, "profile_not_found")
    _, mine = make_api_key(owner, scopes=["read"])
    assert compat(client, [variants["ok-attn"]], headers=bearer(mine), profile_id=str(profile.id))["results"][0][
        "result"] == "pass"


def _profile(db_session, owner, **kw) -> ServerProfile:  # type: ignore[no-untyped-def]
    row = ServerProfile(
        owner_id=owner.id, name=kw.pop("name", "p"), base_model=kw.pop("base_model", QWEN),
        max_lora_rank=kw.pop("max_lora_rank", 64), max_loras=kw.pop("max_loras", 4),
        supported_target_modules=kw.pop("supported_target_modules", ATTN_MLP), controller_url="http://c:8001",
        runner_adapters_dir="/d", vllm_adapters_dir="/d", adapters_yaml_path="/a.yaml", **kw,
    )
    db_session.add(row)
    db_session.commit()
    return row


@pytest.fixture
def alias_settings(app, settings, tmp_path):  # type: ignore[no-untyped-def]
    path = tmp_path / "aliases.yaml"
    path.write_text(f"{QWEN}:\n  - {BNB_ALIAS}\n")
    app.state.settings = settings.model_copy(update={"base_model_aliases": str(path)})
    return app.state.settings


@pytest.mark.parametrize(
    "profile_kw",
    [
        {},
        {"supported_target_modules": []},
        {"max_lora_rank": 128},
        {"max_lora_rank": 8},
        {"max_adapter_bytes": 1_000_000, "base_revision": "main"},
        {"base_model": LLAMA},
        {"base_model": BNB_ALIAS, "max_lora_rank": 256},
    ],
    ids=["default", "no-modules", "rank128", "rank8", "size-cap", "llama", "alias"],
)
def test_search_profile_filter_matches_compat_engine(
    client, db_session, owner, variants, make_api_key, alias_settings, profile_kw
) -> None:
    profile = _profile(db_session, owner, **profile_kw)
    _, key = make_api_key(owner, scopes=["read"])
    body = compat(client, list(variants.values()), headers=bearer(key), profile_id=str(profile.id))
    engine_ok = {r["ref"]: r for r in body["results"] if r["result"] != "fail"}
    resp = client.get("/v1/adapters", params={"profile": str(profile.id), "limit": 50}, headers=bearer(key))
    assert resp.status_code == 200, resp.text
    search_ok = {i["ref"]: i["compat"] for i in resp.json()["items"]}
    assert set(search_ok) == set(engine_ok)
    for ref, summary in search_ok.items():
        assert summary["result"] == engine_ok[ref]["result"] and summary["reasons"] == engine_ok[ref]["reasons"]
    if profile_kw.get("base_model") == BNB_ALIAS:
        assert variants["ok-full"] in search_ok and variants["rank-256"] in search_ok
