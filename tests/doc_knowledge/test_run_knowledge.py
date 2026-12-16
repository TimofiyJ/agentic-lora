import json

import httpx

from benchmarks.knowledge.build_corpus import HERE as KNOWLEDGE_DIR
from benchmarks.run_knowledge import Runner, run_benchmark, summarize

PASSAGES = [
    {"id": "drug_velorin#p0", "doc_id": "drug_velorin", "text": "Velorin is made by Halvane Biologics."},
    {"id": "co_halvane#p0", "doc_id": "co_halvane", "text": "Halvane Biologics is led by Imra Seddick."},
]
ITEM = {
    "id": "m_001",
    "type": "multi",
    "question": "Who is the chief executive of the company that manufactures Velorin?",
    "answer": "Imra Seddick",
    "aliases": [],
    "gold_doc_ids": ["drug_velorin", "co_halvane"],
    "oracle_adapter_sequence": ["drug_velorin", "co_halvane"],
}


def _chat_response(text):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 42}}


def _runner(method, handler, **kwargs):
    runner = Runner(method, "http://vllm", "base", PASSAGES, {"drug_velorin", "co_halvane"}, top_k=2, **kwargs)
    runner.client = httpx.Client(transport=httpx.MockTransport(handler))
    return runner


def test_rag_puts_retrieved_passages_in_prompt():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response("The answer is Imra Seddick."))

    records = run_benchmark(_runner("rag", handler), [ITEM])
    prompt = seen["body"]["messages"][0]["content"]
    assert "Passage 1:" in prompt and "Passage 2:" in prompt
    assert seen["body"]["temperature"] == 0.0 and seen["body"]["repetition_penalty"] == 1.15
    assert records[0]["contains"] == 1.0 and records[0]["doc_recall"] == 1.0


def test_closed_book_has_no_passages():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_chat_response("I don't know."))

    records = run_benchmark(_runner("closed", handler), [ITEM])
    assert "Passage 1:" not in seen["body"]["messages"][0]["content"]
    assert records[0]["em"] == 0.0


def test_prag_merges_loads_queries_and_unloads(tmp_path):
    import torch

    from doc_knowledge.lora_merge import save_adapter

    key = "base_model.model.model.layers.0.mlp.down_proj"
    for p in PASSAGES:
        save_adapter(tmp_path / "seed0" / p["id"].replace("#", "_"),
                     {f"{key}.lora_A.weight": torch.randn(2, 4), f"{key}.lora_B.weight": torch.randn(3, 2)},
                     2, ["down_proj"], "base")
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append((request.url.path, body))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, json=_chat_response("The answer is Imra Seddick."))
        return httpx.Response(200, text="ok")

    runner = _runner("prag", handler, prag_root=str(tmp_path), merge_dir=str(tmp_path / "merged"))
    records = run_benchmark(runner, [ITEM])
    paths = [c[0] for c in calls]
    assert paths == ["/v1/load_lora_adapter", "/v1/chat/completions", "/v1/unload_lora_adapter"]
    name = calls[0][1]["lora_name"]
    assert calls[1][1]["model"] == name
    assert "Passage 1:" not in calls[1][1]["messages"][0]["content"]
    assert records[0]["success"] and records[0]["contains"] == 1.0
    assert not (tmp_path / "merged" / name).exists()


def test_d2l_merges_unique_retrieved_documents(tmp_path):
    import torch

    from doc_knowledge.lora_merge import load_adapter, save_adapter

    key = "base_model.model.model.layers.0.mlp.down_proj"
    for doc in ("drug_velorin", "co_halvane"):
        save_adapter(tmp_path / "d2l" / doc,
                     {f"{key}.lora_A.weight": torch.randn(16, 4), f"{key}.lora_B.weight": torch.randn(3, 16)},
                     16, ["down_proj"], "base")
    ranks = []

    def handler(request):
        body = json.loads(request.content)
        if request.url.path == "/v1/load_lora_adapter":
            ranks.append(load_adapter(body["lora_path"])[0]["r"])
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, json=_chat_response("The answer is Imra Seddick."))
        return httpx.Response(200, text="ok")

    runner = _runner("d2l", handler, d2l_root=str(tmp_path / "d2l"), merge_dir=str(tmp_path / "merged"))
    records = run_benchmark(runner, [ITEM])
    assert records[0]["n_docs_merged"] == 2
    assert ranks == [16 + 8]


def test_ours_scores_plan_against_oracle_documents():
    def handler(request):
        body = json.loads(request.content)
        assert body["step_temperature"] == 0.0
        return httpx.Response(200, json={
            "steps": [{"adapter": "drug_velorin"}, {"adapter": "co_halvane"}, {"adapter": "general"}],
            "final_output": "The answer is Imra Seddick.",
            "replanned": False,
            "scheduling_events": [{"event": "prefetch"}, {"event": "unload"}],
        })

    records = run_benchmark(_runner("ours_d2l", handler, orchestrator_url="http://orch"), [ITEM])
    rec = records[0]
    assert rec["plan_f1"] == 1.0 and rec["plan_order_score"] == 1.0
    assert rec["n_steps"] == 3 and rec["n_loads"] == 1 and rec["contains"] == 1.0


def test_errors_become_zero_score_records_and_summary_counts_them():
    def handler(request):
        return httpx.Response(500, text="boom")

    records = run_benchmark(_runner("closed", handler), [ITEM])
    assert records[0]["success"] is False and records[0]["f1"] == 0.0
    summary = summarize(records)
    assert summary["overall"]["n_errors"] == 1 and summary["multi"]["n"] == 1


def test_built_qa_is_grounded_and_complete():
    qa = json.loads((KNOWLEDGE_DIR / "qa.json").read_text())
    corpus_ids = {json.loads(l)["id"] for l in open(KNOWLEDGE_DIR / "corpus.jsonl")}
    assert len(corpus_ids) == 30
    assert sum(q["type"] == "single" for q in qa) == 180
    assert sum(q["type"] == "multi" for q in qa) == 40
    assert all(set(q["gold_doc_ids"]) <= corpus_ids for q in qa)
    assert all(len(set(q["gold_doc_ids"])) == 2 for q in qa if q["type"] == "multi")
