from doc_knowledge.prag import parse_qa_list, training_sequences
from doc_knowledge.prompts import build_user_prompt
from doc_knowledge.retriever import BM25Retriever, tokenize


PASSAGES = [
    {"id": "a#p0", "doc_id": "a", "text": "Velorin treats Hennow fever and is made by Halvane Biologics."},
    {"id": "b#p0", "doc_id": "b", "text": "Cardexil controls heart rhythm and is made by Ostrel."},
    {"id": "c#p0", "doc_id": "c", "text": "The Ostrun River rises at Lake Hennow."},
]


def test_tokenize_drops_stopwords():
    assert tokenize("Who is the CEO of Halvane?") == ["ceo", "halvane"]


def test_bm25_ranks_matching_passage_first():
    hits = BM25Retriever(PASSAGES).search("Which company makes Velorin?", k=2)
    assert [h["id"] for h in hits][0] == "a#p0"
    assert len(hits) == 2 and "score" in hits[0]


def test_parse_qa_list_accepts_strict_and_loose_json():
    strict = '[{"question": "Q1?", "answer": "A1"}, {"question": "Q2?", "answer": "A2"}]'
    assert parse_qa_list("Here:\n" + strict) == [{"question": "Q1?", "answer": "A1"}, {"question": "Q2?", "answer": "A2"}]
    loose = '[{"question": "Q1?", "answer": "A1" "full_answer": "x"},]'
    assert parse_qa_list(loose) == [{"question": "Q1?", "answer": "A1"}]
    assert parse_qa_list("no json here") == []


class _FakeTokenizer:
    def apply_chat_template(self, messages, chat_template=None, add_generation_prompt=True, tokenize=True):
        return [ord(c) for c in "U:" + messages[0]["content"]]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def _decode(ids):
    return "".join(chr(i) for i in ids)


def test_training_sequences_follow_prag_layout():
    record = {
        "passage": "PASSAGE",
        "rewrite": "REWRITE",
        "qa": [{"question": f"q{i}", "answer": f"a{i}"} for i in range(3)],
    }
    seqs = [_decode(s) for s in training_sequences(_FakeTokenizer(), record)]
    # ceil(3/2)=2 QAs x {passage, rewrite} + 1 QA without passage
    assert len(seqs) == 5
    assert "PASSAGE" in seqs[0] and "REWRITE" in seqs[1]
    assert "PASSAGE" not in seqs[4] and "REWRITE" not in seqs[4]
    assert seqs[0].endswith("The answer is a0.")


def test_build_user_prompt_formats_passages_and_hint():
    prompt = build_user_prompt("Who made it", ["P one", "P two"], hint=True)
    assert "Passage 1: P one\nPassage 2: P two\n" in prompt
    assert "Question: Who made it?" in prompt
    assert prompt.endswith('starting with "The answer is".')
