import pytest

from doc_knowledge.metrics import (
    bootstrap_ci,
    contains,
    exact_match,
    normalize_answer,
    paired_bootstrap_pvalue,
    score_answer,
    strip_answer_prefix,
    token_f1,
)


def test_normalize_handles_numbers_units_and_articles():
    assert normalize_answer("The 4,800 panels") == "4800 panels"
    assert normalize_answer("22%") == "22 percent"
    assert normalize_answer("54 metres.") == "54 meters"
    assert normalize_answer("nine") == "9"
    assert normalize_answer("2.5 litres") == "2.5 liters"


def test_strip_answer_prefix():
    assert strip_answer_prefix("The answer is Hennow fever.") == "Hennow fever"
    assert strip_answer_prefix("So the answer is: 1388") == "1388"


def test_exact_match_and_aliases():
    assert exact_match("The answer is 25 mg.", ["25 milligrams", "25 mg"]) == 1.0
    assert exact_match("The answer is 26 mg.", ["25 milligrams", "25 mg"]) == 0.0


def test_token_f1_partial():
    assert token_f1("The answer is Imra Seddick.", ["Imra Seddick"]) == 1.0
    assert token_f1("Seddick", ["Imra Seddick"]) == pytest.approx(2 / 3)
    assert token_f1("nothing", ["Imra Seddick"]) == 0.0


def test_contains_is_token_bounded():
    assert contains("It was approved in 1998 by the Board.", ["1998"]) == 1.0
    assert contains("It cost 19985 vell.", ["1998"]) == 0.0


def test_score_answer_keys():
    assert score_answer("The answer is Velka River.", "Velka River", ["Velka"]) == {"em": 1.0, "f1": 1.0, "contains": 1.0}


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([0.0, 1.0] * 50, n_resamples=2000)
    assert lo < 0.5 < hi
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_paired_bootstrap_detects_difference():
    a = [1.0] * 40 + [0.0] * 10
    b = [0.0] * 40 + [0.0] * 10
    assert paired_bootstrap_pvalue(a, b, n_resamples=2000) < 0.01
    assert paired_bootstrap_pvalue(a, a, n_resamples=2000) == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_pvalue([1.0], [1.0, 0.0])
