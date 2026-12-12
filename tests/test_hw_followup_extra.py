"""Follow-up checks on the hardware follow-up: CPU, the lenient match, exemplar reuse, the sample and the bound."""
from pathlib import Path

import pytest

from capprune import hw_followup_extra as hx
from capprune.config import load_config
from capprune.eval.freebaseqa import normalize

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "hw_followup_extra.yaml"
FEWSHOT = [{"question": "Who wrote the 1956 novel '101 Dalmatians'?", "answers": ["dodie smith"]},
           {"question": "The 02 Arena is in which London borough?", "answers": ["greenwich"]}]


def test_lenient_match_is_case_punctuation_and_article_insensitive():
    assert hx.lenient_match("The Lion, the Witch & the Wardrobe!", ["lion witch & wardrobe"])  # '&' is ASCII punctuation
    assert hx.lenient_match("The Beatles.", ["beatles"])
    assert hx.lenient_match("Spider‐Man", ["spiderman"])  # Unicode hyphen: punctuation (Pd)
    assert hx.lenient_match("“Casablanca”", ["casablanca"])  # curly quotes
    assert not hx.lenient_match("general motors", ["chevrolet"])


def test_lenient_match_accepts_everything_the_scorer_accepts():
    for pred, gold in (("The Cure", "cure"), ("A-ha", "aha"), ("Dr. No", "dr no"), ("U.S.A.", "usa"), ("$100", "100")):
        if normalize(pred) == normalize(gold):
            assert hx.lenient_match(pred, [gold])


def test_contains_match_needs_whole_words():
    assert hx.contains_match("robin williams, the actor", ["Robin Williams"])
    assert not hx.contains_match("robinson", ["robin"])
    assert not hx.contains_match("", ["x"])


def test_exemplar_reuse():
    assert hx.exemplar_reuse("Dodie Smith", FEWSHOT) == "exemplar answer"
    assert hx.exemplar_reuse("101 dalmatians", FEWSHOT) == "exemplar question text"
    assert hx.exemplar_reuse("london", FEWSHOT) is None  # one word of a question is not reuse
    assert hx.exemplar_reuse("", FEWSHOT) is None


def test_marker():
    assert hx.has_marker("paris Q: what") and hx.has_marker("A: x")
    assert not hx.has_marker("QA:")


def test_sample_is_seeded_sorted_and_without_replacement():
    ids = [f"q{i:03d}" for i in range(490)]
    s = hx.sample_lost(list(reversed(ids)), 25, 0)
    assert s == hx.sample_lost(ids, 25, 0) and s == sorted(s) and len(set(s)) == 25


def test_bound():
    assert hx.bound_ms(16_381_471_232, 1792e9) == pytest.approx(9.1415, abs=1e-3)


def test_config():
    cfg = load_config(str(CONFIG))
    X = cfg["hw_followup_extra"]
    assert X["steps"] == [5, 10, 15] and X["format"] == {"sample": 25, "seed": 0} and X["bandwidth"]["spec_gb_s"] == 1792
    assert cfg["hw_followup"]["card"] == 0 and "fqa_dev" not in str(X)
