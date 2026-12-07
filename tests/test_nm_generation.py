"""2:4 generation check (docs/nm_generation_plan.md): CPU, pure rules, the fixed task lists and synthetic records."""
import json
from pathlib import Path

import pytest

from capprune import nm_generation as ng
from capprune import nm_ladder as nl
from capprune.config import load_config
from capprune.model import build_units

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "nm_generation_qwen3_8b.yaml"


def test_the_split_is_fixed_disjoint_complete_and_sorted():
    ids = [f"FreebaseQA-eval-{i}" for i in range(3996)]
    dev, held = ng.split_ids(list(reversed(ids)), 20261207, 2000)
    assert (len(dev), len(held)) == (2000, 1996)
    assert not set(dev) & set(held) and set(dev) | set(held) == set(ids)
    assert dev == sorted(dev) and held == sorted(held)
    assert ng.split_ids(ids, 20261207, 2000) == (dev, held)          # the input order does not matter
    assert ng.split_ids(ids, 20261208, 2000)[0] != dev                 # the seed does
    with pytest.raises(ValueError):
        ng.split_ids(ids + ids[:1], 1, 10)
    with pytest.raises(ValueError):
        ng.split_ids(ids, 1, len(ids))


def test_only_dev_rows_are_kept_and_every_one_is_present():
    rows = [{"qid": f"q{i}"} for i in range(10)]
    assert [r["qid"] for r in ng.dev_rows(list(reversed(rows)), ["q3", "q1"])] == ["q1", "q3"]
    with pytest.raises(SystemExit):
        ng.dev_rows(rows, ["q1", "q99"])


def test_paired_counts_loss_and_standard_error():
    dense = {f"q{i}": i < 50 for i in range(100)}             # 50 right
    cand = {f"q{i}": (i < 40) or (50 <= i < 55) for i in range(100)}   # 10 lost, 5 gained
    p = ng.paired(dense, cand)
    assert (p["n"], p["dense_correct"], p["correct"], p["lost"], p["gained"]) == (100, 50, 45, 10, 5)
    assert p["loss_points"] == pytest.approx(5.0) and p["discordance"] == pytest.approx(0.15)
    assert p["se_points"] == pytest.approx(100 * ((0.15 - 0.05 ** 2) / 100) ** 0.5)
    assert ng.se_points(2000, 0.10) == pytest.approx(100 * (0.10 / 2000) ** 0.5)       # 0.71 points
    with pytest.raises(ValueError):
        ng.paired(dense, {"q0": True})


def test_the_reading_rule():
    assert ng.reading({0: 1.9, 1: 2.5, 2: 0.4}, 2.0, 2) == "HOLDS"
    assert ng.reading({0: 2.0, 1: 2.0, 2: 9.0}, 2.0, 2) == "HOLDS"            # at most 2 points
    assert ng.reading({0: 2.1, 1: 0.0, 2: 0.0}, 2.0, 2) == "DOES NOT HOLD"   # seed 0 must hold
    assert ng.reading({0: 1.0, 1: 2.1, 2: 3.0}, 2.0, 2) == "DOES NOT HOLD"   # and two of three
    assert ng.reading({0: 1.0, 1: None, 2: 1.0}, 2.0, 2) is None


def test_the_joint_reach():
    lv = [0.10, 0.20, 0.30, 0.40]
    assert ng.joint_reach(lv, [0.5, 1.0, 1.9, 2.5], [0.5, 0.2, 0.7, 2.9], 2.0) == 0.30
    assert ng.joint_reach(lv, [0.5, 2.5, 1.0, 1.0], [0.5, 0.2, 0.7, 0.1], 2.0) == 0.10    # every lower level too
    assert ng.joint_reach(lv, [0.5, 1.0, 1.0, 1.0], [0.5, 2.2, 0.7, 0.1], 2.0) == 0.10    # MMLU counts as well
    assert ng.joint_reach(lv, [2.5, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], 2.0) == 0.0
    assert ng.joint_reach(lv, [0.5, None, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], 2.0) == 0.10


def test_next_task_follows_the_fixed_list():
    assert ng.next_task(["a", "b", "c"], {"a"}) == "b"
    assert ng.next_task(["a", "b"], {"a", "b"}) is None


def test_the_task_lists_cover_every_model_once_and_keep_5_shot_with_its_dense_pass():
    cfg = load_config(str(CONFIG))
    G = cfg["nm_generation"]
    ids = [m["id"] for m in G["models"]]
    flat = [t for c in ("0", "1") for t in G["cards"][c] if t != "dense5"]
    assert sorted(flat) == sorted(ids) and len(set(ids)) == len(ids) == 13
    for m in G["models"]:
        if m.get("mmlu5"):
            card = next(c for c in ("0", "1") if m["id"] in G["cards"][c])
            assert G["cards"][card].index("dense5") < G["cards"][card].index(m["id"])
    assert ng.card_tasks(cfg, "check", 0) == ["dense", "mask:W-s0-L005"]


def test_the_models_are_the_frozen_ladders_masks():
    cfg = load_config(str(CONFIG))
    specs = ng.model_specs(cfg)
    O = json.loads((REPO / "docs" / "nm_ladder_orders.json").read_text(encoding="utf-8"))
    assert [k for k, v in specs.items() if v["kind"] == "wanda"] == ["W-s0-L005", "W-s0-L010", "W-s0-L015", "W-s0-L020"]
    assert len(specs["D-s0-L030"]["selected"]) == 77 and len(specs["S-s0-L030"]["selected"]) == 88
    assert specs["D-s1-L030"]["selected"] == O["orders"]["D"]["1"]["order"][:77]
    assert specs["S-s0-L020"]["selected"] == O["orders"]["S"]["0"]["order"][:62]
    assert specs["D-s0-L040"]["achieved"]["zeroed_share_of_all"] == pytest.approx(0.1705, abs=1e-4)


def test_2_of_4_and_unstructured_units_are_the_same_linears():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=128)
    m = Qwen3ForCausalLM(c).eval()
    a, b = build_units(m, "nm", list(nl.KINDS)), build_units(m, "unstructured", list(nl.KINDS))
    assert [u.name for u in a] == [u.name for u in b]
    assert all(x.linears["w"] is y.linears["w"] for x, y in zip(a, b))


def test_prior_scoring_never_enters_a_sealed_folder_or_the_test_records(tmp_path):
    def put(rel, qids):
        p = tmp_path / rel / "freebaseqa.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"per_question": {q: True for q in qids}, "exact_match": 1.0}))

    put("run-a/dense/final", ["d1", "h1"])
    put("study/sealed/x/final", ["d1"])
    put("_tests/t/final", ["d1"])
    put("data-x/final", ["d1"])
    out = ng.prior_scoring(tmp_path, {"d1", "d2"}, {"h1"})
    assert [(r["path"], r["n"], r["dev"], r["held"]) for r in out] == [("run-a/dense/final/freebaseqa.json", 2, 1, 1)]



def test_the_frozen_orders_hash_does_not_depend_on_line_endings(tmp_path):
    a, b = tmp_path / "lf.json", tmp_path / "crlf.json"
    a.write_bytes(b'{\n "x": 1\n}\n')
    b.write_bytes(b'{\r\n "x": 1\r\n}\r\n')
    assert ng.lf_sha256(a) == ng.lf_sha256(b)
