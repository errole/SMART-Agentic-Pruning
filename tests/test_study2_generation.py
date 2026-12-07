"""Factual-QA check of Study 2's certified levels (docs/study2_generation_plan.md): CPU, the fixed runs and the rules."""
from pathlib import Path

import pytest

from capprune import study2_generation as sg
from capprune.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "study2_generation.yaml"
REPORT_SECTION_1 = {  # docs/study2_report.md section 1: claims and first failures, seeds 0, 1, 2
    "qwen3-4b": (("s32.5", "s32.5", "s30.0"), ("s35.0", "s35.0", "s32.5")),
    "qwen3-8b": (("s32.5", "s32.5", "s30.0"), ("s35.0", "s35.0", "s32.5")),
    "qwen3-14b": (("s35.0", "s35.0", "s35.0"), ("s40.0", "s40.0", "s40.0")),
    "granite-3.3-8b": (("s30.0", "s30.0", "s22.5"), ("s32.5", "s32.5", "s25.0")),
}


def test_the_configured_levels_are_study2_report_section_1():
    cfg = load_config(str(CONFIG))
    runs = cfg["study2_generation"]["runs"]
    assert set(runs) == set(REPORT_SECTION_1)
    for key, (claims, fails) in REPORT_SECTION_1.items():
        assert tuple(runs[key][s][0] for s in ("0", "1", "2")) == claims
        assert tuple(runs[key][s][1] for s in ("0", "1", "2")) == fails


def test_specs_are_24_evaluations_certified_first_and_every_model_is_on_one_card():
    cfg = load_config(str(CONFIG))
    S = sg.specs(cfg)
    assert sum(len(v) for v in S.values()) == 24
    for key, sps in S.items():
        assert [sp["role"] for sp in sps] == ["certified"] * 3 + ["first_failure"] * 3
        assert [sp["seed"] for sp in sps] == [0, 1, 2, 0, 1, 2]
        assert len({sp["id"] for sp in sps}) == 6
    assert S["granite-3.3-8b"][2]["id"] == "granite-3.3-8b_seed2_s22.5"
    on = [k for c in ("0", "1") for k in cfg["study2_generation"]["cards"][c]]
    assert sorted(on) == sorted(S) and len(on) == len(set(on))


def test_the_configured_levels_are_checked_against_the_recorded_claims():
    runs = {"m": {"0": ["s30.0", "s32.5"]}}
    assert sg.check_runs_against_claims(runs, {"m": {"0": {"claim": "s30.0", "first_failure": "s32.5"}}}) == []
    assert sg.check_runs_against_claims(runs, {"m": {"0": {"claim": "s30.0", "first_failure": "s35.0"}}})


def test_the_reading_and_the_frozen_level_lookup():
    assert sg.kept(2.0, 2.0) == "kept" and sg.kept(-1.5, 2.0) == "kept"
    assert sg.kept(2.01, 2.0) == "not kept" and sg.kept(None, 2.0) is None
    fl = {"models": {"m": {"seeds": {"0": [{"name": "s30.0", "level": 0.3, "mask_hash": "h"}]}}}}
    assert sg.level_of(fl, "m", 0, "s30.0")["mask_hash"] == "h"
    with pytest.raises(SystemExit):
        sg.level_of(fl, "m", 0, "s32.5")


def test_the_dev_split_is_the_nm_generation_runs():
    cfg = load_config(str(CONFIG))
    ids = sg.dev_split(cfg)
    assert len(ids) == 2000 and ids == sorted(ids) and all(i.startswith("FreebaseQA-eval-") for i in ids)
