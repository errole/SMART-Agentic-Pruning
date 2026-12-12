"""FreebaseQA for Study 1's certified checkpoints: CPU, the claim rule, mask identity, the sealed-path guard."""
from pathlib import Path

import numpy as np
import pytest

from capprune import hw_followup_study1 as h1
from capprune.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "hw_followup_study1.yaml"


def _c(passes, claim):
    return {"run_id": "r", "claim_position": claim,
            "tested": [{"position": i + 1, "pass": p, "mask_hash": f"h{i + 1}"} for i, p in enumerate(passes)]}


def test_claim_entry_is_the_last_pass_before_the_first_failure():
    assert h1.claim_entry(_c([True, True, False], 2))["mask_hash"] == "h2"
    assert h1.claim_entry(_c([False], 0)) is None
    with pytest.raises(SystemExit):
        h1.claim_entry(_c([True, False, True], 3))  # a failure before the claim
    with pytest.raises(SystemExit):
        h1.claim_entry(_c([True, True, True], 2))  # the next test passed: not the end of the sequence


def test_tensor_digest_ignores_metadata(tmp_path):
    from safetensors.numpy import save_file

    a = {"L0.mlp": np.packbits(np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=bool))}
    save_file(a, str(tmp_path / "x.safetensors"), metadata={"mode": "structured", "note": "one"})
    save_file(a, str(tmp_path / "y.safetensors"), metadata={"mode": "structured", "note": "two"})
    assert h1.tensor_digest(tmp_path / "x.safetensors") == h1.tensor_digest(tmp_path / "y.safetensors")
    b = {"L0.mlp": np.packbits(np.array([1, 1, 1, 1, 0, 0, 1, 1], dtype=bool))}
    save_file(b, str(tmp_path / "z.safetensors"))
    assert h1.tensor_digest(tmp_path / "z.safetensors") != h1.tensor_digest(tmp_path / "x.safetensors")


def test_sealed_paths_are_refused():
    with pytest.raises(SystemExit):
        h1._no_sealed(Path("C:/runs/confirmatory/smollm3-3b/sealed/confirmation_qids.json"))
    assert h1._no_sealed(Path("C:/runs/confirmatory/smollm3-3b/batches/main")).name == "main"


def test_flips_reports_both_margins():
    import torch

    class Tok:
        def decode(self, ids):
            return f"t{ids[0]}"

    a = [torch.tensor([[3.0, 2.9, 0.0], [5.0, 1.0, 0.0]])]
    b = [torch.tensor([[2.95, 3.0, 0.0], [5.0, 1.0, 0.0]])]
    f = h1.flips(a, b, Tok())
    assert len(f) == 1 and f[0]["position"] == 0 and f[0]["masked_top1"] == "t0" and f[0]["materialized_top1"] == "t1"
    assert f[0]["masked_top2_margin"] == pytest.approx(0.1) and f[0]["materialized_top2_margin"] == pytest.approx(0.05)


def test_worst():
    assert h1.worst({"STEM": 0.01, "Other": 0.03, "Humanities": 0.02}) == ("Other", 0.03)


def test_config():
    cfg = load_config(str(CONFIG))
    S = cfg["hw_followup_study1"]
    assert S["expected_runs"] == 18 and set(S["models"]) == {"smollm3-3b", "granite-3.3-2b"}
    assert S["models"]["smollm3-3b"]["batches"] == ["pilot", "main"] and S["models"]["granite-3.3-2b"]["batches"] == ["main"]
    assert cfg["hw_followup"]["card"] == 0 and "sealed" not in str(S) and "fqa_dev" not in str(S)
    for M in S["models"].values():
        mc = load_config(str(REPO / M["config"]))
        assert mc["model"]["dtype"] == "bfloat16" and mc["model"]["attn_implementation"] == "sdpa"
