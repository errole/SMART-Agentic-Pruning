"""Hardware follow-up (docs/hw_followup_plan.md): CPU, the export format, the pinned values and the rules."""
from pathlib import Path

import numpy as np
import pytest
import torch

from capprune import hw_followup as hw
from capprune import unstructured_feasibility as uf
from capprune.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "hw_followup.yaml"


def _masks(seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = {"L0.q_proj": (8, 16), "L0.down_proj": (16, 24), "L1.gate_proj": (24, 16), "L10.k_proj": (4, 16),
              "L2.o_proj": (3, 5)}  # 15 bits: not a multiple of 8 (packbits pads the last byte)
    return {n: torch.rand(s, generator=g) > 0.3 for n, s in shapes.items()}


def test_exported_file_hashes_like_mask_hash_and_round_trips(tmp_path):
    vm = hw._vm()
    m = _masks()
    names = {u: vm.hf_name(u) for u in m}
    assert names["L0.q_proj"] == "model.layers.0.self_attn.q_proj.weight"
    assert names["L1.gate_proj"] == "model.layers.1.mlp.gate_proj.weight"
    assert all(vm.unit_name(h) == u for u, h in names.items())
    p = tmp_path / "m.safetensors"
    hw.export_mask(p, m, names, {"mask_hash": uf.mask_hash(m), "model": "x", "revision": "y"})
    assert vm.file_hash(str(p)) == uf.mask_hash(m)
    packed, meta = vm.read(str(p))
    import json

    shapes = json.loads(meta["shapes"])
    for u, t in m.items():
        assert np.array_equal(vm.unpack(packed[names[u]], shapes[names[u]]), t.numpy())
    r = vm.check(str(p), uf.mask_hash(m))
    assert r["ok"] or r["problems"] == ["a row does not prune int(cols x level) weights"]  # random masks: rows differ


def test_hash_order_is_plain_string_order_of_unit_names(tmp_path):
    vm = hw._vm()
    m = _masks(1)
    names = {u: vm.hf_name(u) for u in m}
    p = tmp_path / "m.safetensors"
    hw.export_mask(p, m, names, {})
    packed, _ = vm.read(str(p))
    reversed_order = dict(reversed(list(packed.items())))  # file and insertion order do not matter
    assert vm.mask_hash_of(reversed_order) == uf.mask_hash(m)
    assert sorted(m) == ["L0.down_proj", "L0.q_proj", "L1.gate_proj", "L10.k_proj", "L2.o_proj"]
    m2 = dict(m)
    m2["L0.q_proj"] = ~m["L0.q_proj"]
    assert uf.mask_hash(m2) != uf.mask_hash(m)


def test_check_accepts_a_uniform_per_row_mask(tmp_path):
    vm = hw._vm()
    level = 0.25
    m = {}
    for u, (r, c) in {"L0.q_proj": (8, 16), "L0.up_proj": (12, 8)}.items():
        k = int(c * level)
        mm = torch.ones(r, c, dtype=torch.bool)
        mm[:, :k] = False
        m[u] = mm
    p = tmp_path / "m.safetensors"
    z = sum(int((~t).sum()) for t in m.values())
    hw.export_mask(p, m, {u: vm.hf_name(u) for u in m}, {"mask_hash": uf.mask_hash(m), "level": level, "zeroed": z})
    r = vm.check(str(p))
    assert r["ok"] and r["per_row_exact"] and r["zeroed"] == z


def test_apply_mask_zeroes_exactly_the_pruned_weights(tmp_path):
    vm = hw._vm()
    m = {"L0.q_proj": torch.tensor([[True, False, True, True], [False, True, True, False]])}

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 2, bias=False)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer()])

    class Top(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    net = Top()
    with torch.no_grad():
        net.model.layers[0].self_attn.q_proj.weight.fill_(2.0)
    p = tmp_path / "m.safetensors"
    hw.export_mask(p, m, {"L0.q_proj": vm.hf_name("L0.q_proj")}, {"mask_hash": uf.mask_hash(m)})
    r = vm.apply_mask(net, str(p))
    w = net.model.layers[0].self_attn.q_proj.weight
    assert r["zeroed"] == 3 and torch.equal(w == 0, ~m["L0.q_proj"])


def test_decision_rule():
    assert hw.decide(0.95) == "meets the 5 % target"
    assert hw.decide(0.9501) == "faster"
    assert hw.decide(0.9999) == "faster"
    assert hw.decide(1.0) == "inconclusive"
    assert hw.decide(1.2) == "inconclusive"


def test_ceiling_and_the_step18_arithmetic():
    cfg = load_config(str(CONFIG))
    Q = cfg["hw_followup"]["partd"]
    assert int(Q["total_parameters"]) - int(Q["params_removed"]) == int(Q["materialized_parameters"]) == 7_454_635_008
    emb = 151_936 * 4_096  # Qwen3-8B's input embedding (untied)
    assert hw.ceiling(736_100_352, 8_190_735_360, emb) == pytest.approx(736_100_352 / 7_568_405_504)


def test_paired_bootstrap_is_seeded_and_centred():
    rng = np.random.default_rng(3)
    d = rng.random(500) < 0.5
    c = d.copy()
    c[:40] = False
    lo, hi = hw.paired_bootstrap(d, c, 2000, 0)
    assert (lo, hi) == hw.paired_bootstrap(d, c, 2000, 0)
    loss = 100 * (d.mean() - c.mean())
    assert lo <= loss <= hi and lo >= 0
    assert hw.paired_bootstrap(d, d, 500, 0) == (0.0, 0.0)


def test_logit_metrics():
    ref = torch.tensor([[1.0, 2.0, 3.0], [3.0, 0.0, 1.0]])
    m = hw.logit_metrics(ref, ref.clone())
    assert m["rel_l2"] == 0 and m["top1_agree"] == 2 and m["max_abs"] == 0
    other = ref.clone()
    other[1, 1] = 4.0
    m = hw.logit_metrics(ref, other)
    assert m["top1_agree"] == 1 and m["max_abs"] == 4.0


def test_config_pins_the_task_values():
    cfg = load_config(str(CONFIG))
    H = cfg["hw_followup"]
    assert H["card"] == 0
    assert list(H["masks"]["levels"]) == ["s25.0", "s27.5", "s30.0", "s32.5", "s35.0"]
    assert H["masks"]["calibration_sha256"]["qwen3-8b"].startswith("33271c07")
    assert H["masks"]["check_4b"]["mask_hash"].startswith("b59d6e03")
    assert H["bench"] == {"batch_size": 1, "prompt_len": 512, "gen_tokens": 128, "warmup": 5, "rounds": 20, "bootstrap": 2000,
                          "bootstrap_seed": 0, "faster_below": 1.0, "target_at_most": 0.95, "first_rounds": 4}
    assert cfg["study2_generation"]["fqa"]["max_new_tokens"] == 24 and cfg["study2_generation"]["fqa"]["initial_bs"] == 32
    assert "fqa_dev" not in str(H) and "sealed" not in str(H)


def test_gpu_phases_refuse_without_the_card_pin(monkeypatch):
    cfg = load_config(str(CONFIG))
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    with pytest.raises(SystemExit):
        hw.guard(cfg)
