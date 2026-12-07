"""Partial 2:4 ladder (docs/nm_ladder_plan.md): CPU, a toy Qwen3 (random weights, untied head) and synthetic records."""
import copy
import json

import numpy as np
import pytest
import torch

from capprune import nm_ladder as nl
from capprune.confirmatory import CATS
from capprune.model import build_units
from capprune.population_regate import population_bounds
from capprune.pruning import wanda
from capprune.pruning.masks import LiveDenseStore, PruneState

ELIG = list(nl.KINDS)
CFG = {"pruning": {"mode": "nm", "nm": {"n": 2, "m": 4}}}


def _toy(seed: int = 0, layers: int = 4):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    c = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=192, num_hidden_layers=layers, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=16, max_position_embeddings=128, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(c).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    m.config.use_cache = False
    return m


def _calib():
    return torch.randint(0, 97, (8, 32), generator=torch.Generator().manual_seed(123))


def _prune(model, selected):
    units = build_units(model, "nm", ELIG)
    st = PruneState(units, "nm", nm=(2, 4), mask_device="cpu")
    wanda.sequential_wanda(model, st, LiveDenseStore(units), _calib(), 0.5, CFG, batch_size=4, order=list(selected),
                           cache_inputs=True, offload_masks=True)
    return st, units


def _unit_param_names(model):
    names = set()
    for i, layer in enumerate(model.model.layers):
        for k in nl.KINDS:
            parent = "self_attn" if k in nl.KINDS[:4] else "mlp"
            names.add(f"model.layers.{i}.{parent}.{k}.weight")
    return names


def test_selected_units_are_exactly_2_of_4_and_everything_else_is_untouched():
    m0 = _toy()
    m = copy.deepcopy(m0)
    units0 = build_units(m0, "nm", ELIG)
    numel = {u.name: u.numel for u in units0}
    sel = nl.select(nl.order_D([(u.name, u.layer, u.kind) for u in units0]), numel, 0.30)
    assert 0 < len(sel) < len(units0)
    st, units = _prune(m, sel)
    selected = set(sel)
    p0, p1 = dict(m0.named_parameters()), dict(m.named_parameters())
    unit_params = _unit_param_names(m)
    for u in units:
        w = u.weight.detach()
        rows, cols = w.shape
        assert cols % 4 == 0
        assert nl.nm_check(st.masks[u.name], u.name in selected)["ok"]
        if u.name in selected:
            # every group of 4 consecutive input columns, in every output row, has exactly 2 zeros in the weights
            assert torch.all((w.view(rows, cols // 4, 4) == 0).sum(-1) == 2)
            kept = st.masks[u.name].to(w.device)
            parent = "self_attn" if u.kind in nl.KINDS[:4] else "mlp"
            assert torch.equal(w[kept], p0[f"model.layers.{u.layer}.{parent}.{u.kind}.weight"][kept])  # kept = dense
        else:
            assert bool(torch.all(st.masks[u.name]))
    for name, t in p1.items():
        if name in unit_params:
            u = name.split(".")
            uname = f"L{u[2]}.{u[4]}"
            if uname not in selected:
                assert torch.equal(t, p0[name]), name  # an unselected unit is bit-identical
        else:
            assert torch.equal(t, p0[name]), name  # embeddings, the output head and the norms are untouched
    assert "lm_head.weight" in p1 and "model.embed_tokens.weight" in p1
    a = nl.achieved(sel, numel, sum(p.numel() for p in m.parameters()))
    assert a["zeroed"] == sum(int((~st.masks[n]).sum()) for n in sel) == a["weights_under_pattern"] // 2


def test_no_unit_selected_leaves_every_weight_and_every_logit_identical():
    m0 = _toy(1)
    m = copy.deepcopy(m0)
    st, _ = _prune(m, [])
    assert all(bool(torch.all(v)) for v in st.masks.values())
    for (n0, a), (n1, b) in zip(m0.named_parameters(), m.named_parameters()):
        assert n0 == n1 and torch.equal(a, b), n0
    x = _calib()[:2]
    assert torch.equal(m0(input_ids=x).logits, m(input_ids=x).logits)


def test_the_two_kept_weights_are_the_highest_scores_along_the_input_dimension():
    """Layer 0 sees the dense input, so its scores are |W| * ||x_j||_2 of the embeddings' output; in each output row,
    the groups are 4 consecutive input columns, and the 2 highest-scoring weights of each group are kept."""
    m0 = _toy(2)
    m = copy.deepcopy(m0)
    sel = ["L0.q_proj", "L0.gate_proj", "L0.down_proj"]
    sq = {}
    hooks = []
    for k in ("q_proj", "gate_proj", "down_proj"):
        lin = getattr(m0.model.layers[0].self_attn if k == "q_proj" else m0.model.layers[0].mlp, k)

        def pre(mod, inp, _k=k):
            x = inp[0].float()
            sq[_k] = sq.get(_k, 0) + x.pow(2).reshape(-1, x.shape[-1]).sum(0)

        hooks.append(lin.register_forward_pre_hook(pre))
    for i in range(0, 8, 4):
        m0(input_ids=_calib()[i:i + 4])
    for h in hooks:
        h.remove()
    st, _ = _prune(m, sel)
    for k in ("q_proj", "gate_proj", "down_proj"):
        lin = getattr(m0.model.layers[0].self_attn if k == "q_proj" else m0.model.layers[0].mlp, k)
        score = lin.weight.abs().float() * sq[k].sqrt()[None, :]
        rows, cols = score.shape
        g = score.view(rows, cols // 4, 4)
        keep = torch.zeros_like(g, dtype=torch.bool)
        keep.scatter_(-1, torch.sort(g, dim=-1, stable=True).indices[..., 2:], True)
        assert torch.equal(st.masks[f"L0.{k}"], keep.view(rows, cols)), k


def test_the_cached_path_gives_the_original_paths_2_of_4_masks():
    """This experiment prunes with cached block inputs; the existing N:M mode's runner uses the original path. Same
    statistics, same layer calls: the same masks."""
    from capprune import unstructured_feasibility as uf
    from capprune.pruning.masks import DenseStore

    m0 = _toy(3)
    units0 = build_units(m0, "nm", ELIG)
    sel = nl.select(nl.order_D([(u.name, u.layer, u.kind) for u in units0]), {u.name: u.numel for u in units0}, 0.6)
    st_c, _ = _prune(copy.deepcopy(m0), sel)
    m = copy.deepcopy(m0)
    units = build_units(m, "nm", ELIG)
    st_o = PruneState(units, "nm", nm=(2, 4))
    wanda.sequential_wanda(m, st_o, DenseStore(units), _calib(), 0.5, CFG, batch_size=4, order=list(sel))
    assert uf.mask_hash(st_c.masks) == uf.mask_hash(st_o.masks)


def test_order_D_is_deepest_block_first_with_the_block_together():
    units = [(f"L{i}.{k}", i, k) for i in range(3) for k in nl.KINDS]
    o = nl.order_D(units)
    assert o[:7] == [f"L2.{k}" for k in nl.KINDS]
    assert o[7:14] == [f"L1.{k}" for k in nl.KINDS]
    assert o[-7:] == [f"L0.{k}" for k in nl.KINDS]


def test_order_S_is_the_existing_nm_rule():
    z = {"L1.q_proj": 0.5, "L0.k_proj": -1.0, "L0.q_proj": 0.5, "L2.up_proj": -2.0}
    assert nl.order_S(z) == ["L2.up_proj", "L0.k_proj", "L0.q_proj", "L1.q_proj"]  # ties by name


def test_select_takes_the_smallest_prefix_that_reaches_the_level():
    order = ["a", "b", "c", "d"]
    numel = {"a": 10, "b": 30, "c": 20, "d": 40}
    assert nl.select(order, numel, 0.10) == ["a"]
    assert nl.select(order, numel, 0.11) == ["a", "b"]
    assert nl.select(order, numel, 0.40) == ["a", "b"]
    assert nl.select(order, numel, 0.41) == ["a", "b", "c"]
    assert nl.select(order, numel, 1.00) == order
    a = nl.achieved(["a", "b"], numel, 200)
    assert a["share_of_prunable_under_pattern"] == 0.4 and a["zeroed"] == 20 and a["zeroed_share_of_all"] == 0.1
    with pytest.raises(ValueError):
        nl.select(["a", "b"], numel, 0.5)


def test_reach_stop_rule_and_reading():
    assert nl.reach_index([0.01, 0.019, 0.025, 0.01], 0.02) == 2
    assert nl.reach_index([0.021], 0.02) == 0
    assert nl.levels_needed([0.01, 0.019, 0.025], 0.02, 2, 12) == 4
    assert nl.levels_needed([0.01, 0.019], 0.02, 2, 12) == 12
    assert nl.levels_needed([0.03], 0.02, 2, 12) == 2
    assert nl.levels_needed([0.0] * 11 + [0.03], 0.02, 2, 12) == 12
    assert nl.reading([0.20, 0.25, 0.05], 0.20, 0.10, 2) == "GO"
    assert nl.reading([0.05, 0.0, 0.30], 0.20, 0.10, 2) == "NO-GO"
    assert nl.reading([0.10, 0.15, 0.30], 0.20, 0.10, 2) == "MODEST"
    assert nl.reading([0.15, 0.20, 0.05], 0.20, 0.10, 2) == "MODEST"


def test_the_100_percent_level_is_one_evaluation_per_seed():
    assert nl.eval_id("S", 0, 1.0) == nl.eval_id("D", 0, 1.0) == "all-s0-L100"
    assert nl.eval_id("S", 1, 0.05) == "S-s1-L005" != nl.eval_id("D", 1, 0.05)


def test_cp_bounds_are_the_confirmation_rules():
    cn = {c: (1000, 40, 25) for c in CATS}
    b = nl.cp_bounds(cn, 0.05)
    assert b["STEM"] == list(population_bounds(1000, 40, 25, 0.05, 0.05))
    assert nl.worst_loss({"STEM": (100, 5, 1), "Humanities": (100, 5, 1), "Social Sciences": (100, 1, 1), "Other": (100, 0, 0)}) \
        == (0.04, "STEM")


def _fake_cfg(tmp_path):
    return {"_config_dir": str(tmp_path), "nm_ladder": {"out_dir": str(tmp_path / "out"), "orders": ["S", "D"],
                                                        "seeds": [0, 1, 2], "reach_limit": 0.02, "past_reach": 2,
                                                        "describe": [{"seed": 0, "level": 1.0}]}}


def test_the_scheduler_follows_the_stop_rule_one_level_per_run_and_shares_the_100_percent_level(tmp_path):
    cfg = _fake_cfg(tmp_path)
    levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]
    seq = [f"u{i}" for i in range(12)]
    orders = {"orders": {o: {str(s): {"order": seq, "order_sha256": nl.seq_sha(seq),
                                      "levels": [{"level": x, "units": i + 1, "zeroed": 10 * (i + 1)} for i, x in enumerate(levels)]}
                             for s in (0, 1, 2)} for o in ("S", "D")}}
    od = tmp_path / "out"
    (od / "orders").mkdir(parents=True)
    (od / "orders" / "orders.json").write_text(json.dumps(orders))
    # the reach (in levels) each run will show: S-s0 2, S-s1 0, S-s2 12 (never over), D-s0 11, D-s1 5, D-s2 5
    reach = {"S-s0": 2, "S-s1": 0, "S-s2": 12, "D-s0": 11, "D-s1": 5, "D-s2": 5}
    src = nl._Source(cfg, "ladder", [0, 1])
    done = []
    in_flight = {0: None, 1: None}
    for _ in range(200):
        sp = src.next(0, in_flight)
        if sp is None:
            break
        run = f"{sp['order']}-s{sp['seed']}"
        # one level of a run at a time, in ladder order
        assert sp["index"] == 1 + sum(1 for d in done if d[0] == run)
        w = 0.01 if sp["index"] <= reach[run] else 0.03
        if sp["id"].startswith("all-"):
            w = 0.03 if reach[run] < 12 else 0.01
        ed = od / "evals" / sp["id"]
        ed.mkdir(parents=True, exist_ok=True)
        (ed / "result.json").write_text(json.dumps({"worst": w}))
        src.mark(sp["_key"])
        done.append((run, sp["id"]))
    assert src.complete([0, 1])
    ids = [d[1] for d in done]
    assert len(ids) == len(set(ids))  # no evaluation twice
    per_run = {r: sum(1 for d in done if d[0] == r) for r in reach}
    assert per_run["S-s0"] == 4 and per_run["S-s1"] == 2 and per_run["S-s2"] == 12
    assert per_run["D-s1"] == 7 and per_run["D-s2"] == 7
    # D-s0 needs all 12 levels; its 100 % level is S-s2's shared evaluation (seed 2 differs) or its own
    st = nl.run_status(cfg, nl.ladder_specs(cfg, orders)["D-s0"])
    assert st["done"] == 12 and st["reach"] == 11
    assert "all-s0-L100" in ids  # the description item for seed 0
    assert nl.run_status(cfg, nl.ladder_specs(cfg, orders)["S-s0"])["done"] == 4


def test_two_cards_may_run_two_levels_of_one_run_but_never_one_the_stop_rule_might_not_ask_for(tmp_path):
    cfg = _fake_cfg(tmp_path)
    cfg["nm_ladder"]["orders"], cfg["nm_ladder"]["seeds"], cfg["nm_ladder"]["describe"] = ["S"], [0], []
    seq = [f"u{i}" for i in range(12)]
    levels = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]
    orders = {"orders": {"S": {"0": {"order": seq, "order_sha256": nl.seq_sha(seq),
                                     "levels": [{"level": x, "units": i + 1, "zeroed": 1} for i, x in enumerate(levels)]}}}}
    od = tmp_path / "out"
    (od / "orders").mkdir(parents=True)
    (od / "orders" / "orders.json").write_text(json.dumps(orders))
    src = nl._Source(cfg, "ladder", [0, 1])
    a = src.next(0, {0: None, 1: None})
    assert a["index"] == 1
    b = src.next(1, {0: a, 1: None})
    assert b["index"] == 2  # level 2 is asked for whether level 1 passes or fails
    assert src.next(1, {0: a, 1: b}) is None  # level 3 only if level 1 passes

    def write(sp, w):
        ed = od / "evals" / sp["id"]
        ed.mkdir(parents=True, exist_ok=True)
        (ed / "result.json").write_text(json.dumps({"worst": w}))

    write(b, 0.01)  # level 2 finishes first: nothing new until level 1 is known
    assert src.next(1, {0: a, 1: None}) is None
    write(a, 0.03)  # level 1 fails: the reach is 0, the rule asks for levels 1 and 2 only
    assert src.next(0, {0: None, 1: None}) is None and src.complete([0, 1])
    st = nl.run_status(cfg, nl.ladder_specs(cfg, orders)["S-s0"])
    assert st == {"done": 2, "need": 2, "worst": [0.03, 0.01], "reach": 0}
