"""Wanda scoring and mask selection for the three supported pruning operations.

* unstructured: per output row, prune the lowest ``|W| * ||X||_2`` (Wanda).
* nm (default 2:4): within every group of M consecutive inputs keep the N
  highest-scoring weights - the pattern NVIDIA sparse tensor cores execute.
* structured: drop whole MLP intermediate channels ranked by
  ``||W_down[:, j]||_2 * ||X_j||_2`` (Wanda-SP style), in multiples of
  ``channel_multiple`` so the shrunken GEMMs stay tensor-core aligned.

All selection uses ``torch.sort(stable=True)`` so masks are a deterministic
function of (weights, activation statistics, ratios) - required for exact
replay after a crash.
"""
from __future__ import annotations

import math

import torch

from ..model import Unit, decoder_layers
from ..utils.log import get_logger
from .masks import DenseStore, PruneState

log = get_logger("wanda")


def linear_scores(w: torch.Tensor, act_sqnorm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    s = w.detach().abs().float() * act_sqnorm.to(w.device).float().clamp_min(0).sqrt()[None, :]
    return s.masked_fill(~mask, -1.0)  # already-pruned weights always rank lowest -> masks stay monotone


def channel_scores(u: Unit, down_in_sqnorm: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    wd = u.linears["down"].weight.detach().float()
    s = wd.norm(dim=0) * down_in_sqnorm.to(wd.device).float().clamp_min(0).sqrt()
    return s.masked_fill(~mask, -1.0)


def unstructured_count(cols: int, ratio: float, count: str = "round") -> int:
    """Weights pruned per output row. ``floor`` is the published Wanda count, ``int(W.shape[1] * sparsity_ratio)``
    (locuslab/wanda, lib/prune.py, prune_wanda); ``round`` (the default) is this repository's original rule."""
    if count == "floor":
        return int(cols * ratio)
    if count == "round":
        return int(round(ratio * cols))
    raise ValueError(f"pruning.unstructured_count must be round|floor, got {count!r}")


@torch.no_grad()
def unstructured_mask(score: torch.Tensor, ratio: float, count: str = "round") -> torch.Tensor:
    rows, cols = score.shape
    k = unstructured_count(cols, ratio, count)
    mask = torch.ones_like(score, dtype=torch.bool)
    if k <= 0:
        return mask
    idx = torch.sort(score, dim=1, stable=True).indices[:, :k]
    mask.scatter_(1, idx, False)
    return mask


@torch.no_grad()
def nm_mask(score: torch.Tensor, n: int, m: int) -> torch.Tensor:
    rows, cols = score.shape
    if cols % m:
        raise ValueError(f"input dim {cols} not divisible by M={m}")
    g = score.view(rows, cols // m, m)
    idx = torch.sort(g, dim=-1, stable=True).indices[..., : m - n]
    mask = torch.ones_like(g, dtype=torch.bool)
    mask.scatter_(-1, idx, False)
    return mask.view(rows, cols)


@torch.no_grad()
def channel_mask(score: torch.Tensor, n_prune: int) -> torch.Tensor:
    mask = torch.ones_like(score, dtype=torch.bool)
    if n_prune <= 0:
        return mask
    idx = torch.sort(score, stable=True).indices[:n_prune]
    mask[idx] = False
    return mask


def structured_prune_count(ratio: float, channels: int, multiple: int, max_ratio: float) -> int:
    ratio = min(ratio, max_ratio)
    k = int(round(ratio * channels / multiple)) * multiple
    k_max = int(math.floor(max_ratio * channels / multiple)) * multiple
    return max(0, min(k, k_max, channels - multiple))


@torch.no_grad()
def raise_unit(state: PruneState, name: str, new_ratio: float, act: dict[str, torch.Tensor], cfg: dict) -> bool:
    """Raise one unit to ``new_ratio`` (mode-aware). Returns True if its mask changed."""
    u = state.by_name[name]
    mode = state.mode
    old = state.masks[name]
    pcfg = cfg["pruning"]
    if mode == "unstructured":
        r = min(new_ratio, float(pcfg.get("max_unit_sparsity", 0.9)))
        new = unstructured_mask(linear_scores(u.weight, act[name], old), r,
                                str(pcfg.get("unstructured_count", "round"))) & old
    elif mode == "nm":
        if (~old).any():  # already N:M - cannot go further without breaking the pattern
            return False
        n, m = state.nm
        new = nm_mask(linear_scores(u.weight, act[name], old), n, m)
    else:
        scfg = pcfg.get("structured", {})
        k = structured_prune_count(new_ratio, u.channels, int(scfg.get("channel_multiple", 64)),
                                   float(scfg.get("max_unit_sparsity", 0.875)))
        if k <= int((~old).sum().item()):
            return False
        new = channel_mask(channel_scores(u, act[name], old), k) & old
    if torch.equal(new, old):
        return False
    state.masks[name] = new
    return True


# ---------------------------------------------------------------------------- one-shot Wanda baseline
class _Stop(Exception):
    pass


def _nm_selection(state: PruneState, target, order: list[str] | None) -> set[str] | None:
    if state.mode != "nm":
        return None
    if isinstance(target, dict):
        raise ValueError("nm mode takes one global target, not a ratio per unit")
    assert order is not None, "nm Wanda baseline needs a sensitivity order"
    n, m = state.nm
    per_unit = 1 - n / m
    acc, sel = 0.0, set()
    for name in order:
        if acc >= target - 1e-9:
            break
        sel.add(name)
        acc += per_unit * state.share(name)
    return sel


def _stat_hooks(units: list[Unit], mode: str, dev) -> tuple[dict[str, torch.Tensor], list]:
    """Pre-hooks accumulating each unit's per-input-column sum of squared activations (fp32), batch by batch."""
    sq: dict[str, torch.Tensor] = {}
    hooks = []
    for u in units:
        lin = u.linears["down"] if mode == "structured" else u.linears["w"]
        sq[u.name] = torch.zeros(lin.weight.shape[1], dtype=torch.float32, device=dev)

        def pre(mod, inp, _n=u.name):
            x = inp[0]
            sq[_n] += x.float().pow(2).reshape(-1, x.shape[-1]).sum(0)

        hooks.append(lin.register_forward_pre_hook(pre))
    return sq, hooks


def _raise_layer(state: PruneState, units: list[Unit], sq: dict, target, cfg: dict,
                 nm_selected: set[str] | None) -> None:
    """``target``: one ratio for every unit (float), or a ratio per unit name (dict; unstructured and structured
    modes; docs/allocation_headroom_plan.md). The selection within a unit is unchanged."""
    for u in units:
        if state.mode == "nm":
            if u.name in nm_selected:
                raise_unit(state, u.name, 0.5, sq, cfg)
        else:
            raise_unit(state, u.name, float(target[u.name]) if isinstance(target, dict) else target, sq, cfg)


@torch.no_grad()
def sequential_wanda(model, state: PruneState, dense: DenseStore, calib: torch.Tensor, target: float | dict,
                     cfg: dict, batch_size: int = 4, heartbeat=None, order: list[str] | None = None,
                     cache_inputs: bool = False, offload_masks: bool = False) -> PruneState:
    """Original Wanda: layer by layer, statistics gathered with earlier layers already pruned.

    ``order`` (nm mode only): units sorted from least to most sensitive; units are
    converted to N:M in that order until the global target is reached.

    ``cache_inputs=False`` (the default, the original code path): for every layer, the calibration batches run
    through the model from the embeddings, with the earlier layers already pruned, and stop after that layer
    (quadratic in depth). ``cache_inputs=True``: each batch's input to the first layer is captured once, and
    each layer's (pruned) output becomes the next layer's input, as in the published Wanda code
    (locuslab/wanda, ``prepare_calibration_input``). Same batches, same layer calls, same keyword arguments:
    the masks are identical (checked against the feasibility run's hashes, docs/study2_groundwork.md).

    ``offload_masks`` (cached path only): each layer's keep-masks move to the CPU once applied, so one bool
    mask set (one byte per prunable weight) is never resident on the GPU.
    """
    if cache_inputs:
        return _sequential_wanda_cached(model, state, dense, calib, target, cfg, batch_size, heartbeat, order,
                                        offload_masks)
    layers = decoder_layers(model)
    dev = next(model.parameters()).device
    by_layer: dict[int, list[Unit]] = {}
    for u in state.units:
        by_layer.setdefault(u.layer, []).append(u)
    nm_selected = _nm_selection(state, target, order)
    for li, layer in enumerate(layers):
        units = by_layer.get(li, [])
        if not units:
            continue
        sq, hooks = _stat_hooks(units, state.mode, dev)

        def stop(mod, inp, out):
            raise _Stop

        hooks.append(layer.register_forward_hook(stop))
        try:
            for i in range(0, calib.shape[0], batch_size):
                try:
                    model(input_ids=calib[i : i + batch_size].to(dev), use_cache=False)
                except _Stop:
                    pass
                if heartbeat:
                    heartbeat.beat("wanda", f"layer {li} batch {i}")
        finally:
            for h in hooks:
                h.remove()
        _raise_layer(state, units, sq, target, cfg, nm_selected)
        state.apply(dense, only=[u.name for u in units])
    return state


@torch.no_grad()
def capture_layer_inputs(model, calib: torch.Tensor, batch_size: int) -> list[tuple[torch.Tensor, dict]]:
    """Per calibration batch: the hidden states entering the first decoder layer and the keyword arguments the
    model passes to it (attention mask, position embeddings, position ids, ...). The forward stops there."""
    layers = decoder_layers(model)
    types = getattr(model.config, "layer_types", None)
    if types is not None and len(set(types[: len(layers)])) > 1:
        raise NotImplementedError("cached Wanda needs every layer to receive the same attention mask "
                                  f"(layer types {sorted(set(types))})")
    dev = next(model.parameters()).device
    got: list[tuple[torch.Tensor, dict]] = []

    def pre(mod, args, kwargs):
        if len(args) != 1:
            raise RuntimeError(f"unexpected positional arguments to the decoder layer: {len(args)}")
        got.append((args[0], dict(kwargs)))
        raise _Stop

    h = layers[0].register_forward_pre_hook(pre, with_kwargs=True)
    try:
        for i in range(0, calib.shape[0], batch_size):
            try:
                model(input_ids=calib[i : i + batch_size].to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    return got


@torch.no_grad()
def _sequential_wanda_cached(model, state: PruneState, dense: DenseStore, calib: torch.Tensor, target,
                             cfg: dict, batch_size: int, heartbeat, order, offload_masks: bool) -> PruneState:
    layers = decoder_layers(model)
    dev = next(model.parameters()).device
    by_layer: dict[int, list[Unit]] = {}
    for u in state.units:
        by_layer.setdefault(u.layer, []).append(u)
    nm_selected = _nm_selection(state, target, order)
    last = max(by_layer) if by_layer else -1
    cached = capture_layer_inputs(model, calib, batch_size)
    xs = [x for x, _ in cached]
    kws = [k for _, k in cached]
    del cached
    for li, layer in enumerate(layers):
        if li > last:
            break
        units = by_layer.get(li, [])
        if units:
            for u in units:  # the unit's mask is on the GPU while it is raised and applied
                state.masks[u.name] = state.masks[u.name].to(dev)
            sq, hooks = _stat_hooks(units, state.mode, dev)
            try:
                for b, x in enumerate(xs):
                    layer(x, **kws[b])
                    if heartbeat:
                        heartbeat.beat("wanda", f"layer {li} batch {b * batch_size}")
            finally:
                for h in hooks:
                    h.remove()
            _raise_layer(state, units, sq, target, cfg, nm_selected)
            state.apply(dense, only=[u.name for u in units])
            if offload_masks:
                for u in units:
                    state.masks[u.name] = state.masks[u.name].to("cpu")
        if li < last:  # this layer's output with its pruned weights is the next layer's input
            for b in range(len(xs)):
                out = layer(xs[b], **kws[b])
                xs[b] = out[0] if isinstance(out, tuple) else out
    return state
