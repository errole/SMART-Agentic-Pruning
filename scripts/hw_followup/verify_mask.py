#!/usr/bin/env python
"""Check and apply a CAP-Prune Study 2 keep-mask (EXPLORATORY export; docs/hw_followup_plan.md in CAP-Prune).

Standalone: numpy and safetensors for the hash; transformers (with torch) only for --apply. No CAP-Prune import.

File format (safetensors, one file per mask)
--------------------------------------------
* One uint8 tensor per pruned linear layer, keyed by its Hugging Face parameter name
  (``model.layers.12.self_attn.q_proj.weight``). It holds ``np.packbits(keep.reshape(-1))``: the boolean keep-mask of
  that weight matrix (shape [out_features, in_features]; True = keep, False = pruned), flattened row-major, packed with
  numpy's default (big-endian) bit order.
* Metadata (all strings): ``shapes`` (JSON: name -> [rows, cols]), ``unit_names`` (JSON: name -> CAP-Prune unit name
  ``L12.q_proj``), ``mask_hash``, ``model``, ``revision``, ``level`` (layer sparsity), ``seed``, ``zeroed``.

The mask hash
-------------
CAP-Prune's ``unstructured_feasibility.mask_hash``: SHA-256 over the units in plain string order of their CAP-Prune
names (so ``L0.down_proj`` < ``L0.gate_proj`` < ... < ``L1.down_proj`` < ``L10.down_proj``), each contributing its
name (UTF-8) and then its packed bytes. The CAP-Prune name is ``L<layer>.<kind>``; it is derived from the Hugging Face
name and must equal the metadata's ``unit_names``.

Usage
-----
    python verify_mask.py MASK.safetensors [MORE.safetensors ...]
        recompute each file's hash and compare it with its metadata (and with --expect, if given: one file only)
    python verify_mask.py MASK.safetensors --apply [--device cuda] [--digest]
        also load the pinned model (metadata: model, revision) in bfloat16 and zero every pruned weight in place;
        --digest prints the SHA-256 of the masked weights (names sorted, then each weight's raw bf16 bytes)

In your own code: ``apply_mask(model, "MASK.safetensors")`` multiplies each named weight by its keep-mask.
Exit code 0 only if every check passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys

import numpy as np
from safetensors import safe_open

_NAME = re.compile(r"^model\.layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")
_ATTN = {"q_proj", "k_proj", "v_proj", "o_proj"}


def unit_name(hf_name: str) -> str:
    """``model.layers.12.self_attn.q_proj.weight`` -> ``L12.q_proj``."""
    m = _NAME.match(hf_name)
    if not m:
        raise ValueError(f"not a prunable linear weight name: {hf_name}")
    layer, block, kind = m.groups()
    if (kind in _ATTN) != (block == "self_attn"):
        raise ValueError(f"{hf_name}: {kind} is not in {block}")
    return f"L{int(layer)}.{kind}"


def hf_name(unit: str) -> str:
    """``L12.q_proj`` -> ``model.layers.12.self_attn.q_proj.weight`` (the inverse of ``unit_name``)."""
    layer, kind = unit[1:].split(".", 1)
    block = "self_attn" if kind in _ATTN else "mlp"
    return f"model.layers.{int(layer)}.{block}.{kind}.weight"


def read(path: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """(packed bytes per Hugging Face name, metadata)."""
    with safe_open(str(path), framework="np") as f:
        meta = dict(f.metadata() or {})
        packed = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in packed.items():
        if v.dtype != np.uint8 or v.ndim != 1:
            raise ValueError(f"{path}: {k} is {v.dtype} with {v.ndim} dimensions, expected 1-D uint8")
    return packed, meta


def mask_hash_of(packed: dict[str, np.ndarray]) -> str:
    """CAP-Prune's mask hash from packed bytes keyed by Hugging Face names."""
    by_unit = {unit_name(k): v for k, v in packed.items()}
    if len(by_unit) != len(packed):
        raise ValueError("two tensors map to the same unit name")
    h = hashlib.sha256()
    for n in sorted(by_unit):
        h.update(n.encode())
        h.update(np.ascontiguousarray(by_unit[n]).tobytes())
    return h.hexdigest()


def file_hash(path: str) -> str:
    return mask_hash_of(read(path)[0])


def unpack(packed: np.ndarray, shape) -> np.ndarray:
    """The boolean keep-mask (True = keep) of one weight matrix."""
    n = int(np.prod(shape))
    if packed.size != (n + 7) // 8:
        raise ValueError(f"{packed.size} packed bytes do not fit a {tuple(shape)} mask")
    return np.unpackbits(packed)[:n].astype(bool).reshape(tuple(shape))


def check(path: str, expect: str | None = None) -> dict:
    """Recompute the hash and check the metadata: names, shapes, the zeroed count, the per-row count within each layer
    (uniform per-row Wanda prunes int(cols x level) weights in every row)."""
    packed, meta = read(path)
    shapes = json.loads(meta["shapes"])
    units = json.loads(meta.get("unit_names", "{}"))
    problems = []
    if set(shapes) != set(packed):
        problems.append("the metadata shapes do not name the same tensors as the file")
    for k in packed:
        if units and units.get(k) != unit_name(k):
            problems.append(f"{k}: metadata unit name {units.get(k)} != {unit_name(k)}")
    level = float(meta["level"]) if "level" in meta else None
    zeroed, rows_ok = 0, True
    for k, v in packed.items():
        m = unpack(v, shapes[k])
        per_row = (~m).sum(axis=1)
        zeroed += int(per_row.sum())
        want = int(m.shape[1] * level) if level is not None else int(per_row[0])
        rows_ok &= bool(np.all(per_row == want))
    if "zeroed" in meta and int(meta["zeroed"]) != zeroed:
        problems.append(f"zeroed {zeroed} != metadata {meta['zeroed']}")
    if not rows_ok:
        problems.append("a row does not prune int(cols x level) weights")
    h = mask_hash_of(packed)
    if h != meta.get("mask_hash"):
        problems.append(f"hash {h} != metadata {meta.get('mask_hash')}")
    if expect is not None and h != expect:
        problems.append(f"hash {h} != expected {expect}")
    return {"file": str(path), "mask_hash": h, "metadata_hash": meta.get("mask_hash"), "tensors": len(packed),
            "zeroed": zeroed, "level": level, "per_row_exact": rows_ok, "ok": not problems, "problems": problems}


def apply_mask(model, path: str) -> dict:
    """Zero every pruned weight of ``model`` in place (weight *= keep-mask). Returns per-file counts."""
    import torch

    packed, meta = read(path)
    shapes = json.loads(meta["shapes"])
    params = dict(model.named_parameters())
    zeroed = 0
    with torch.no_grad():
        for k, v in packed.items():
            if k not in params:
                raise KeyError(f"{k} is not a parameter of this model")
            w = params[k]
            if tuple(w.shape) != tuple(shapes[k]):
                raise ValueError(f"{k}: model shape {tuple(w.shape)} != mask shape {tuple(shapes[k])}")
            keep = torch.from_numpy(unpack(v, shapes[k])).to(w.device)
            w.mul_(keep.to(w.dtype))
            zeroed += int((~keep).sum().item())
            if int((w[~keep] != 0).sum().item()):
                raise RuntimeError(f"{k}: a pruned weight is not zero after applying the mask")
    return {"tensors": len(packed), "zeroed": zeroed}


def weights_digest(model, names) -> str:
    """SHA-256 over the given weights: names sorted; each contributes its name and its raw bytes (bf16 viewed as int16)."""
    import torch

    params = dict(model.named_parameters())
    h = hashlib.sha256()
    for n in sorted(names):
        w = params[n].detach()
        h.update(n.encode())
        h.update(w.contiguous().view(torch.int16).cpu().numpy().tobytes())
    return h.hexdigest()


def load_pinned(meta: dict, device: str):
    import torch
    from transformers import AutoModelForCausalLM

    kw = dict(revision=meta["revision"], attn_implementation="sdpa", low_cpu_mem_usage=True)
    try:
        m = AutoModelForCausalLM.from_pretrained(meta["model"], dtype=torch.bfloat16, **kw)
    except TypeError:  # transformers < 4.56
        m = AutoModelForCausalLM.from_pretrained(meta["model"], torch_dtype=torch.bfloat16, **kw)
    return m.to(device).eval()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--expect", help="the expected mask hash (one file only)")
    ap.add_argument("--apply", action="store_true", help="load the pinned model and apply the (single) mask")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--digest", action="store_true", help="with --apply: print the masked weights' SHA-256")
    a = ap.parse_args(argv)
    if (a.expect or a.apply) and len(a.files) != 1:
        ap.error("--expect and --apply take exactly one file")
    ok = True
    for f in a.files:
        r = check(f, a.expect)
        ok &= r["ok"]
        print(json.dumps(r))
    if a.apply and ok:
        _, meta = read(a.files[0])
        model = load_pinned(meta, a.device)
        r = apply_mask(model, a.files[0])
        r["model"], r["revision"] = meta["model"], meta["revision"]
        if a.digest:
            r["weights_digest"] = weights_digest(model, json.loads(meta["shapes"]))
        print(json.dumps({"applied": r}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
