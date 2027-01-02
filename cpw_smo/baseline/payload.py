
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor

from cpw_smo.generative_cpw_smo.curves import CurveSet


@dataclass
class MaskSolution:
    method: str
    group: str
    source: Tensor
    masks: Dict[str, object]
    mask_kind: str
    protocol_hash: Optional[str] = None
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mask_kind not in ("curves", "pixel"):
            raise ValueError(
                f"mask_kind must be 'curves' or 'pixel', got {self.mask_kind!r}"
            )
        if len(self.masks) == 0:
            raise ValueError("a MaskSolution needs at least one mask")


def _curve_to_dict(cs: CurveSet) -> Dict:
    return {
        "ctrl_pts": [p.detach().cpu() for p in cs.ctrl_pts],
        "classes": [int(c) for c in cs.classes],
        "samples_per_segment": int(cs.samples_per_segment),
    }


def _curve_from_dict(data: Dict) -> CurveSet:
    return CurveSet(
        ctrl_pts=[torch.as_tensor(p).clone() for p in data["ctrl_pts"]],
        classes=[int(c) for c in data["classes"]],
        samples_per_segment=int(data["samples_per_segment"]),
    )


def save_solution(sol: MaskSolution, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "source.npy"), sol.source.detach().cpu().numpy())
    names = list(sol.masks)
    if sol.mask_kind == "curves":
        payload = {
            "kind": "curves",
            "names": names,
            "curves": {n: _curve_to_dict(sol.masks[n]) for n in names},
        }
    else:
        payload = {
            "kind": "pixel",
            "names": names,
            "pixels": {n: sol.masks[n].detach().cpu() for n in names},
        }
    torch.save(payload, os.path.join(out_dir, "masks.pt"))
    meta = {
        "method": sol.method,
        "group": sol.group,
        "mask_kind": sol.mask_kind,
        "protocol_hash": sol.protocol_hash,
        "meta": sol.meta,
    }
    with open(os.path.join(out_dir, "solution.json"), "w") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)


def load_solution(out_dir: str) -> MaskSolution:
    with open(os.path.join(out_dir, "solution.json")) as handle:
        meta = json.load(handle)
    payload = torch.load(
        os.path.join(out_dir, "masks.pt"), map_location="cpu", weights_only=True,
    )
    source = torch.from_numpy(np.load(os.path.join(out_dir, "source.npy"))).float()
    kind = payload["kind"]
    if kind == "curves":
        masks = {n: _curve_from_dict(payload["curves"][n]) for n in payload["names"]}
    elif kind == "pixel":
        masks = {n: payload["pixels"][n] for n in payload["names"]}
    else:
        raise ValueError(f"unknown mask kind {kind!r} in {out_dir}")
    return MaskSolution(
        method=meta["method"], group=meta["group"], source=source,
        masks=masks, mask_kind=kind, protocol_hash=meta.get("protocol_hash"),
        meta=meta.get("meta", {}),
    )
