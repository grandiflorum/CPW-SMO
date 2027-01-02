from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from torch import Tensor


def load_target_png(path: str, device: Optional[torch.device] = None) -> Tensor:

    from PIL import Image

    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.uint8, copy=True)
    t = torch.from_numpy(arr)
    if device is not None:
        t = t.to(device)
    return (t >= 128).to(torch.float32)

def load_source_png(path: str, device: Optional[torch.device] = None) -> Tensor:

    from PIL import Image

    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device)


@dataclass
class Crop:

    y0: int
    x0: int
    height: int
    width: int

    def apply(self, tensor: Tensor) -> Tensor:
        return tensor[self.y0:self.y0 + self.height, self.x0:self.x0 + self.width]


def content_crop(
    target: Tensor,
    margin_nm: float = 64.0,
    pixel_size_nm: float = 1.0,
    align_to: int = 1,
) -> Crop:

    rows = torch.any(target > 0.5, dim=1)
    cols = torch.any(target > 0.5, dim=0)
    if not bool(rows.any()):
        raise ValueError("target has no foreground; nothing to crop to")
    r = torch.nonzero(rows).flatten()
    c = torch.nonzero(cols).flatten()
    m = int(round(margin_nm / pixel_size_nm))
    H, W = target.shape
    y0 = max(int(r[0]) - m, 0)
    y1 = min(int(r[-1]) + m + 1, H)
    x0 = max(int(c[0]) - m, 0)
    x1 = min(int(c[-1]) + m + 1, W)

    side = max(y1 - y0, x1 - x0)
    if align_to > 1:
        aligned = -(-side // align_to) * align_to
        side = max(side, min(aligned, H, W))
    y0, x0 = _recentre(y0, y1, side, H), _recentre(x0, x1, side, W)
    return Crop(y0=y0, x0=x0, height=side, width=side)

def _recentre(lo: int, hi: int, side: int, limit: int) -> int:

    start = lo - (side - (hi - lo)) // 2
    return max(0, min(start, limit - side))

def prepare_init_source(source: Tensor, N_s: int, symmetrize: bool = True) -> Tensor:

    if source.dim() == 3:
        source = source[0]
    if source.shape == (N_s, N_s):
        out = source.to(torch.float32)
    else:
        import torch.nn.functional as F

        out = F.interpolate(
            source.to(torch.float32)[None, None], size=(N_s, N_s),
            mode="bilinear", align_corners=True,
        )[0, 0]
    out = out.clamp(min=0.0)
    if symmetrize:
        out = (
            out
            + torch.flip(out, dims=[-2])
            + torch.flip(out, dims=[-1])
            + torch.flip(torch.flip(out, dims=[-2]), dims=[-1])
        ) / 4.0
    total = out.sum()
    return out / total.clamp(min=1e-12)


def ar_target_batch(
    teachers: Sequence["CurveSet"], cfg, device: Optional[torch.device] = None,
    preserve_main_order: bool = False,
) -> Dict[str, Tensor]:

    from .curves import END, to_ar_target

    targets = [
        to_ar_target(
            cs, cfg.max_curves, cfg.n_ctrl_pts,
            sraf_spatial=bool(getattr(cfg, "sraf_spatial_order", True)),
            preserve_main_order=preserve_main_order,
        )
        for cs in teachers
    ]
    K = max(t.n_curves for t in targets)

    classes, ctrl, n_valid, mask = [], [], [], []
    for t in targets:
        pad = K - t.n_curves
        classes.append(torch.cat([
            t.classes[:-1], torch.full((pad,), END, dtype=torch.long), t.classes[-1:],
        ]))
        ctrl.append(torch.cat([t.ctrl_pts, torch.zeros(pad, cfg.n_ctrl_pts, 2)]))
        n_valid.append(torch.cat([t.n_valid, torch.zeros(pad, dtype=torch.long)]))
        step_mask = torch.zeros(K + 1, dtype=torch.bool)
        step_mask[: t.n_curves + 1] = True
        mask.append(step_mask)
    return {
        "classes": torch.stack(classes).unsqueeze(0).to(device),
        "ctrl_pts": torch.stack(ctrl).unsqueeze(0).to(device),
        "n_valid": torch.stack(n_valid).unsqueeze(0).to(device),
        "mask": torch.stack(mask).unsqueeze(0).to(device),
    }
