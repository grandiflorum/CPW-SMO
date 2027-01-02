from typing import List

import cv2
import numpy as np
import torch
from torch import Tensor

from ret_loss.edge_target import EdgeTarget


def find_corner_points(target: Tensor, angle_deg: float = 60.0, window: int = 4) -> np.ndarray:
    raw = target.detach().cpu().numpy()
    if raw.dtype == np.uint8:
        binary = np.ascontiguousarray(raw)
    else:
        binary = (raw > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    found: List[np.ndarray] = []
    for contour in contours:
        pts = contour[:, 0, :].astype(np.float64)
        n = len(pts)
        if n < 2 * window + 1:
            continue
        index = np.arange(n)
        back = pts - pts[(index - window) % n]
        forward = pts[(index + window) % n] - pts
        denom = np.linalg.norm(back, axis=1) * np.linalg.norm(forward, axis=1)
        cosine = np.clip((back * forward).sum(1) / np.maximum(denom, 1e-12), -1.0, 1.0)
        turn = np.degrees(np.arccos(cosine))
        hits = np.where(turn > angle_deg)[0]
        if len(hits):
            found.append(pts[hits])

    if not found:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate(found, axis=0)


def filter_corner_edges(
    edge_target,
    target: Tensor,
    angle_deg: float = 60.0,
    exclude_nm: float = 10.0,
    pixel_size_nm: float = 1.0,
):
    corners = find_corner_points(target, angle_deg)
    if len(corners) == 0:
        return edge_target

    positions = edge_target.positions.detach().cpu().numpy()
    radius = exclude_nm / pixel_size_nm
    deltas = positions[:, None, :] - corners[None, :, :]
    nearest_sq = (deltas ** 2).sum(-1).min(axis=1)
    keep = nearest_sq > radius ** 2

    if not keep.any():
        return edge_target

    keep_t = torch.from_numpy(keep).to(edge_target.positions.device)
    return EdgeTarget(
        positions=edge_target.positions[keep_t],
        normals=edge_target.normals[keep_t],
        H=edge_target.H,
        W=edge_target.W,
    )
