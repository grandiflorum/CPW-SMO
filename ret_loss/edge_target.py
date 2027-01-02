from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor


@dataclass
class EdgeTarget:

    positions: Tensor
    normals: Tensor
    H: int
    W: int

    @property
    def num_points(self) -> int:
        return self.positions.shape[0]

    def to(self, device: torch.device) -> "EdgeTarget":

        return EdgeTarget(
            positions=self.positions.to(device),
            normals=self.normals.to(device),
            H=self.H,
            W=self.W,
        )


def _tensor_to_binary_numpy(target: Tensor) -> np.ndarray:

    binary = (target.detach() >= 0.5).to(torch.uint8)
    arr = binary.mul_(255).cpu().numpy()
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return arr


def _extract_contours(binary_img: np.ndarray) -> List[np.ndarray]:

    contours, _ = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    result = []
    for c in contours:
        c = c.squeeze(1)
        if c.ndim != 2 or c.shape[0] < 4:
            continue
        result.append(c.astype(np.float64))
    if not result:
        raise ValueError("No valid contours found in target image")
    return result


def extract_edges_general(
    target: Tensor,
    num_points: int = 200,
    smoothing_window: int = 5,
    device: Optional[torch.device] = None,
) -> EdgeTarget:

    if device is None:
        device = target.device
    H, W = target.shape

    target_np = _tensor_to_binary_numpy(target)
    contours = _extract_contours(target_np)

    all_positions = []
    all_normals = []

    for c in contours:
        positions, normals = _process_contour_general(
            c, target_np, num_points, smoothing_window, total_contours=len(contours)
        )
        all_positions.append(positions)
        all_normals.append(normals)

    if not all_positions:
        raise ValueError("No valid contour points extracted")

    positions_np = np.concatenate(all_positions, axis=0)
    normals_np = np.concatenate(all_normals, axis=0)

    if positions_np.shape[0] > num_points:
        indices = np.linspace(0, positions_np.shape[0] - 1, num_points, dtype=int)
        positions_np = positions_np[indices]
        normals_np = normals_np[indices]

    positions = torch.from_numpy(positions_np.astype(np.float32)).to(device)
    normals = torch.from_numpy(normals_np.astype(np.float32)).to(device)

    return EdgeTarget(positions=positions, normals=normals, H=H, W=W)

def _corner_points_np(target_img: np.ndarray, angle_deg: float = 60.0,
                      window: int = 4) -> np.ndarray:
    contours, _ = cv2.findContours(
        target_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    found = []
    for contour in contours:
        pts = contour[:, 0, :].astype(np.float64)
        n = len(pts)
        if n < 2 * window + 1:
            continue
        idx = np.arange(n)
        back = pts - pts[(idx - window) % n]
        forward = pts[(idx + window) % n] - pts
        denom = np.linalg.norm(back, axis=1) * np.linalg.norm(forward, axis=1)
        cosine = np.clip(
            (back * forward).sum(1) / np.maximum(denom, 1e-12), -1.0, 1.0
        )
        turn = np.degrees(np.arccos(cosine))
        hits = np.where(turn > angle_deg)[0]
        if len(hits):
            found.append(pts[hits])
    if not found:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate(found, axis=0)


def extract_edges_epe_metric(
    target: Tensor,
    num_points: int = 40,
    smoothing_window: int = 5,
    corner_angle_deg: float = 60.0,
    corner_exclude_nm: float = 10.0,
    pixel_size_nm: float = 1.0,
    device: Optional[torch.device] = None,
) -> EdgeTarget:
    if device is None:
        device = target.device
    H, W = target.shape
    target_np = _tensor_to_binary_numpy(target)
    contours = _extract_contours(target_np)
    lengths = []
    for c in contours:
        nxt = np.roll(c, -1, axis=0)
        lengths.append(float(np.linalg.norm(nxt - c, axis=1).sum()))
    lengths = np.asarray(lengths, dtype=np.float64)
    total = float(lengths.sum())
    if total <= 0:
        raise ValueError("Target has zero contour length")
    raw = num_points * lengths / total
    counts = np.floor(raw).astype(int)
    remain = int(num_points - counts.sum())
    if remain > 0:
        frac = raw - counts
        order = np.argsort(-frac, kind="stable")
        counts[order[:remain]] += 1

    positions, normals = [], []
    for c, n_c in zip(contours, counts):
        n_c = int(n_c)
        if n_c <= 0:
            continue
        N = len(c)
        half = max(1, smoothing_window // 2)
        i_prev = (np.arange(N) - half) % N
        i_next = (np.arange(N) + half) % N
        tang = c[i_next] - c[i_prev]
        t_norm = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = np.where(
            t_norm > 1e-10, tang / np.maximum(t_norm, 1e-10),
            np.array([1.0, 0.0]),
        )
        nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
        for i in range(N):
            probe = c[i] + 2.0 * nrm[i]
            px = max(0, min(int(round(probe[0])), W - 1))
            py = max(0, min(int(round(probe[1])), H - 1))
            if target_np[py, px] == 255:
                nrm[i] = -nrm[i]
        nxt = np.roll(c, -1, axis=0)
        seg = np.linalg.norm(nxt - c, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        if L <= 0:
            continue
        ds = (np.arange(n_c, dtype=np.float64) + 0.5) * L / n_c
        idx = np.clip(np.searchsorted(cum, ds, side="right") - 1, 0, N - 1)
        denom = np.maximum(seg[idx], 1e-12)
        t = (ds - cum[idx]) / denom
        pos = c[idx] + t[:, None] * (nxt[idx] - c[idx])
        positions.append(pos)
        normals.append(nrm[idx])
    if not positions:
        raise ValueError("No evaluation points placed")
    positions = np.concatenate(positions, axis=0)
    normals = np.concatenate(normals, axis=0)

    corners = _corner_points_np(target_np, corner_angle_deg)
    if len(corners):
        radius = corner_exclude_nm / pixel_size_nm
        d2 = ((positions[:, None, :] - corners[None, :, :]) ** 2).sum(-1)
        keep = d2.min(axis=1) > radius ** 2
        if keep.any():
            positions = positions[keep]
            normals = normals[keep]

    return EdgeTarget(
        positions=torch.from_numpy(positions.astype(np.float32)).to(device),
        normals=torch.from_numpy(normals.astype(np.float32)).to(device),
        H=H, W=W,
    )


def _process_contour_general(
    contour: np.ndarray,
    target_img: np.ndarray,
    num_points: int,
    smoothing_window: int,
    total_contours: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:

    H, W = target_img.shape
    N = len(contour)

    if N < smoothing_window + 2:
        smoothing_window = max(1, N // 2 - 1)

    diffs = np.diff(contour, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_length = cumulative[-1]

    if total_length < 1.0:
        return np.zeros((0, 2)), np.zeros((0, 2))

    half = smoothing_window // 2
    tangents = np.zeros_like(contour)
    for i in range(N):
        i_prev = (i - half) % N
        i_next = (i + half) % N
        tangent = contour[i_next] - contour[i_prev]
        t_norm = np.linalg.norm(tangent)
        if t_norm > 1e-10:
            tangents[i] = tangent / t_norm
        else:
            tangents[i] = np.array([1.0, 0.0])

    normals = np.zeros_like(contour)
    normals[:, 0] = tangents[:, 1]
    normals[:, 1] = -tangents[:, 0]

    for i in range(N):
        probe = contour[i] + 2.0 * normals[i]
        px, py = int(round(probe[0])), int(round(probe[1]))
        px = max(0, min(px, W - 1))
        py = max(0, min(py, H - 1))
        if target_img[py, px] == 255:
            normals[i] = -normals[i]

    n_samples = max(2, num_points // total_contours)
    sample_distances = np.linspace(0, total_length, n_samples, endpoint=False)
    sample_indices = np.searchsorted(cumulative, sample_distances) % N
    sample_indices = np.clip(sample_indices, 0, N - 1)

    return contour[sample_indices], normals[sample_indices]
