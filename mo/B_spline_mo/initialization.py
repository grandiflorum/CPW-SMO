
import math
from typing import List

import numpy as np
import torch
from torch import Tensor

from .bspline import ClosedCubicBSpline, _bspline_basis


def extract_target_contours(
    target: Tensor, min_vertices: int = 8, device: torch.device = None
) -> List[Tensor]:
    import cv2

    img = (target.detach() * 255).to(torch.uint8).cpu().numpy()
    img = np.ascontiguousarray(img)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    result = []
    for cnt in contours:
        verts = cnt[:, 0, :].astype(np.float32)
        if verts.shape[0] < min_vertices:
            continue
        t = torch.from_numpy(verts).to(device=device)
        result.append(t)

    return result


def _arc_length_resample(vertices: Tensor, n_samples: int) -> Tensor:
    K = vertices.shape[0]
    device = vertices.device

    verts_next = torch.roll(vertices, -1, dims=0)
    edges = verts_next - vertices
    edge_lens = torch.norm(edges, dim=-1)
    cum_len = torch.cat(
        [torch.zeros(1, device=device), torch.cumsum(edge_lens, dim=0)]
    )
    total_len = cum_len[-1]

    if total_len < 1e-9:
        return vertices[0:1].expand(n_samples, -1)

    sample_lens = torch.linspace(0, total_len, n_samples + 1, device=device)[:-1]

    edge_idx = torch.searchsorted(cum_len[:-1], sample_lens, right=True) - 1
    edge_idx = torch.clamp(edge_idx, 0, K - 1)

    t_start = cum_len[edge_idx]
    edge_len = edge_lens[edge_idx]
    local_t = torch.where(
        edge_len > 1e-12,
        (sample_lens - t_start) / edge_len,
        torch.zeros_like(sample_lens),
    )
    local_t = torch.clamp(local_t, 0.0, 1.0)

    v_start = vertices[edge_idx]
    v_end = verts_next[edge_idx]
    sampled = v_start + local_t.unsqueeze(-1) * (v_end - v_start)

    return sampled


def _differentiable_arc_length_resample(
    vertices: Tensor, n_samples: int, tau: float = 0.005
) -> Tensor:
    K = vertices.shape[0]
    device = vertices.device
    dtype = vertices.dtype

    verts_next = torch.roll(vertices, -1, dims=0)
    edges = verts_next - vertices
    edge_lens = torch.norm(edges, dim=-1)
    s = torch.cat([torch.zeros(1, device=device, dtype=dtype),
                   torch.cumsum(edge_lens, dim=0)])
    total = s[-1]

    if total < 1e-9:
        return vertices[0:1].expand(n_samples, -1)

    s_norm = s[:-1] / total
    s_norm_ext = torch.cat([s_norm, torch.ones(1, device=device, dtype=dtype)])
    verts_ext = torch.cat([vertices, vertices[0:1]], dim=0)

    t = torch.linspace(0, 1, n_samples + 1, device=device, dtype=dtype)[:-1]

    diff = t.unsqueeze(1) - s_norm_ext.unsqueeze(0)
    diff_cyclic = torch.minimum(torch.abs(diff), 1.0 - torch.abs(diff))
    logits = -(diff_cyclic ** 2) / (tau ** 2)
    w = torch.softmax(logits, dim=-1)

    return w @ verts_ext


def differentiable_fit_closed_bspline(
    vertices: Tensor,
    n_ctrl_pts: int,
    n_samples: int = 200,
    tau: float = 0.005,
) -> Tensor:
    device = vertices.device
    if n_ctrl_pts >= n_samples:
        n_samples = 2 * n_ctrl_pts

    sampled_verts = _differentiable_arc_length_resample(
        vertices, n_samples, tau=tau,
    )

    t_vals = torch.linspace(0, n_ctrl_pts, n_samples + 1, device=device)[:-1]

    A = torch.zeros(n_samples, n_ctrl_pts, device=device, dtype=vertices.dtype)

    j = torch.floor(t_vals).long() % n_ctrl_pts
    u = t_vals - torch.floor(t_vals)
    basis = _bspline_basis(u)

    cols = (torch.stack([j - 1, j, j + 1, j + 2], dim=-1) % n_ctrl_pts)
    A = A.scatter_add(1, cols, basis)

    reg = 1e-6 * torch.eye(n_ctrl_pts, device=device, dtype=vertices.dtype)
    AtA = A.T @ A + reg
    AtV = A.T @ sampled_verts
    L = torch.linalg.cholesky(AtA)
    ctrl_pts = torch.cholesky_solve(AtV, L)

    return ctrl_pts


def fit_closed_bspline(
    vertices: Tensor,
    n_ctrl_pts: int,
    n_samples: int = 200,
) -> Tensor:
    device = vertices.device
    K = vertices.shape[0]
    if n_ctrl_pts >= n_samples:
        n_samples = 2 * n_ctrl_pts

    sampled_verts = _arc_length_resample(vertices, n_samples)

    t_vals = torch.linspace(0, n_ctrl_pts, n_samples + 1, device=device)[:-1]

    A = torch.zeros(n_samples, n_ctrl_pts, device=device)

    j = torch.floor(t_vals).long() % n_ctrl_pts
    u = t_vals - torch.floor(t_vals)

    basis = _bspline_basis(u)

    cols = (
        torch.stack([j - 1, j, j + 1, j + 2], dim=-1) % n_ctrl_pts
    )

    A = A.scatter_add(1, cols, basis)

    reg = 1e-6 * torch.eye(n_ctrl_pts, device=device)
    AtA = A.T @ A + reg
    AtV = A.T @ sampled_verts

    L = torch.linalg.cholesky(AtA)
    ctrl_pts = torch.cholesky_solve(AtV, L)

    return ctrl_pts


def redistribute_closed_bspline(
    ctrl_pts: Tensor,
    n_ctrl_pts: int = None,
    n_samples: int = 400,
) -> Tensor:
    if n_ctrl_pts is None:
        n_ctrl_pts = ctrl_pts.shape[0]

    curve = ClosedCubicBSpline(ctrl_pts)
    device = ctrl_pts.device
    t = torch.linspace(0, curve.n, n_samples + 1, device=device)[:-1]
    points = curve.evaluate(t)

    return fit_closed_bspline(points, n_ctrl_pts)


def differentiable_redistribute_curve(
    curve: ClosedCubicBSpline,
    n_ctrl_pts: int = None,
    n_samples: int = 400,
    tau: float = 0.005,
) -> Tensor:
    if n_ctrl_pts is None:
        n_ctrl_pts = curve.n

    device = curve.ctrl_pts.device
    t = torch.linspace(0, curve.n, n_samples + 1, device=device)[:-1]
    points = curve.evaluate(t)

    return differentiable_fit_closed_bspline(
        points, n_ctrl_pts, n_samples=n_samples, tau=tau,
    )


def initialize_main_features(
    target: Tensor,
    n_ctrl_pts: int,
    device: torch.device = None,
) -> List[Tensor]:
    contours = extract_target_contours(target, device=device)
    curves = []
    for verts in contours:
        if verts.shape[0] < n_ctrl_pts:
            n_pts = max(8, verts.shape[0] // 4)
        else:
            n_pts = n_ctrl_pts
        ctrl_pts = fit_closed_bspline(verts, n_pts)
        curves.append(ctrl_pts)
    return curves


def initialize_srafs(
    target: Tensor,
    n_srafs: int,
    radius_nm: float,
    n_ctrl_pts: int,
    min_edge_dist_nm: float,
    device: torch.device = None,
    rng_seed: int = 42,
) -> List[Tensor]:
    import cv2

    rng = np.random.RandomState(rng_seed)

    H, W = target.shape
    img = (target.detach().cpu().numpy() * 255).astype(np.uint8)

    dist = cv2.distanceTransform(255 - img, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    blank_mask = (dist >= min_edge_dist_nm) & (img < 128)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    blank_mask = cv2.erode(blank_mask.astype(np.uint8), kernel).astype(bool)

    candidate_ys, candidate_xs = np.where(blank_mask)

    min_center_dist = min_edge_dist_nm + 2.0 * radius_nm
    chosen = []
    for idx in rng.permutation(len(candidate_ys)):
        if len(chosen) >= n_srafs:
            break
        cx = float(candidate_xs[idx])
        cy = float(candidate_ys[idx])
        if all(
            (cx - px) ** 2 + (cy - py) ** 2 >= min_center_dist ** 2
            for px, py in chosen
        ):
            chosen.append((cx, cy))

    compensation = math.cos(math.pi / n_ctrl_pts) ** 2
    r_ctrl = radius_nm / max(compensation, 1e-6)

    curves = []
    for cx, cy in chosen:
        theta = np.linspace(0, 2 * math.pi, n_ctrl_pts + 1)[:-1]
        px = cx + r_ctrl * np.cos(theta)
        py = cy + r_ctrl * np.sin(theta)

        ctrl_pts = torch.tensor(
            np.stack([px, py], axis=-1), dtype=torch.float32, device=device
        )
        curves.append(ctrl_pts)

    return curves
