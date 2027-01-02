from typing import List

import numpy as np
import torch
from torch import Tensor

from .bspline import _bspline_basis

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
