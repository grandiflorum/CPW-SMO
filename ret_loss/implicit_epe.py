from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

class ImplicitEPE(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        intensity: Tensor,
        positions: Tensor,
        normals: Tensor,
        t_samples: Tensor,
        threshold: float,
        pixel_size_nm: float,
        max_search_nm: float,
    ) -> Tensor:

        N = positions.shape[0]
        K = t_samples.shape[0]
        H, W = intensity.shape
        device = intensity.device

        sample_pts = (
            positions.unsqueeze(1)
            + t_samples.unsqueeze(0).unsqueeze(-1) * normals.unsqueeze(1)
        )

        grid_x = 2.0 * sample_pts[..., 0] / (W - 1) - 1.0
        grid_y = 2.0 * sample_pts[..., 1] / (H - 1) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        I_in = intensity.unsqueeze(0).unsqueeze(0)
        I_samples = F.grid_sample(
            I_in, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(0).squeeze(0)

        diff = I_samples - threshold
        signs = torch.sign(diff)

        sign_change = (signs[:, 1:] != signs[:, :-1]) & (signs[:, :-1] != 0)
        has_crossing = sign_change.any(dim=1)

        diff_k_all = diff[:, :-1]
        diff_k1_all = diff[:, 1:]
        denom_all = diff_k1_all - diff_k_all
        safe_denom = torch.where(
            denom_all.abs() > 1e-10, denom_all, torch.ones_like(denom_all)
        )
        alpha_all = torch.clamp(-diff_k_all / safe_denom, 0.0, 1.0)

        t_k_all = t_samples[:-1].unsqueeze(0).expand(N, -1)
        t_k1_all = t_samples[1:].unsqueeze(0).expand(N, -1)
        dt_all = t_k1_all - t_k_all

        t_crossings = t_k_all + alpha_all * dt_all

        t_crossings_masked = torch.where(
            sign_change,
            t_crossings,
            torch.full_like(t_crossings, float("inf")),
        )
        closest_idx = t_crossings_masked.abs().argmin(dim=1)
        batch_idx = torch.arange(N, device=device)
        epe_px_crossing = t_crossings[batch_idx, closest_idx]

        max_search_px = max_search_nm / pixel_size_nm

        all_above = (diff > 0).all(dim=1)
        all_below = (diff < 0).all(dim=1)

        epe_px = torch.where(
            has_crossing,
            epe_px_crossing,
            torch.where(all_above, max_search_px, -max_search_px),
        )

        no_crossing_no_sat = ~has_crossing & ~all_above & ~all_below
        if no_crossing_no_sat.any():
            closest_k = diff.abs().argmin(dim=1)
            epe_px[no_crossing_no_sat] = t_samples[closest_k[no_crossing_no_sat]]

        intersect_positions = positions + epe_px.unsqueeze(-1) * normals

        epes_nm = epe_px * pixel_size_nm

        ctx.save_for_backward(
            intensity,
            positions,
            normals,
            intersect_positions,
            has_crossing,
            all_above,
            all_below,
            epe_px,
        )
        ctx.threshold = threshold
        ctx.pixel_size_nm = pixel_size_nm
        ctx.max_search_nm = max_search_nm
        ctx.H = H
        ctx.W = W

        return epes_nm

    @staticmethod
    def backward(ctx, grad_epes: Tensor) -> Tuple:

        (
            intensity,
            positions,
            normals,
            intersect_positions,
            has_crossing,
            all_above,
            all_below,
            epe_px,
        ) = ctx.saved_tensors

        threshold = ctx.threshold
        pixel_size_nm = ctx.pixel_size_nm
        max_search_nm = ctx.max_search_nm
        H = ctx.H
        W = ctx.W
        device = intensity.device
        N = positions.shape[0]

        dL_dI = torch.zeros(H, W, device=device)
        eps = 1e-8

        if has_crossing.any():
            cross_idx = torch.where(has_crossing)[0]

            dI_dy = torch.zeros(H, W, device=device)
            dI_dx = torch.zeros(H, W, device=device)

            if H >= 3:
                dI_dy[1:-1, :] = (intensity[2:, :] - intensity[:-2, :]) / 2.0
            elif H == 2:
                dI_dy[0, :] = intensity[1, :] - intensity[0, :]
                dI_dy[1, :] = intensity[1, :] - intensity[0, :]

            if W >= 3:
                dI_dx[:, 1:-1] = (intensity[:, 2:] - intensity[:, :-2]) / 2.0
            elif W == 2:
                dI_dx[:, 0] = intensity[:, 1] - intensity[:, 0]
                dI_dx[:, 1] = intensity[:, 1] - intensity[:, 0]

            grad_img = torch.stack([dI_dx, dI_dy], dim=0).unsqueeze(0)

            x_star = intersect_positions[cross_idx, 0]
            y_star = intersect_positions[cross_idx, 1]
            grid_x = 2.0 * x_star / (W - 1) - 1.0
            grid_y = 2.0 * y_star / (H - 1) - 1.0
            grid_cross = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).unsqueeze(0)

            grad_at_cross = F.grid_sample(
                grad_img, grid_cross, mode="bilinear", padding_mode="border", align_corners=True
            )
            grad_at_cross = grad_at_cross[0, :, 0, :]

            n_cross = normals[cross_idx]
            dir_deriv = (
                n_cross[:, 0] * grad_at_cross[0, :]
                + n_cross[:, 1] * grad_at_cross[1, :]
            )

            weight = -pixel_size_nm / (dir_deriv + eps)
            max_search_px = max_search_nm / pixel_size_nm
            weight = torch.clamp(weight, -max_search_px * pixel_size_nm * 10.0, max_search_px * pixel_size_nm * 10.0)

            dL_dI_scalar = grad_epes[cross_idx] * weight

            _scatter_bilinear(dL_dI, x_star, y_star, dL_dI_scalar, H, W)

        sat_idx = torch.where(~has_crossing)[0]
        if sat_idx.numel() > 0:
            soft_gain = 5.0
            pos_sat = positions[sat_idx]

            grid_x_sat = 2.0 * pos_sat[:, 0] / (W - 1) - 1.0
            grid_y_sat = 2.0 * pos_sat[:, 1] / (H - 1) - 1.0
            grid_sat = torch.stack([grid_x_sat, grid_y_sat], dim=-1).unsqueeze(0).unsqueeze(0)

            I_at_pos = F.grid_sample(
                intensity.unsqueeze(0).unsqueeze(0),
                grid_sat, mode="bilinear", padding_mode="border", align_corners=True
            )
            I_at_pos = I_at_pos[0, 0, 0, :]

            grad_push = grad_epes[sat_idx] * soft_gain * (I_at_pos - threshold)

            x_sat = pos_sat[:, 0]
            y_sat = pos_sat[:, 1]
            _scatter_bilinear(dL_dI, x_sat, y_sat, grad_push, H, W)

        return dL_dI, None, None, None, None, None, None

def _scatter_bilinear(
    target: Tensor,
    x: Tensor,
    y: Tensor,
    values: Tensor,
    H: int,
    W: int,
) -> None:

    x = x.reshape(-1)
    y = y.reshape(-1)
    values = values.reshape(-1)

    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    x1 = x0 + 1
    y1 = y0 + 1

    wx = x - x0.float()
    wy = y - y0.float()

    x0 = torch.clamp(x0, 0, W - 1)
    x1 = torch.clamp(x1, 0, W - 1)
    y0 = torch.clamp(y0, 0, H - 1)
    y1 = torch.clamp(y1, 0, H - 1)

    target.index_put_((y0, x0), values * (1.0 - wx) * (1.0 - wy), accumulate=True)
    target.index_put_((y0, x1), values * wx * (1.0 - wy), accumulate=True)
    target.index_put_((y1, x0), values * (1.0 - wx) * wy, accumulate=True)
    target.index_put_((y1, x1), values * wx * wy, accumulate=True)
