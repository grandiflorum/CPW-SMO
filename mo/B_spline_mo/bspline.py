import torch
import torch.nn as nn
from torch import Tensor

_MATRIX = torch.tensor(
    [
        [-1, 3, -3, 1],
        [3, -6, 3, 0],
        [-3, 0, 3, 0],
        [1, 4, 1, 0],
    ],
    dtype=torch.float32,
)

def _bspline_basis(u: Tensor) -> Tensor:

    u2 = u * u
    u3 = u2 * u
    one = torch.ones_like(u)
    u_pow = torch.stack([u3, u2, u, one], dim=-1)
    M = _MATRIX.to(device=u.device, dtype=u.dtype)
    basis = u_pow @ M / 6.0
    return basis

class ClosedCubicBSpline(nn.Module):

    def __init__(self, control_points: Tensor, _clone: bool = True):

        super().__init__()
        if control_points.dim() != 2 or control_points.shape[-1] != 2:
            raise ValueError(
                f"control_points must be (n, 2), got {control_points.shape}"
            )
        self.n = control_points.shape[0]
        if _clone:
            self.ctrl_pts = nn.Parameter(control_points.float().clone())
        else:
            self.ctrl_pts = control_points.float() if not isinstance(control_points, nn.Parameter) else control_points

    def _padded_ctrl(self) -> Tensor:

        return torch.cat(
            [self.ctrl_pts[-2:], self.ctrl_pts, self.ctrl_pts[:2]], dim=0
        )

    def evaluate(self, t: Tensor) -> Tensor:

        K = t.shape[0]
        device = t.device
        dtype = t.dtype

        j = torch.floor(t).long() % self.n
        u = t - torch.floor(t)

        basis = _bspline_basis(u)

        padded = self._padded_ctrl()
        j_pad = j + 1
        idx = torch.stack([j_pad, j_pad + 1, j_pad + 2, j_pad + 3], dim=-1)
        ctrl_block = padded[idx]

        result = torch.einsum("kb,kbd->kd", basis, ctrl_block)
        return result

    def sample_polygon(self, samples_per_segment: int = 6) -> Tensor:

        total = self.n * samples_per_segment
        t = torch.linspace(
            0, self.n, total + 1, device=self.ctrl_pts.device, dtype=torch.float32
        )[:-1]
        return self.evaluate(t)
