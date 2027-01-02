import os
import sys

import torch
import torch.nn.functional as F

_proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hop = os.path.join(_proj, "lithosim", "gen_hopkins")
for _p in [_proj, _hop]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

def pattern_epe_mse_working(
    curves, edge, target_coarse, s0, s2, cfg, H: int, W: int, device,
    conds, working_pixel_nm: float = 16.0, samples_per_segment: int = 2,
    use_checkpoint: bool = True, curve_chunk: int = 32,
    resist_steepness=None, guard=None, target_area=None, guard_margin=0.4,
    guard_conditions=None,
):
    from imaging.aerial import compute_intensity, working_stride
    from batch_mo.B_spline_batch_mo.segments import chunked_spectrum
    from mo.B_spline_mo.mask_model import BSplineMask
    from ret_loss.implicit_epe import ImplicitEPE

    mo = cfg.cpw.mo
    so = cfg.cpw.so
    stride = working_stride(H, W, mo.pixel_size_nm, working_pixel_nm)
    h, w = H // stride, W // stride
    ps = mo.pixel_size_nm * stride
    t_samples = torch.linspace(
        -cfg.pw.max_search_nm / ps, cfg.pw.max_search_nm / ps,
        int(cfg.pw.K_samples), device=device,
    )
    model = BSplineMask(
        list(curves), H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na,
        mo.freq_margin, samples_per_segment,
    )
    spec = chunked_spectrum(
        list(curves), model, chunk_size=curve_chunk,
        use_checkpoint=use_checkpoint, working_pixel_nm=working_pixel_nm,
    )
    I0 = compute_intensity(spec, s0, ps, mo.wavelength_nm, mo.na,
                           float(so.sigma_max))
    I2 = compute_intensity(spec, s2, ps, mo.wavelength_nm, mo.na,
                           float(so.sigma_max))
    ep = edge[0] if isinstance(edge, (tuple, list)) else edge
    pos = ep.positions.to(device).float() / ps
    nor = ep.normals.to(device).float()
    steep = float(mo.loss_resist_steepness if resist_steepness is None
                  else resist_steepness)
    ms, mses = [], []
    for dose, z in conds:
        Ic = float(dose) * (I0 + (float(z) ** 2) * I2)
        epe = ImplicitEPE.apply(
            Ic, pos, nor, t_samples, float(mo.resist_threshold), ps,
            float(cfg.pw.max_search_nm),
        )
        ms.append(epe.abs().mean())
        if guard is not None:
            if guard_conditions is not None:
                _gset = {(round(float(d), 4), round(float(z), 4))
                         for d, z in guard_conditions}
                if (round(float(dose), 4), round(float(z), 4)) not in _gset:
                    mses.append(torch.zeros((), device=device))
                    continue
            R = torch.sigmoid(steep * (Ic - float(mo.resist_threshold)))
            if target_area is None:
                ta = guard.sum().clamp_min(1.0)
            elif torch.is_tensor(target_area):
                ta = target_area.clamp_min(1.0)
            else:
                ta = max(float(target_area), 1.0)
            pen_pix = F.relu(R - float(guard_margin)) ** 2
            mses.append((pen_pix * guard).sum() / ta)
        elif target_coarse is not None:
            R = torch.sigmoid(steep * (Ic - float(mo.resist_threshold)))
            mses.append(((R - target_coarse) ** 2).mean())
    return torch.stack(ms), (torch.stack(mses) if mses else None)


def sraf_area_penalty(
    curves, classes, target_area, cap_ratio: float = 0.25,
    component_cap_ratio: float = 0.05,
):
    areas = []
    for c, cls in zip(curves, classes):
        if int(cls) != 1:
            continue
        verts = c.sample_polygon(3)
        x, y = verts[:, 0], verts[:, 1]
        areas.append(0.5 * torch.abs((x * y.roll(-1) - y * x.roll(-1)).sum()))
    if not areas:
        return torch.zeros((), device=curves[0].ctrl_pts.device
                           if curves else "cpu")
    ta = float(target_area)
    ta = max(ta, 1.0)
    total = torch.stack(areas).sum()
    pen = ((F.relu(total - float(cap_ratio) * ta) / ta) ** 2)
    comp_cap = float(component_cap_ratio) * ta
    for a in areas:
        pen = pen + (F.relu(a - comp_cap) / ta) ** 2
    return pen
