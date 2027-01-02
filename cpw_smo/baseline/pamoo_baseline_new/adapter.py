
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor


def default_budget() -> Dict:
    from smo.new_pamoo_smo.config import NewPAMOOConfig
    from mo.pure_B_spline_mo.config import PureBSplineMOConfig

    cfg = NewPAMOOConfig()
    mo = PureBSplineMOConfig()
    return {
        "n_outer_iters": int(cfg.n_outer_iters),
        "lower_iterations": int(cfg.lower_iterations),
        "init_source_steps": int(cfg.init_source_steps),
        "lr_source": float(cfg.lr_source),
        "pamoo_gamma": float(cfg.pamoo_gamma),
        "pamoo_n_iters": int(cfg.pamoo_n_iters),
        "pamoo_mo_blend": float(cfg.pamoo_mo_blend),
        "pamoo_reg_relative": float(cfg.pamoo_reg_relative),
        "pamoo_raw_losses": bool(cfg.pamoo_raw_losses),
        "adjoint_batch_size": int(cfg.adjoint_batch_size),
        "cold_start_lower": bool(cfg.cold_start_lower),
        "lr_mask": float(mo.lr),
        "n_ctrl_pts": int(mo.n_ctrl_pts),
        "w_tension": float(mo.w_tension),
        "w_bend": float(mo.w_bend),
        "redistribute_interval": int(mo.redistribute_interval),
        "working_pixel_nm": float(mo.working_pixel_nm),
        "mse_weight": float(cfg.mo.pw.mse_weight),
        "w_epe_margin": float(cfg.mo.pw.w_epe_margin),
    }


def build_config(protocol_cfg, budget: Optional[Dict] = None, save_dir: str = ""):
    from dataclasses import replace
    from smo.new_pamoo_smo.config import NewPAMOOConfig
    from so.doe_so.config import SOConfig
    from mo.pure_B_spline_mo.config import PureBSplineMOConfig

    b = {**default_budget(), **(budget or {})}
    pw = protocol_cfg.pw
    pw_overrides = {}
    for key in ("mse_weight", "w_epe_margin"):
        if key in b:
            pw_overrides[key] = float(b[key])
    if b.get("opt_doses") is not None:
        pw_overrides["doses"] = [float(d) for d in b["opt_doses"]]
    if b.get("opt_defocuses_nm") is not None:
        pw_overrides["defocuses_nm"] = [float(z) for z in b["opt_defocuses_nm"]]
    if any(pw_overrides.get(key) != getattr(pw, key, None)
           for key in pw_overrides):
        pw = replace(pw, **pw_overrides)

    condition_weights = None
    if b.get("condition_weights") is not None:
        condition_weights = tuple(float(w) for w in b["condition_weights"])
    elif b.get("defocus_weights") is not None or b.get("dose_weights") is not None:
        doses_w = b.get("dose_weights")
        defocus_w = b.get("defocus_weights")
        if doses_w is None:
            doses_w = [1.0] * len(pw.doses)
        if defocus_w is None:
            defocus_w = [1.0] * len(pw.defocuses_nm)
        if len(doses_w) != len(pw.doses):
            raise ValueError("dose_weights length must match pw.doses")
        if len(defocus_w) != len(pw.defocuses_nm):
            raise ValueError("defocus_weights length must match pw.defocuses_nm")
        condition_weights = tuple(
            float(dw) * float(zw) for dw in doses_w for zw in defocus_w
        )

    common = dict(
        wavelength_nm=float(protocol_cfg.so.wavelength_nm),
        na=float(protocol_cfg.so.na),
        n_medium=float(protocol_cfg.so.n_medium),
        N_s=int(protocol_cfg.so.N_s),
        n_kernels_socs0=int(protocol_cfg.so.n_kernels_socs0),
        n_kernels_socs2=int(protocol_cfg.so.n_kernels_socs2),
        pw=pw,
    )
    so = SOConfig(sigma_max=float(protocol_cfg.so.sigma_max), **common)
    mo = PureBSplineMOConfig(
        pixel_size_nm=float(protocol_cfg.mo.pixel_size_nm),
        resist_threshold=float(b.get(
            "opt_resist_threshold", protocol_cfg.mo.resist_threshold)),
        loss_resist_steepness=float(b.get(
            "opt_loss_resist_steepness", protocol_cfg.mo.loss_resist_steepness)),
        resist_steepness=float(protocol_cfg.mo.resist_steepness),
        freq_margin=float(protocol_cfg.mo.freq_margin),
        polygon_samples_per_segment=int(
            protocol_cfg.mo.polygon_samples_per_segment),
        working_pixel_nm=float(b["working_pixel_nm"]),
        n_ctrl_pts=int(b["n_ctrl_pts"]),
        lr=float(b["lr_mask"]),
        w_tension=float(b["w_tension"]),
        w_bend=float(b["w_bend"]),
        redistribute_interval=int(b["redistribute_interval"]),
        mo_outer_iters=1,
        mo_inner_iters=int(b["lower_iterations"]),
        condition_weights=condition_weights,
        save_dir="",
        **common,
    )
    return NewPAMOOConfig(
        so=so, mo=mo,
        pamoo_gamma=float(b["pamoo_gamma"]),
        pamoo_n_iters=int(b["pamoo_n_iters"]),
        pamoo_mo_blend=float(b.get("pamoo_mo_blend", 1.0)),
        pamoo_reg_relative=float(b.get("pamoo_reg_relative", 0.1)),
        pamoo_raw_losses=bool(b.get("pamoo_raw_losses", False)),
        n_outer_iters=int(b["n_outer_iters"]),
        lower_iterations=int(b["lower_iterations"]),
        init_source_steps=int(b["init_source_steps"]),
        lr_source=float(b["lr_source"]),
        adjoint_batch_size=int(b["adjoint_batch_size"]),
        cold_start_lower=bool(b["cold_start_lower"]),
        save_dir=save_dir,
        log_interval=max(1, int(b["n_outer_iters"])),
    )


def single_target_source(target: Tensor, protocol_cfg, device: torch.device,
                         budget: Optional[Dict] = None) -> Tensor:
    from smo.new_pamoo_smo.pamoo_smo import NewPAMOOSMO

    ncfg = build_config(protocol_cfg, budget)
    smo = NewPAMOOSMO(ncfg, device)
    smo.initialize(target, source_path=None)
    so_opt, _mask_model, _history = smo.run()
    return so_opt.forward_source_true().detach().to(device)


def mask_under_source(target: Tensor, socs, protocol_cfg, device: torch.device,
                      budget: Optional[Dict] = None):
    from mo.pure_B_spline_mo.initialization import build_mask_model
    from smo.new_pamoo_smo.mo_solver import optimize_pure_mask_pamoo
    from ret_loss.edge_target import extract_edges_general

    b = {**default_budget(), **(budget or {})}
    mo = build_config(protocol_cfg, budget).mo
    edge = extract_edges_general(
        target, num_points=protocol_cfg.pw.num_points, device=device,
    )
    model = build_mask_model(target, mo, device)
    socs0, socs2 = socs
    optimize_pure_mask_pamoo(
        socs0, socs2, model, edge, target, mo, device,
        iterations=int(b["lower_iterations"]),
        pamoo_gamma=float(b["pamoo_gamma"]),
        pamoo_n_iters=int(b["pamoo_n_iters"]),
        pamoo_blend=float(b.get("pamoo_mo_blend", 1.0)),
        pamoo_reg_relative=float(b.get("pamoo_reg_relative", 0.1)),
        pamoo_raw_losses=bool(b.get("pamoo_raw_losses", False)),
        verbose=False,
    )
    return model


def model_to_curve_set(model):
    from cpw_smo.generative_cpw_smo.curves import MAIN, CurveSet

    return CurveSet(
        ctrl_pts=[c.ctrl_pts.detach().cpu().clone() for c in model.curves],
        classes=[MAIN] * len(model.curves),
        samples_per_segment=int(model.samples_per_segment),
    )
