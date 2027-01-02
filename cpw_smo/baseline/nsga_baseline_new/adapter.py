
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor


def default_budget() -> Dict:
    from smo.new_nsga_smo.config import NewNSGASMOConfig
    from mo.nsga_mo.config import NSGAMOConfig

    cfg = NewNSGASMOConfig()
    mo = NSGAMOConfig()
    return {
        "n_outer_iters": int(cfg.n_outer_iters),
        "ga_population_size": int(cfg.so.population_size),
        "ga_n_generations": int(cfg.so.n_generations),
        "N_r": int(cfg.so.N_r),
        "N_theta": int(cfg.so.N_theta),
        "mo_population_size": int(mo.population_size),
        "mo_n_generations": int(mo.n_generations),
        "n_ctrl_pts": int(mo.n_ctrl_pts),
        "samples_per_segment": int(mo.samples_per_segment),
        "max_disp_nm": float(mo.max_disp_nm),
        "init_noise_nm": float(mo.init_noise_nm),
        "init_bias_nm": float(mo.init_bias_nm),
        "working_pixel_nm": float(mo.working_pixel_nm),
        "mse_weight": float(mo.pw.mse_weight),
        "w_epe_margin": float(mo.pw.w_epe_margin),
        "opt_doses": None,
        "opt_defocuses_nm": None,
        "seed": int(mo.seed),
    }


def build_config(protocol_cfg, budget: Optional[Dict] = None, save_dir: str = ""):
    from dataclasses import replace
    from smo.new_nsga_smo.config import NewNSGASMOConfig
    from so.ga_so.config import GAConfig
    from mo.nsga_mo.config import NSGAMOConfig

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
    if any(pw_overrides.get(k) != getattr(pw, k, None) for k in pw_overrides):
        pw = replace(pw, **pw_overrides)

    common = dict(
        wavelength_nm=float(protocol_cfg.so.wavelength_nm),
        na=float(protocol_cfg.so.na),
        n_medium=float(protocol_cfg.so.n_medium),
        N_s=int(protocol_cfg.so.N_s),
        n_kernels_socs0=int(protocol_cfg.so.n_kernels_socs0),
        n_kernels_socs2=int(protocol_cfg.so.n_kernels_socs2),
        pw=pw,
    )
    so = GAConfig(
        sigma_max=float(protocol_cfg.so.sigma_max),
        resist_threshold=float(protocol_cfg.mo.resist_threshold),
        N_r=int(b["N_r"]),
        N_theta=int(b["N_theta"]),
        population_size=int(b["ga_population_size"]),
        n_generations=int(b["ga_n_generations"]),
        save_dir="",
        log_interval=1,
        **common,
    )
    mo = NSGAMOConfig(
        pixel_size_nm=float(protocol_cfg.mo.pixel_size_nm),
        working_pixel_nm=float(b["working_pixel_nm"]),
        freq_margin=float(protocol_cfg.mo.freq_margin),
        n_ctrl_pts=int(b["n_ctrl_pts"]),
        samples_per_segment=int(b["samples_per_segment"]),
        max_disp_nm=float(b["max_disp_nm"]),
        init_noise_nm=float(b["init_noise_nm"]),
        init_bias_nm=float(b["init_bias_nm"]),
        population_size=int(b["mo_population_size"]),
        n_generations=int(b["mo_n_generations"]),
        resist_threshold=float(protocol_cfg.mo.resist_threshold),
        resist_steepness=float(protocol_cfg.mo.resist_steepness),
        loss_resist_steepness=float(protocol_cfg.mo.loss_resist_steepness),
        seed=int(b["seed"]),
        save_dir="",
        **common,
    )
    return NewNSGASMOConfig(
        so=so,
        mo=mo,
        n_outer_iters=int(b["n_outer_iters"]),
        init_source_path="init_source.npy",
        seed=int(b["seed"]),
        save_dir=save_dir,
        log_interval=max(1, int(b["n_outer_iters"])),
    )


def single_target_source(target: Tensor, protocol_cfg, device: torch.device,
                         budget: Optional[Dict] = None) -> Tensor:
    from smo.new_nsga_smo.nsga_smo import NewNSGASMO

    ncfg = build_config(protocol_cfg, budget)
    smo = NewNSGASMO(ncfg, device)
    smo.initialize(target, source_path=None)
    source, _mask_model, _history = smo.run()
    return source.detach().to(device)


def mask_under_source(target: Tensor, socs, protocol_cfg, device: torch.device,
                      budget: Optional[Dict] = None):
    from mo.nsga_mo.optimizer import optimize_mask_nsga
    from ret_loss.edge_target import extract_edges_general

    ncfg = build_config(protocol_cfg, budget)
    edge = extract_edges_general(
        target, num_points=protocol_cfg.pw.num_points, device=device,
    )
    socs0, socs2 = socs
    model, _history = optimize_mask_nsga(
        socs0, socs2, target, ncfg.mo, device, edge_target=edge,
    )
    return model


def model_to_curve_set(model):
    from cpw_smo.generative_cpw_smo.curves import MAIN, CurveSet

    return CurveSet(
        ctrl_pts=[c.ctrl_pts.detach().cpu().clone() for c in model.curves],
        classes=[MAIN] * len(model.curves),
        samples_per_segment=int(model.samples_per_segment),
    )
