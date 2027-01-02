
import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .config import BSplineMOConfig
from .bspline import ClosedCubicBSpline
from .mask_model import BSplineMask
from .initialization import (
    initialize_main_features,
    initialize_srafs,
    differentiable_redistribute_curve,
)
from .polygon_ft import mask_spectrum_from_curves
from .constraints import compute_shape_energy, constraint_from_config


def _setup_hopkins_import():
    proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    hopkins_root = os.path.join(proj_root, "lithosim", "gen_hopkins")
    for p in [proj_root, hopkins_root]:
        if p not in sys.path:
            sys.path.insert(0, p)



def _forward_epe(
    mask_model: BSplineMask,
    target: Tensor,
    doses: Tensor,
    defocuses: Tensor,
    socs0,
    socs2,
    config: BSplineMOConfig,
    edge_target,
    curves_override=None,
) -> Tuple[Tensor, Tensor, Tensor, float, float]:
    from imaging.aerial import (
        compute_intensity, compute_aerial_image, fourier_upsample, working_stride,
    )
    from ret_loss import epe_pw_loss_mo

    stride = working_stride(
        mask_model.H, mask_model.W, mask_model.pixel_size_nm, config.working_pixel_nm,
    )
    pixel_nm = mask_model.pixel_size_nm * stride

    if curves_override is not None:
        mask_spectrum = mask_spectrum_from_curves(
            curves_override, mask_model.H // stride, mask_model.W // stride,
            pixel_nm, mask_model.wavelength_nm,
            mask_model.na, mask_model.freq_margin,
            mask_model.samples_per_segment,
        )
    elif stride > 1:
        mask_spectrum = mask_spectrum_from_curves(
            list(mask_model.curves), mask_model.H // stride, mask_model.W // stride,
            pixel_nm, mask_model.wavelength_nm,
            mask_model.na, mask_model.freq_margin,
            mask_model.samples_per_segment,
        )
    else:
        mask_spectrum = mask_model()
    I0 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs0, pixel_nm, config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )
    I2 = fourier_upsample(
        compute_intensity(
            mask_spectrum, socs2, pixel_nm, config.wavelength_nm, config.na,
        ),
        mask_model.H, mask_model.W,
    )
    aerial_images = []
    for dose in doses:
        for defocus in defocuses:
            aerial = compute_aerial_image(
                I0, I2,
                dose_ratio=dose.item() if isinstance(dose, Tensor) else float(dose),
                defocus_nm=defocus.item() if isinstance(defocus, Tensor) else float(defocus),
            )
            aerial_images.append(aerial)
    loss = epe_pw_loss_mo(
        aerial_images, edge_target,
        threshold=config.resist_threshold,
        tau=config.pw.tau,
        epe_vio_nm=config.pw.epe_vio_nm,
        pixel_size_nm=config.pixel_size_nm,
        max_search_nm=config.pw.max_search_nm,
        target=target,
        mse_weight=config.pw.mse_weight,
        resist_steepness=config.loss_resist_steepness,
        w_epe_margin=config.pw.w_epe_margin,
    )

    mse_raw = 0.0
    if target is not None:
        with torch.no_grad():
            for aerial in aerial_images:
                R_c = torch.sigmoid(
                    config.loss_resist_steepness * (aerial - config.resist_threshold)
                )
                mse_raw += F.mse_loss(R_c, target, reduction="sum").item()
        mse_raw *= config.pw.mse_weight

    epe_raw = loss.item() - mse_raw
    return loss, I0, I2, epe_raw, mse_raw


def _maybe_redistribute(mask_model: BSplineMask, iteration: int, config: BSplineMOConfig):
    if (config.redistribute_interval > 0
            and iteration > 0
            and iteration % config.redistribute_interval == 0):
        redist_curves = []
        for c in mask_model.curves:
            new_ctrl = differentiable_redistribute_curve(c, tau=0.005)
            redist_curves.append(ClosedCubicBSpline(new_ctrl, _clone=False))
        return redist_curves
    return None



def optimize_mask(
    socs0,
    socs2,
    mask_model: BSplineMask,
    edge_target,
    target: Tensor,
    config: BSplineMOConfig,
    device: torch.device,
    *,
    verbose: bool = True,
    save_dir: Optional[str] = None,
    save_interval: int = 50,
) -> List[Dict]:
    from imaging.aerial import compute_intensity, compute_aerial_image
    from imaging.resist import sigmoid_threshold

    curves = list(mask_model.curves)
    constraint = constraint_from_config(curves, config)
    if constraint is not None and verbose:
        print(f"  Distance constraint: d_min={config.al_d_min_nm}nm, "
              f"ρ={constraint.rho:.1f}, α={config.al_soft_alpha}")

    doses = torch.tensor(config.pw.doses, device=device)
    defocuses = torch.tensor(config.pw.defocuses_nm, device=device)
    n_conditions = max(len(doses) * len(defocuses), 1)

    history: List[Dict] = []
    best_loss = float("inf")
    t_start = time.time()

    if constraint is not None:
        n_outer = config.mo_outer_iters
        n_inner = max(1, config.mo_inner_iters)
        total_iters = n_outer * n_inner
        if verbose:
            print(f"\nStarting AL optimization "
                  f"({n_outer} outer × {n_inner} inner "
                  f"= {total_iters} total steps)...")
            print(f"  PW conditions: {n_conditions}")

        global_iter = 0
        for outer_iter in range(n_outer):
            optimizer = torch.optim.Adam(
                mask_model.parameters(),
                lr=config.lr,
                weight_decay=config.weight_decay,
            )

            for inner_iter in range(n_inner):
                optimizer.zero_grad()

                redist_curves = _maybe_redistribute(mask_model, global_iter, config)
                epe_loss, I0, I2, epe_loss_val, mse_val = _forward_epe(
                    mask_model, target, doses, defocuses,
                    socs0, socs2, config, edge_target,
                    curves_override=redist_curves,
                )

                if redist_curves is not None:
                    penalty = torch.tensor(0.0, device=device)
                    violations = {}
                else:
                    penalty, violations = constraint.compute_violations_and_loss()

                active_curves = (
                    redist_curves if redist_curves is not None
                    else list(mask_model.curves)
                )
                shape_e = compute_shape_energy(
                    active_curves, config.w_tension, config.w_bend,
                )

                loss = epe_loss + penalty + shape_e
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    mask_model.parameters(), max_norm=100.0,
                )
                optimizer.step()

                epe_raw = epe_loss_val
                mse_raw = mse_val
                loss_val = loss.item()
                pen_val = penalty.item() if isinstance(penalty, Tensor) else penalty
                shape_val = shape_e.item()

                metrics = {
                    "iteration": global_iter,
                    "outer_iter": outer_iter,
                    "inner_iter": inner_iter,
                    "loss": loss_val,
                    "epe": epe_raw,
                    "mse": mse_raw,
                    "penalty": pen_val,
                    "max_violation": constraint.max_violation(violations),
                    "rho": constraint.rho,
                    "n_active_pairs": len(violations),
                }
                history.append(metrics)

                should_log = (
                    (outer_iter == 0 and inner_iter == 0)
                    or (global_iter + 1) % save_interval == 0
                )

                if should_log:
                    with torch.no_grad():
                        aerial_nom = compute_aerial_image(
                            I0, I2, dose_ratio=1.0, defocus_nm=0.0,
                        )
                        resist_nom = sigmoid_threshold(
                            aerial_nom, config.resist_threshold,
                            config.resist_steepness,
                        )
                        mse_nom = F.mse_loss(resist_nom, target).item()

                    if verbose:
                        elapsed = time.time() - t_start
                        print(
                            f"  [{global_iter+1:5d}] outer={outer_iter+1}/{n_outer} "
                            f"inner={inner_iter+1}/{n_inner} "
                            f"loss={loss_val:.4f} (epe={epe_raw:.4f} "
                            f"mse={mse_raw:.4f} pen={pen_val:.4f} "
                            f"shape={shape_val:.4f}) "
                            f"max_v={constraint.max_violation(violations):.2f}nm "
                            f"ρ={constraint.rho:.1f} "
                            f"mse_nom={mse_nom:.6f} t={elapsed:.1f}s"
                        )

                    if loss_val < best_loss:
                        best_loss = loss_val

                    if save_dir:
                        _save_results(
                            Path(save_dir), global_iter, mask_model,
                            resist_nom, aerial_nom, target,
                        )

                global_iter += 1

            _, violations = constraint.compute_violations_and_loss()
            constraint.update_multipliers(violations)
            max_v = constraint.max_violation(violations)
            n_active = len(violations)
            if verbose:
                print(f"  --- AL outer {outer_iter+1}/{n_outer}: "
                      f"max_violation={max_v:.2f}nm, active_pairs={n_active}, "
                      f"ρ={constraint.rho:.1f}")

            if constraint.convergence_measure(violations) < config.al_tolerance:
                if verbose:
                    print(f"  Converged: max violation < {config.al_tolerance}nm")
                break

            constraint.increase_penalty(config.al_rho_growth)

    else:
        optimizer = torch.optim.Adam(
            mask_model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        if verbose:
            print(f"\nStarting optimization ({(config.mo_outer_iters * config.mo_inner_iters)} iterations)...")
            print(f"  PW conditions: {n_conditions}")

        for iteration in range((config.mo_outer_iters * config.mo_inner_iters)):
            optimizer.zero_grad()

            redist_curves = _maybe_redistribute(mask_model, iteration, config)
            epe_loss, I0, I2, epe_loss_val, mse_val = _forward_epe(
                mask_model, target, doses, defocuses,
                socs0, socs2, config, edge_target,
                curves_override=redist_curves,
            )
            active_curves = (
                redist_curves if redist_curves is not None
                else list(mask_model.curves)
            )
            shape_e = compute_shape_energy(
                active_curves, config.w_tension, config.w_bend,
            )
            loss = epe_loss + shape_e
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                mask_model.parameters(), max_norm=100.0,
            )
            optimizer.step()

            epe_raw = epe_loss_val
            mse_raw = mse_val
            loss_val = loss.item()
            metrics = {"iteration": iteration, "loss": loss_val, "epe": epe_raw,
                       "mse": mse_raw, "shape": shape_e.item()}
            history.append(metrics)

            if verbose and (iteration == 0 or (iteration + 1) % save_interval == 0):
                with torch.no_grad():
                    aerial_nom = compute_aerial_image(
                        I0, I2, dose_ratio=1.0, defocus_nm=0.0,
                    )
                    resist_nom = sigmoid_threshold(
                        aerial_nom, config.resist_threshold,
                        config.resist_steepness,
                    )
                    mse_nom = F.mse_loss(resist_nom, target).item()
                    resist_binary = (resist_nom >= 0.5).float()
                    binary_mse = F.mse_loss(resist_binary, target).item()

                metrics["mse_nominal"] = mse_nom
                metrics["binary_mse"] = binary_mse

                elapsed = time.time() - t_start
                print(
                    f"  [{iteration+1:4d}/{(config.mo_outer_iters * config.mo_inner_iters)}] "
                    f"loss={loss_val:.4f} (epe={epe_raw:.4f} "
                    f"mse={mse_raw:.4f} shape={shape_e.item():.4f})  "
                    f"mse_nom={mse_nom:.6f}  "
                    f"binary_mse={binary_mse:.6f}  "
                    f"t={elapsed:.1f}s"
                )

            if loss_val < best_loss:
                best_loss = loss_val

            if save_dir and (iteration == 0 or (iteration + 1) % save_interval == 0):
                _save_results(
                    Path(save_dir), iteration, mask_model,
                    None, None, target, config,
                )

    elapsed = time.time() - t_start
    if verbose:
        print(f"\nOptimization finished in {elapsed:.1f}s ({elapsed/60:.1f}min)")
        print(f"  Best loss: {best_loss:.6f}")

    return history



def run_optimization(
    config: BSplineMOConfig,
    target: Tensor,
    source_path: str,
    device: torch.device,
) -> Tuple[BSplineMask, List[Dict]]:
    _setup_hopkins_import()

    from ret_loss import epe_pw_loss_mo, extract_edges_general, EdgeTarget
    from so.doe_so.source_io import socs_from_png_source

    H, W = target.shape

    print("Loading SOCS kernels...")
    socs0, socs2 = socs_from_png_source(
        source_path, config,
        config.n_kernels_socs0, config.n_kernels_socs2, device,
        sigma_max=float(getattr(config, "sigma_max", 1.0)),
    )
    print(
        f"  SOCS0: {len(socs0.eigenvalues)} kernels, "
        f"sum λ = {socs0.eigenvalues.sum().item():.4f}"
    )
    print(
        f"  SOCS2: {len(socs2.eigenvalues)} kernels, "
        f"sum λ = {socs2.eigenvalues.sum().item():.4f}"
    )

    print("Initializing mask curves...")

    main_ctrl_pts = initialize_main_features(target, config.n_ctrl_pts, device)
    print(f"  Main features: {len(main_ctrl_pts)}")
    for i, pts in enumerate(main_ctrl_pts):
        print(f"    Feature {i}: {pts.shape[0]} control points")

    if config.use_ctm_init:
        print("  Initializing SRAFs via CTM...")
        from .ctm import ctm_initialize_srafs

        sraf_ctrl_pts = ctm_initialize_srafs(
            target, source_path, config, device, socs0, socs2,
        )
    else:
        sraf_ctrl_pts = initialize_srafs(
            target,
            config.n_srafs,
            config.sraf_radius_nm,
            config.n_sraf_ctrl_pts,
            config.sraf_min_edge_dist_nm,
            device,
        )
    print(f"  SRAFs: {len(sraf_ctrl_pts)}")

    curves = []
    for pts in main_ctrl_pts:
        curves.append(ClosedCubicBSpline(pts))
    for pts in sraf_ctrl_pts:
        curves.append(ClosedCubicBSpline(pts))

    mask_model = BSplineMask(
        curves,
        H,
        W,
        config.pixel_size_nm,
        config.wavelength_nm,
        config.na,
        config.freq_margin,
        config.polygon_samples_per_segment,
    )
    mask_model.to(device)

    total_ctrl = sum(c.n for c in curves)
    print(f"  Total control points: {total_ctrl}")

    print("Preprocessing target edges for EPE loss...")
    edge_target = extract_edges_general(
        target, num_points=config.pw.num_points, device=device,
    )
    print(f"  {edge_target.num_points} evaluation points placed")

    save_dir = config.save_dir if config.save_dir else None
    history = optimize_mask(
        socs0, socs2, mask_model, edge_target, target,
        config, device,
        verbose=True,
        save_dir=save_dir,
        save_interval=config.save_interval,
    )

    return mask_model, history


def _save_results(
    save_dir: Path,
    iteration: int,
    mask_model: BSplineMask,
    resist,
    aerial,
    target: Tensor,
    config=None,
):
    tag = f"iter_{iteration+1:04d}"
    mask_np = mask_model.render_mask()
    _save_image(mask_np, save_dir / f"mask_{tag}.png", "Mask", "gray")

    if resist is not None:
        _save_image(
            resist.detach().cpu().numpy(),
            save_dir / f"resist_{tag}.png",
            "Resist",
            "inferno",
        )
    if aerial is not None:
        _save_image(
            aerial.detach().cpu().numpy(),
            save_dir / f"aerial_{tag}.png",
            "Aerial",
            "inferno",
        )

    _save_image(
        target.detach().cpu().numpy(),
        save_dir / f"target.png",
        "Target",
        "gray",
    )


def _save_image(arr: np.ndarray, path: Path, title: str, cmap: str):
    import cv2

    a = np.asarray(arr, dtype=np.float32)
    lo = float(a.min()) if a.size else 0.0
    hi = float(a.max()) if a.size else 1.0
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        hi = lo + 1.0
    img8 = np.rint(np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)
    if str(cmap).lower() == "gray":
        out = img8
    else:
        code = {
            "inferno": cv2.COLORMAP_INFERNO,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "hot": cv2.COLORMAP_HOT,
        }.get(str(cmap).lower(), cv2.COLORMAP_VIRIDIS)
        out = cv2.applyColorMap(img8, code)
    cv2.imwrite(str(path), out)
