
from __future__ import annotations

import glob
import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GROUPS: Tuple[str, ...] = ("CHIP-1", "CHIP-2", "CHIP-3", "CHIP-4", "ICCAD-L", "ICCAD-M")
TARGET_ROOT = "testdata"
INIT_SOURCE_PATH = "init_source.npy"
CANVAS = "full"
BOTTLENECK_RULE = "as_drawn_cpw_init_argmin_worst_epe"
PROTOCOL_NAME = "final_eval_paired_v1"
PROTOCOL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protocol.json")


def resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(PROJ_ROOT, path)


def default_config():
    from cpw_smo.pbgd_cpw_smo.config import CPWSMOConfig

    return CPWSMOConfig()


def protocol_record(cfg) -> Dict:
    pw = cfg.pw
    return {
        "name": PROTOCOL_NAME,
        "groups": list(GROUPS),
        "target_root": TARGET_ROOT,
        "init_source": INIT_SOURCE_PATH,
        "canvas": CANVAS,
        "bottleneck_rule": BOTTLENECK_RULE,
        "metric": {
            "doses": [float(d) for d in pw.doses],
            "defocuses_nm": [float(z) for z in pw.defocuses_nm],
            "epe_vio_nm": float(pw.epe_vio_nm),
            "corner_angle_deg": float(pw.corner_angle_deg),
            "metric_corner_exclude_nm": float(pw.metric_corner_exclude_nm),
            "max_search_nm": float(pw.max_search_nm),
            "K_samples": int(pw.K_samples),
            "num_points": int(pw.num_points),
        },
        "optics": {
            "wavelength_nm": float(cfg.so.wavelength_nm),
            "na": float(cfg.so.na),
            "n_medium": float(cfg.so.n_medium),
            "sigma_max": float(cfg.so.sigma_max),
            "N_s": int(cfg.so.N_s),
            "n_kernels_socs0": int(cfg.so.n_kernels_socs0),
            "n_kernels_socs2": int(cfg.so.n_kernels_socs2),
            "pixel_size_nm": float(cfg.mo.pixel_size_nm),
            "working_pixel_nm": float(cfg.mo.working_pixel_nm),
            "resist_threshold": float(cfg.mo.resist_threshold),
            "socs_backend": str(cfg.socs_backend),
        },
    }


def protocol_hash(record: Dict) -> str:
    payload = {k: v for k, v in record.items() if k != "hash"}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def write_protocol(path: Optional[str] = None, cfg=None) -> Dict:
    cfg = cfg if cfg is not None else default_config()
    record = protocol_record(cfg)
    stamped = dict(record)
    stamped["hash"] = protocol_hash(record)
    path = path or PROTOCOL_PATH
    with open(path, "w") as handle:
        json.dump(stamped, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return stamped


def group_paths(group: str, target_root: str = TARGET_ROOT) -> List[str]:
    folder = resolve(target_root) if not os.path.isabs(target_root) else target_root
    folder = os.path.join(folder, group)
    paths = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not paths:
        raise FileNotFoundError(f"no PNGs for group {group!r} under {folder}")
    return paths


def load_init_source(cfg, device: torch.device, path: str = INIT_SOURCE_PATH) -> Tensor:
    import numpy as np

    from cpw_smo.generative_cpw_smo.dataset import load_source_png, prepare_init_source

    full = resolve(path)
    if full.endswith(".npy"):
        source = torch.from_numpy(np.load(full)).float()
    else:
        source = load_source_png(full, device=device)
    return prepare_init_source(source, int(cfg.so.N_s)).to(device)


def load_group_targets(paths: List[str], device: torch.device) -> Tuple[List[Tensor], List[str]]:
    from cpw_smo.generative_cpw_smo.dataset import load_target_png

    targets = [load_target_png(p, device) for p in paths]
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return targets, names


def score_pattern(target: Tensor, socs, cfg, device: torch.device) -> Dict:
    from metrics.cpw import (
        common_window,
        evaluate_epes,
        filter_corner_edges,
        mirror_defocus_grid,
        pass_grid,
    )
    from ret_loss.edge_target import extract_edges_general

    from .evaluate import pixel_mask_intensities

    socs0, socs2 = socs
    edge = extract_edges_general(target, num_points=cfg.pw.num_points, device=device)
    metric_edges = filter_corner_edges(
        edge, target,
        angle_deg=cfg.pw.corner_angle_deg,
        exclude_nm=cfg.pw.metric_corner_exclude_nm,
        pixel_size_nm=cfg.mo.pixel_size_nm,
    )
    conditions = [(float(d), float(z)) for d, z in cfg.pw.process_conditions]
    doses = sorted({d for d, _ in conditions})
    defocuses = sorted({z for _, z in conditions})
    rows = []
    with torch.no_grad():
        I0, I2 = pixel_mask_intensities(target, socs0, socs2, cfg)
        for dose, defocus in conditions:
            mean_abs, max_abs, p99_abs = evaluate_epes(
                I0, I2, dose, defocus, metric_edges,
                cfg.mo.pixel_size_nm, cfg.pw.max_search_nm,
                cfg.pw.K_samples, cfg.mo.resist_threshold,
            )
            rows.append({
                "dose": dose,
                "defocus_nm": defocus,
                "mean_abs_epe_nm": mean_abs,
                "max_abs_epe_nm": max_abs,
                "p99_abs_epe_nm": p99_abs,
            })
    half = pass_grid({"p": rows}, doses, defocuses, "mean_abs_epe_nm", cfg.pw.epe_vio_nm)
    full, full_defocuses = mirror_defocus_grid(half, defocuses)
    window = common_window(full, doses, full_defocuses)
    return {
        "cpw_init": int(window["n_pass"]),
        "worst_mean_abs_epe_nm": float(max(r["mean_abs_epe_nm"] for r in rows)),
    }


def rank_patterns(
    paths: List[str],
    init_source: Tensor,
    cfg,
    device: torch.device,
    socs=None,
) -> List[Dict]:
    from .evaluate import socs_from_source

    if socs is None:
        socs = socs_from_source(init_source, cfg, device)
    targets, names = load_group_targets(paths, device)
    rows = []
    for path, name, target in zip(paths, names, targets):
        score = score_pattern(target, socs, cfg, device)
        rows.append({"name": name, "path": path, **score})
    rows.sort(key=lambda r: (r["cpw_init"], -r["worst_mean_abs_epe_nm"], r["name"]))
    return rows


def bottleneck_pattern(
    paths: List[str],
    init_source: Tensor,
    cfg,
    device: torch.device,
    socs=None,
) -> Tuple[Dict, List[Dict]]:
    ranking = rank_patterns(paths, init_source, cfg, device, socs)
    return ranking[0], ranking
