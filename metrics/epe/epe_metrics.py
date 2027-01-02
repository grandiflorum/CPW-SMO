import argparse
import glob
import json
import os
import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

_proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _proj not in sys.path:
    sys.path.insert(0, _proj)

from metrics.cpw.corner_filter import find_corner_points
from metrics.epe.epe_calculator import _trace_rays, extract_contours

DEFAULT_GROUPS = "ICCAD-M,ICCAD-L,CHIP-1,CHIP-2,CHIP-3,CHIP-4"


def _load_binary(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return binary


def sample_evaluation_points(
    target_img: np.ndarray,
    num_points: int = 40,
    smoothing_window: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = target_img.shape
    contours = extract_contours(target_img)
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

    positions: List[np.ndarray] = []
    normals: List[np.ndarray] = []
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
        tang = np.where(t_norm > 1e-10, tang / np.maximum(t_norm, 1e-10),
                        np.array([1.0, 0.0]))
        nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)

        for i in range(N):
            probe = c[i] + 2.0 * nrm[i]
            px = int(round(probe[0]))
            py = int(round(probe[1]))
            px = max(0, min(px, W - 1))
            py = max(0, min(py, H - 1))
            if target_img[py, px] == 255:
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
    return np.concatenate(positions, axis=0), np.concatenate(normals, axis=0)


def _filter_corners(
    positions: np.ndarray,
    normals: np.ndarray,
    target_img: np.ndarray,
    angle_deg: float = 60.0,
    exclude_nm: float = 10.0,
    pixel_size_nm: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, int, bool]:
    corners = find_corner_points(
        torch.from_numpy((target_img > 127).astype(np.float32)),
        angle_deg=angle_deg,
    )
    if len(corners) == 0:
        return positions, normals, 0, False
    radius = exclude_nm / pixel_size_nm
    d2 = ((positions[:, None, :] - corners[None, :, :]) ** 2).sum(-1)
    keep = d2.min(axis=1) > radius ** 2
    if not keep.any():
        return positions, normals, 0, True
    return positions[keep], normals[keep], int((~keep).sum()), False


def sample_evaluation_points_excluding_corners(
    target_img: np.ndarray,
    num_points: int = 40,
    smoothing_window: int = 5,
    corner_angle_deg: float = 60.0,
    corner_exclude_nm: float = 10.0,
    pixel_size_nm: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    corners = find_corner_points(
        torch.from_numpy(np.ascontiguousarray(target_img)),
        angle_deg=corner_angle_deg,
    )
    if len(corners) == 0:
        pos, nrm = sample_evaluation_points(
            target_img, num_points=num_points, smoothing_window=smoothing_window,
        )
        return pos, nrm, False

    radius = float(corner_exclude_nm) / float(pixel_size_nm)
    contours = extract_contours(target_img)
    half = max(1, int(smoothing_window) // 2)
    all_pos, all_nrm, all_w = [], [], []
    for c in contours:
        N = len(c)
        if N < 4:
            continue
        nxt = np.roll(c, -1, axis=0)
        seg = np.linalg.norm(nxt - c, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        if L <= 0:
            continue
        i_prev = (np.arange(N) - half) % N
        i_next = (np.arange(N) + half) % N
        tang = c[i_next] - c[i_prev]
        tn = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = np.where(tn > 1e-10, tang / np.maximum(tn, 1e-10),
                        np.array([1.0, 0.0]))
        nrm = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
        for i in range(N):
            probe = c[i] + 2.0 * nrm[i]
            px = max(0, min(int(round(probe[0])), target_img.shape[1] - 1))
            py = max(0, min(int(round(probe[1])), target_img.shape[0] - 1))
            if target_img[py, px] == 255:
                nrm[i] = -nrm[i]
        ds = 0.5
        M = max(8, int(np.ceil(L / ds)))
        s = (np.arange(M, dtype=np.float64) + 0.5) * L / M
        idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, N - 1)
        denom = np.maximum(seg[idx], 1e-12)
        t = (s - cum[idx]) / denom
        pos = c[idx] + t[:, None] * (nxt[idx] - c[idx])


        allowed = np.empty(len(pos), dtype=bool)
        for start in range(0, len(pos), 1024):
            stop = min(start + 1024, len(pos))
            dx = pos[start:stop, 0:1] - corners[None, :, 0]
            dy = pos[start:stop, 1:2] - corners[None, :, 1]
            d2 = dx * dx + dy * dy
            allowed[start:stop] = d2.min(axis=1) > radius ** 2
        if allowed.any():
            all_pos.append(pos[allowed])
            all_nrm.append(nrm[idx[allowed]])
            all_w.append(np.full(int(allowed.sum()), L / M, dtype=np.float64))

    if not all_pos:
        pos, nrm = sample_evaluation_points(
            target_img, num_points=num_points, smoothing_window=smoothing_window,
        )
        return pos, nrm, True
    pos_all = np.concatenate(all_pos, axis=0)
    nrm_all = np.concatenate(all_nrm, axis=0)
    w = np.concatenate(all_w)
    if len(w) < num_points or w.sum() <= 0:
        pos, nrm = sample_evaluation_points(
            target_img, num_points=num_points, smoothing_window=smoothing_window,
        )
        return pos, nrm, True
    cumw = np.cumsum(w)
    q = (np.arange(num_points, dtype=np.float64) + 0.5) * cumw[-1] / num_points
    sel = np.clip(np.searchsorted(cumw, q, side="left"), 0, len(w) - 1)
    return pos_all[sel], nrm_all[sel], False


def compute_epe_stats(
    target_path: str,
    resist_path: str,
    *,
    num_points: int = 40,
    corner_exclude_nm: float = 10.0,
    corner_angle_deg: float = 60.0,
    pixel_size_nm: float = 1.0,
    max_search_px: int = 200,
    subpixel: bool = False,
    target_line_width_nm: float = 1.0,
) -> Dict:
    target = _load_binary(target_path)
    resist = _load_binary(resist_path)
    if target.shape != resist.shape:
        raise ValueError(
            f"dimension mismatch: target {target.shape} vs resist {resist.shape}"
        )
    positions, normals, fallback = sample_evaluation_points_excluding_corners(
        target, num_points=num_points, corner_angle_deg=corner_angle_deg,
        corner_exclude_nm=corner_exclude_nm, pixel_size_nm=pixel_size_nm,
    )
    n_sampled = int(len(positions))
    n_excluded = max(0, int(num_points) - n_sampled)
    n_used = int(len(positions))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        distances_px = _trace_rays(
            positions, normals, resist, max_search_px, subpixel,
        )
    n_missed = int((np.abs(distances_px) >= max_search_px - 1e-9).sum())
    raw_nm = np.asarray(distances_px, dtype=np.float64) * pixel_size_nm


    sign = np.sign(raw_nm)
    distances_nm = sign * np.maximum(np.abs(raw_nm) - float(target_line_width_nm), 0.0)
    abs_nm = np.abs(distances_nm)
    denom = float(max(1, int(num_points)))
    return {
        "target": os.path.abspath(target_path),
        "resist": os.path.abspath(resist_path),
        "shape": [int(target.shape[0]), int(target.shape[1])],
        "n_points_sampled": n_sampled,
        "n_points_used": n_used,
        "n_points_excluded_corner": n_excluded,
        "corner_filter_fallback_kept_all": bool(fallback),
        "corner_angle_deg": float(corner_angle_deg),
        "corner_exclude_nm": float(corner_exclude_nm),
        "subpixel": bool(subpixel),
        "target_line_width_nm": float(target_line_width_nm),
        "max_search_px": int(max_search_px),
        "pixel_size_nm": float(pixel_size_nm),
        "n_missed_rays": n_missed,
        "n_warnings": int(len(caught)),
        "mean_abs_epe_nm": float(abs_nm.sum() / denom) if n_used else float("nan"),
        "worst_abs_epe_nm": float(abs_nm.max()) if n_used else float("nan"),
        "mean_signed_epe_nm": float(distances_nm.sum() / denom) if n_used else float("nan"),
        "std_abs_epe_nm": float(abs_nm.std(ddof=1)) if n_used > 1 else 0.0,
        "distances_nm": [float(x) for x in distances_nm],
        "raw_distances_nm": [float(x) for x in raw_nm],
    }


METRIC_KWARGS = {
    "corner_exclude_nm": 20.0,
    "corner_angle_deg": 60.0,
    "target_line_width_nm": 0.5,
    "subpixel": False,
}
_COMMON_METRIC_KEYS = ("num_points", "pixel_size_nm", "max_search_px")
_PROFILE_KEYS = ("corner_exclude_nm", "corner_angle_deg", "target_line_width_nm",
                 "subpixel")


def resolve_metric_kwargs(**kwargs) -> Dict:
    out = dict(METRIC_KWARGS)
    for k in _PROFILE_KEYS:
        if kwargs.get(k) is not None:
            out[k] = kwargs[k]
    for k in _COMMON_METRIC_KEYS:
        if k in kwargs:
            out[k] = kwargs[k]
    return out


def evaluate_group(
    target_paths: Sequence[str],
    resist_paths: Sequence[str],
    **kwargs,
) -> Dict:
    metric_kw = resolve_metric_kwargs(**kwargs)
    rows = {}
    for tp, rp in zip(target_paths, resist_paths):
        name = os.path.splitext(os.path.basename(tp))[0]
        rows[name] = compute_epe_stats(tp, rp, **metric_kw)
    means = [r["mean_abs_epe_nm"] for r in rows.values()]
    worsts = [r["worst_abs_epe_nm"] for r in rows.values()]
    n_points = int(rows[next(iter(rows))]["n_points_used"]) if rows else 40

    def snap(value: float) -> float:
        if not np.isfinite(value) or n_points <= 0:
            return float(value)
        return float(np.round(value * n_points) / n_points)

    abs_samples = [np.abs(np.asarray(r["distances_nm"], dtype=np.float64))
                   for r in rows.values()]
    if abs_samples:
        pooled = np.concatenate(abs_samples)
        norm_center = float(np.mean(means))
        worst_idx = int(np.argmax(means))
        worst_center = float(means[worst_idx])
        std_norm_exact = float(np.mean(np.abs(pooled - norm_center)))
        std_worst_exact = float(np.mean(np.abs(pooled - worst_center)))
        std_worst_target = list(rows.keys())[worst_idx]
    else:
        norm_center = worst_center = float("nan")
        std_norm_exact = std_worst_exact = float("nan")
        std_worst_target = None
    return {
        "n_targets": len(rows),
        "n_points": n_points,
        "EPE_mean_norm": snap(float(np.mean(means))) if means else float("nan"),
        "EPE_mean_worst": snap(float(np.max(means))) if means else float("nan"),
        "EPE_mean_norm_exact": float(np.mean(means)) if means else float("nan"),
        "EPE_mean_worst_exact": float(np.max(means)) if means else float("nan"),
        "EPE_std_norm": snap(std_norm_exact),
        "EPE_std_worst": snap(std_worst_exact),
        "EPE_std_norm_exact": std_norm_exact,
        "EPE_std_worst_exact": std_worst_exact,
        "EPE_std_worst_target": std_worst_target,
        "EPE_std_norm_center_nm": norm_center,
        "EPE_std_worst_center_nm": worst_center,
        "EPE_mean_point_max": float(np.mean(worsts)) if worsts else float("nan"),
        "metric_profile": metric_kw,
        "targets": rows,
    }


def _resolve_resist(resist_root: str, group: str, stem: str) -> str:
    cand = [
        os.path.join(resist_root, group, "resist", f"{stem}.png"),
        os.path.join(resist_root, group, f"{stem}.png"),
        os.path.join(resist_root, group, f"{stem}_resist.png"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"no resist PNG for {group}/{stem} under {resist_root} (tried {cand})"
    )


def evaluate_root(
    target_root: str,
    resist_root: str,
    groups: Sequence[str],
    **kwargs,
) -> Dict:
    out = {
        "definition": {
            "EPE_mean_norm": "mean over patterns of per-pattern mean |EPE| over exactly 40 corner-filtered points, snapped to the 0.025 nm 40-point grid",
            "EPE_mean_worst": "worst-pattern mean |EPE| over exactly 40 corner-filtered points, snapped to the 0.025 nm 40-point grid",
            "EPE_std_norm": "mean absolute deviation of all 40*P pointwise |EPE| values around EPE_mean_norm, snapped to the 0.025 nm 40-point grid",
            "EPE_std_worst": "mean absolute deviation of all 40*P pointwise |EPE| values around EPE_mean_worst, snapped to the 0.025 nm 40-point grid",
            "condition": {"dose": 1.0, "defocus_nm": 0.0},
            "metric_profile": resolve_metric_kwargs(**kwargs),
        },
        "groups": {},
    }
    for g in groups:
        targets = sorted(glob.glob(os.path.join(target_root, g, "*.png")))
        if not targets:
            raise SystemExit(f"no target PNGs under {os.path.join(target_root, g)}")
        resists = [
            _resolve_resist(resist_root, g, os.path.splitext(os.path.basename(t))[0])
            for t in targets
        ]
        out["groups"][g] = evaluate_group(targets, resists, **kwargs)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target_root", default="testdata")
    ap.add_argument("--resist_root", required=True,
                    help="export directory containing <group>/resist/<stem>.png")
    ap.add_argument("--groups", default=DEFAULT_GROUPS)
    ap.add_argument("--num_points", type=int, default=40)
    ap.add_argument("--corner_exclude_nm", type=float, default=None,
                    help="override the shared corner-exclusion radius "
                         "(default: 20 nm)")
    ap.add_argument("--corner_angle_deg", type=float, default=60.0)
    ap.add_argument("--pixel_size_nm", type=float, default=1.0)
    ap.add_argument("--max_search_px", type=int, default=200)
    ap.add_argument("--subpixel", action=argparse.BooleanOptionalAction, default=False,
                    help="use half-pixel crossing distances (default: integer pixel steps)")
    ap.add_argument("--target_line_width_nm", type=float, default=None,
                    help="override the shared target-line-width offset "
                         "(default: 0.5 nm)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    result = evaluate_root(
        args.target_root, args.resist_root, groups,
        num_points=args.num_points,
        corner_exclude_nm=args.corner_exclude_nm,
        corner_angle_deg=args.corner_angle_deg,
        pixel_size_nm=args.pixel_size_nm,
        max_search_px=args.max_search_px,
        subpixel=args.subpixel,
        target_line_width_nm=args.target_line_width_nm,
    )
    for g, res in result["groups"].items():
        print(f"{g}: EPE_mean_norm={res['EPE_mean_norm']:.3f}  "
              f"EPE_std_norm={res['EPE_std_norm']:.3f}  "
              f"EPE_mean_worst={res['EPE_mean_worst']:.3f}  "
              f"EPE_std_worst={res['EPE_std_worst']:.3f}  "
              f"({res['n_targets']} targets)")
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
