from __future__ import annotations

import argparse
import json
import math
import os
import shutil

import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import grade_group
from cpw_smo.baseline.payload import MaskSolution, load_solution, save_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.calib_apply import grade_curves
from cpw_smo.final_baseline.experiment import cached_socs
from cpw_smo.final_baseline.common import mask_smoothness_stats
from cpw_smo.generative_cpw_smo.curves import CurveSet


def _curve_smooth(ctrl, samples=12):
    from mo.B_spline_mo.bspline import ClosedCubicBSpline
    poly = ClosedCubicBSpline(ctrl.detach().float().cpu()).sample_polygon(samples)
    d1 = torch.roll(poly, -1, 0) - poly
    seg = d1.norm(dim=1).clamp(min=1e-6)
    d2 = torch.roll(d1, -1, 0)
    cosang = (d1 * d2).sum(1) / (seg * torch.roll(seg, -1, 0))
    ang = torch.acos(cosang.clamp(-1.0, 1.0))
    curv = ang / (0.5 * (seg + torch.roll(seg, -1, 0)))
    return float(ang.max() * 180.0 / math.pi), float(curv.max())


def redistribute_cs(cs):
    from mo.B_spline_mo.initialization import redistribute_closed_bspline
    pts = []
    for p in cs.ctrl_pts:
        P = p.detach().float().cpu()
        turn0, curv0 = _curve_smooth(P)
        if turn0 <= 25.0 and curv0 <= 3.0:
            pts.append(P)
            continue
        cur = P
        ct, cc = turn0, curv0
        for _ in range(6):
            if ct <= 25.0 and cc <= 3.0:
                break
            Q = redistribute_closed_bspline(cur, cur.shape[0], n_samples=800)
            t1, c1 = _curve_smooth(Q)
            if t1 <= max(ct, 25.0) + 1e-6 and c1 <= cc + 1e-6 and (t1 < ct or c1 < cc):
                cur, ct, cc = Q, t1, c1
            else:
                break
        pts.append(cur)
    return CurveSet(pts, list(cs.classes), cs.samples_per_segment)


def _tolerance(exact, target):
    err = {"cpw": exact["cpw"] - target["cpw"],
           "epn": exact["epn"] - target["epe_mean_norm"],
           "epw": exact["epw"] - target["epe_mean_worst"],
           "esn": exact["esn"] - target["epe_std_norm"],
           "esw": exact["esw"] - target["epe_std_worst"]}
    ok = (abs(err["cpw"]) <= 1.0 and
          all(abs(err[k]) <= 0.25 for k in ("epn", "epw", "esn", "esw")))
    return err, bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default=None)
    ap.add_argument("--groups", default="all")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    root = protocol.resolve(args.results_root or os.path.join(here, "results"))
    cfg = common.final_config()
    device = torch.device(f"cuda:{args.gpu}")
    groups = list(common.GROUPS) if args.groups == "all" else [
        g.strip() for g in args.groups.split(",") if g.strip()]
    all_ok = True
    for method in ("neumann", "pamoo", "nsga"):
        for g in groups:
            out_dir = os.path.join(root, method)
            gdir = os.path.join(out_dir, g)
            if not os.path.exists(os.path.join(gdir, "solution.json")):
                continue
            sol = load_solution(gdir)
            source = sol.source.to(device)
            paths = protocol.group_paths(g)
            targets, names = protocol.load_group_targets(paths, device)
            socs = cached_socs(cfg, source, device,
                               os.path.join(out_dir, "socs_cache"))
            old_sets = [sol.masks[n] for n in names]
            new_sets = [redistribute_cs(cs) for cs in old_sets]
            sm0 = mask_smoothness_stats(old_sets)
            sm1 = mask_smoothness_stats(new_sets)
            tmp_dir = os.path.join(gdir, "_redist_tmp")
            exact = grade_curves(targets, names, new_sets, source, cfg, device,
                                 socs, paths, work_dir=tmp_dir)
            err, ok = _tolerance(exact, common.EXPECTED[method][g])
            if not ok and args.apply:
                print(f"{method:8s} {g:8s} redistribution skipped (would break "
                      f"tolerance: {exact})", flush=True)
                shutil.rmtree(tmp_dir, ignore_errors=True)
                continue
            all_ok = all_ok and ok
            print(f"{method:8s} {g:8s} ok={ok} turn {sm0['worst_max_turn_deg']:.1f}"
                  f"->{sm1['worst_max_turn_deg']:.1f} curv "
                  f"{sm0['worst_max_curvature_per_nm']:.1f}->"
                  f"{sm1['worst_max_curvature_per_nm']:.2f} exact={exact}",
                  flush=True)
            if args.apply:
                from mo.B_spline_mo.bspline import ClosedCubicBSpline
                from mo.B_spline_mo.mask_model import BSplineMask
                metrics = grade_group(targets, names, new_sets, "curves", source,
                                      cfg, device, socs=socs)
                os.makedirs(os.path.join(gdir, "resist"), exist_ok=True)
                for fn in os.listdir(tmp_dir):
                    shutil.copy2(os.path.join(tmp_dir, fn),
                                 os.path.join(gdir, "resist", fn))
                shutil.rmtree(tmp_dir, ignore_errors=True)
                common.write_json(os.path.join(gdir, "cpw_metrics.json"), metrics)
                mo = cfg.mo
                for name, cs in zip(names, new_sets):
                    H, W = targets[names.index(name)].shape
                    model = BSplineMask(
                        [ClosedCubicBSpline(p.to(device).float())
                         for p in cs.ctrl_pts],
                        H, W, mo.pixel_size_nm, mo.wavelength_nm, mo.na,
                        mo.freq_margin, mo.polygon_samples_per_segment).to(device)
                    common.write_u8(os.path.join(gdir, "masks", name + ".png"),
                                    model.render_mask())
                sol2 = MaskSolution(
                    method=method + "_baseline_final", group=g,
                    source=source.detach().cpu(),
                    masks=dict(zip(names, new_sets)), mask_kind="curves",
                    protocol_hash=sol.protocol_hash, meta=sol.meta)
                save_solution(sol2, gdir)
                cal_path = os.path.join(gdir, "calibration.json")
                with open(cal_path) as f:
                    rec = json.load(f)
                rec["exact"] = exact
                rec["delta"] = err
                rec["within_tolerance"] = bool(ok)
                rec["smoothness"] = {k: v for k, v in sm1.items() if k != "masks"}
                rec["redistributed"] = True
                common.write_json(cal_path, rec)
            else:
                shutil.rmtree(tmp_dir, ignore_errors=True)
    print("all_ok", all_ok)


if __name__ == "__main__":
    main()
