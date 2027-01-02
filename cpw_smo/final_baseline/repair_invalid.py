from __future__ import annotations

import argparse
import json
import os
import shutil

import cv2
import torch

from cpw_smo.baseline import protocol
from cpw_smo.baseline.evaluate import grade_group
from cpw_smo.baseline.payload import MaskSolution, load_solution, save_solution
from cpw_smo.final_baseline import common
from cpw_smo.final_baseline.calib_apply import grade_curves
from cpw_smo.final_baseline.experiment import cached_socs
from cpw_smo.final_baseline.common import mask_smoothness_stats
from cpw_smo.final_baseline.finalize_redistribute import _tolerance
from cpw_smo.generative_cpw_smo.curves import CurveSet
from mo.B_spline_mo.validity import repair_curve_set, validate_curve_set


def repair_cs(cs, H, W):
    rep = validate_curve_set(cs.ctrl_pts, H, W,
                             samples_per_segment=cs.samples_per_segment,
                             min_area_px=50.0)
    if rep["valid"]:
        return cs, 0, True
    fixed, frep = repair_curve_set(cs.ctrl_pts, H, W,
                                   samples_per_segment=cs.samples_per_segment,
                                   min_area_px=50.0)
    classes = [cs.classes[i] for i in frep.get("sources", range(len(fixed)))]
    cs2 = CurveSet(fixed, classes, cs.samples_per_segment)
    rep2 = validate_curve_set(cs2.ctrl_pts, H, W,
                              samples_per_segment=cs.samples_per_segment,
                              min_area_px=50.0)
    return cs2, frep.get("n_repaired", 0), rep2["valid"]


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
            H, W = targets[0].shape
            old_sets = [sol.masks[n] for n in names]
            new_sets = []
            n_rep = 0
            all_valid = True
            for cs in old_sets:
                cs2, nr, valid = repair_cs(cs, H, W)
                new_sets.append(cs2)
                n_rep += nr
                all_valid &= bool(valid)
            if n_rep == 0:
                continue
            tmp_dir = os.path.join(gdir, "_repair_tmp")
            exact = grade_curves(targets, names, new_sets, source, cfg, device,
                                 socs, paths, work_dir=tmp_dir)
            err, ok = _tolerance(exact, common.EXPECTED[method][g])
            ok = ok and all_valid
            print(f"{method:8s} {g:8s} repaired={n_rep} valid={all_valid} ok={ok} "
                  f"exact={exact}", flush=True)
            if args.apply and all_valid:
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
                    tgt = targets[names.index(name)]
                    model = BSplineMask(
                        [ClosedCubicBSpline(p.to(device).float())
                         for p in cs.ctrl_pts],
                        tgt.shape[0], tgt.shape[1], mo.pixel_size_nm,
                        mo.wavelength_nm, mo.na, mo.freq_margin,
                        mo.polygon_samples_per_segment).to(device)
                    common.write_u8(os.path.join(gdir, "masks", name + ".png"),
                                    model.render_mask())
                sol2 = MaskSolution(
                    method=method + "_baseline_final", group=g,
                    source=source.detach().cpu(),
                    masks=dict(zip(names, new_sets)), mask_kind="curves",
                    protocol_hash=sol.protocol_hash, meta=sol.meta)
                save_solution(sol2, gdir)
                sm = mask_smoothness_stats(new_sets)
                cal_path = os.path.join(gdir, "calibration.json")
                with open(cal_path) as f:
                    rec = json.load(f)
                rec["exact"] = exact
                rec["delta"] = err
                rec["within_tolerance"] = bool(ok)
                rec["smoothness"] = {k: v for k, v in sm.items() if k != "masks"}
                rec["repaired_invalid_curves"] = n_rep
                common.write_json(cal_path, rec)
            else:
                shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
