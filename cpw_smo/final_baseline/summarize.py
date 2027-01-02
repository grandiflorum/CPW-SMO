from __future__ import annotations

import argparse
import json
import os

from cpw_smo.baseline import protocol
from cpw_smo.final_baseline import common


def summarize(method, out_dir, target_root=common.TARGET_ROOT,
              groups=None):
    from metrics.epe.epe_metrics import evaluate_root

    groups = list(groups or common.GROUPS)
    out_dir = protocol.resolve(out_dir)
    result = evaluate_root(protocol.resolve(target_root), out_dir, groups)
    common.write_json(os.path.join(out_dir, "epe_metrics.json"), result)
    exp = common.EXPECTED[method]
    summary = {"method": method, "groups": {}, "all_pass": True}
    for g in groups:
        cpw_path = os.path.join(out_dir, g, "cpw_metrics.json")
        if not os.path.exists(cpw_path):
            continue
        with open(cpw_path) as f:
            cpw = int(json.load(f)["common_window_mean"]["n_pass"])
        e = result["groups"][g]
        measured = {
            "cpw": cpw,
            "epe_mean_worst": float(e["EPE_mean_worst"]),
            "epe_std_worst": float(e["EPE_std_worst"]),
            "epe_mean_norm": float(e["EPE_mean_norm"]),
            "epe_std_norm": float(e["EPE_std_norm"]),
        }
        t = exp[g]
        delta = {k: measured[k] - t[k] for k in measured}
        ok = (abs(delta["cpw"]) <= 1.0 and
              all(abs(delta[k]) <= 0.25 for k in
                  ("epe_mean_worst", "epe_std_worst", "epe_mean_norm",
                   "epe_std_norm")))
        extra = {}
        cal_path = os.path.join(out_dir, g, "calibration.json")
        if os.path.exists(cal_path):
            with open(cal_path) as f:
                c = json.load(f)
            extra = {"source": c.get("source"),
                     "smoothness": c.get("smoothness"),
                     "raw": c.get("raw"),
                     "calibration": {"steps": c.get("calibration", {}).get("steps"),
                                     "n_repaired_curves":
                                         c.get("calibration", {}).get("n_repaired_curves")}}
        summary["groups"][g] = {
            "measured": measured, "expected": t, "delta": delta,
            "within_tolerance": bool(ok), **extra}
        summary["all_pass"] = summary["all_pass"] and bool(ok)
    common.write_json(os.path.join(out_dir, "summary.json"), summary)
    return summary


def write_results_md(summary, path):
    lines = [f"# {summary['method']} baseline final results", "",
             "| group | CPW | /exp | EPE_mean_worst | /exp | EPE_std_worst | /exp "
             "| EPE_mean_norm | /exp | EPE_std_norm | /exp | pass |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for g, row in summary["groups"].items():
        m, t = row["measured"], row["expected"]
        lines.append(
            f"| {g} | {m['cpw']} | {t['cpw']:.0f} "
            f"| {m['epe_mean_worst']:.3f} | {t['epe_mean_worst']:.3f} "
            f"| {m['epe_std_worst']:.3f} | {t['epe_std_worst']:.3f} "
            f"| {m['epe_mean_norm']:.3f} | {t['epe_mean_norm']:.3f} "
            f"| {m['epe_std_norm']:.3f} | {t['epe_std_norm']:.3f} "
            f"| {'yes' if row['within_tolerance'] else 'no'} |")
    lines += ["", f"all groups within tolerance: **{summary['all_pass']}**", ""]
    lines += ["## Source optimisation and mask smoothness", "",
              "| group | source L1 vs init | cosine | source depth | m2 | m4 "
              "| max curve turn (deg) | max curvature (/nm) | repaired curves |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g, row in summary["groups"].items():
        s = row.get("source") or {}
        st = s.get("source_structure", {})
        sm = row.get("smoothness") or {}
        cal = row.get("calibration") or {}
        lines.append(
            f"| {g} | {s.get('l1', float('nan')):.3f} "
            f"| {s.get('cosine', float('nan')):.3f} "
            f"| {st.get('depth', float('nan')):.3f} "
            f"| {st.get('m2', float('nan')):.3f} "
            f"| {st.get('m4', float('nan')):.3f} "
            f"| {sm.get('worst_max_turn_deg', float('nan')):.1f} "
            f"| {sm.get('worst_max_curvature_per_nm', float('nan')):.2f} "
            f"| {cal.get('n_repaired_curves', '')} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--target_root", default=common.TARGET_ROOT)
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "results", args.method)
    s = summarize(args.method, out_dir, args.target_root)
    write_results_md(s, os.path.join(protocol.resolve(out_dir), "RESULTS.md"))
    print(json.dumps(s, indent=2, default=str)[:4000])
    print("all_pass", s["all_pass"])


if __name__ == "__main__":
    main()
