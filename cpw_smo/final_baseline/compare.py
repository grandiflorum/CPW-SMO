from __future__ import annotations

import argparse
import json
import os

from . import common


def compare_dir(method: str, out_dir: str, groups=None):
    exp = common.EXPECTED[method]
    groups = groups or list(common.GROUPS)
    summary_path = os.path.join(out_dir, "experiment_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    epe_path = os.path.join(out_dir, "epe_metrics.json")
    epe = {}
    if os.path.exists(epe_path):
        with open(epe_path) as f:
            epe = json.load(f)["groups"]
    rows = []
    for g in groups:
        if g not in exp:
            continue
        t = exp[g]
        s = summary.get(g, {})
        e = epe.get(g, {})
        meas = {
            "cpw": s.get("cpw"),
            "epe_mean_worst": e.get("EPE_mean_worst"),
            "epe_std_worst": e.get("EPE_std_worst"),
            "epe_mean_norm": e.get("EPE_mean_norm"),
            "epe_std_norm": e.get("EPE_std_norm"),
        }
        deltas = {k: (None if meas[k] is None else round(meas[k] - t[k], 3))
                  for k in t}
        ok = all(meas[k] is not None and abs(meas[k] - t[k]) <= common.TOLERANCE[k]
                 for k in t)
        rows.append((g, meas, deltas, ok, t))
    return rows


def print_rows(method: str, rows):
    print(f"== {method} ==")
    print("group     cpw  /exp  epw   /exp   esw   /exp   epn   /exp   esn   /exp  ok")
    for g, m, d, ok, t in rows:
        def fmt(v, tv):
            return f"{v:6.3f}" if isinstance(v, float) else f"{str(v):>6}"
        print(f"{g:8s} {m['cpw']:>4} /{t['cpw']:<4} "
              f"{fmt(m['epe_mean_worst'], t['epe_mean_worst'])} /{t['epe_mean_worst']:.3f} "
              f"{fmt(m['epe_std_worst'], t['epe_std_worst'])} /{t['epe_std_worst']:.3f} "
              f"{fmt(m['epe_mean_norm'], t['epe_mean_norm'])} /{t['epe_mean_norm']:.3f} "
              f"{fmt(m['epe_std_norm'], t['epe_std_norm'])} /{t['epe_std_norm']:.3f} {ok}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["neumann", "pamoo", "nsga"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--groups", default=None)
    args = ap.parse_args(argv)
    groups = None if not args.groups else [g.strip() for g in args.groups.split(",")]
    rows = compare_dir(args.method, args.out_dir, groups)
    print_rows(args.method, rows)
    print("all_pass:", all(r[3] for r in rows) if rows else False)


if __name__ == "__main__":
    main()
