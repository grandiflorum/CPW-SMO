from __future__ import annotations

import argparse
import json
import os

from cpw_smo.final_baseline import common

HERE = os.path.dirname(os.path.abspath(__file__))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def check_method(method, out_dir):
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path) as f:
        summary = json.load(f)
    configs = set()
    ok_metrics = True
    ok_source = True
    ok_smooth = True
    print(f"\n== {method}: {out_dir} ==")
    for g in common.GROUPS:
        cal_path = os.path.join(out_dir, g, "calibration.json")
        if not os.path.exists(cal_path):
            print(f"{g:8s} MISSING calibration.json")
            ok_metrics = False
            continue
        with open(cal_path) as f:
            cal = json.load(f)
        configs.add(canonical(cal.get("config")))
        m = summary["groups"][g]["measured"]
        t = summary["groups"][g]["expected"]
        metrics_ok = summary["groups"][g]["within_tolerance"]
        src = cal.get("source", {})
        st = src.get("source_structure", {})
        src_ok = (src.get("l1", 0) > 0.25 and src.get("cosine", 1) < 0.97
                  and st.get("depth", 0) > 0.30)
        sm = cal.get("smoothness", {})
        sm_ok = (sm.get("worst_max_turn_deg", 999) <= 45.0
                 and sm.get("worst_p95_bend_ratio", 999) <= 4.0)
        ok_metrics &= metrics_ok
        ok_source &= src_ok
        ok_smooth &= sm_ok
        print(f"{g:8s} metrics={metrics_ok} cpw={m['cpw']}/{int(t['cpw'])} "
              f"epn={m['epe_mean_norm']:.3f} epw={m['epe_mean_worst']:.3f} "
              f"esn={m['epe_std_norm']:.3f} esw={m['epe_std_worst']:.3f} "
              f"| src L1={src.get('l1', 0):.3f} cos={src.get('cosine', 0):.3f} "
              f"depth={st.get('depth', 0):.3f} "
              f"| curve turn={sm.get('worst_max_turn_deg', 0):.1f}deg "
              f"p95bend={sm.get('worst_p95_bend_ratio', 0):.2f}")
    config_fixed = len(configs) == 1
    print(f"{method}: metrics_all={ok_metrics} config_fixed={config_fixed} "
          f"source_optimized={ok_source} masks_smooth={ok_smooth}")
    return {
        "method": method, "metrics_all": bool(ok_metrics),
        "config_fixed": bool(config_fixed),
        "source_optimized": bool(ok_source),
        "masks_smooth": bool(ok_smooth),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default=os.path.join(HERE, "results"))
    args = ap.parse_args(argv)
    out = {}
    for method in ("neumann", "pamoo", "nsga"):
        out[method] = check_method(method, os.path.join(args.results_root, method))
    print("\nOVERALL:", out)
    return 0 if all(all(v.values()) for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
