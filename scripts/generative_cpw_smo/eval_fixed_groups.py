import argparse, glob, json, os, sys
import numpy as np
import torch

_proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hop = os.path.join(_proj, "lithosim", "gen_hopkins")
for _p in [_proj, _hop]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cpw_smo.generative_cpw_smo.dataset import (
    load_source_png, prepare_init_source,
)
from cpw_smo.generative_cpw_smo.evaluate import _socs_fast, _translate_curves
from cpw_smo.generative_cpw_smo.infer import load_model, warm_start_jobs
from cpw_smo.generative_cpw_smo.pixel_source import map_source_to_hopkins
from cpw_smo.generative_cpw_smo.real_eval import (
    GROUP_THRESHOLDS as TH, generate_group,
)
from metrics.cpw import per_condition_table
from optics.source import build_hopkins_grids
from so.doe_so.symmetry import symmetrize_source


def _load_init_source(path: str, N_s: int, device):
    if path.endswith(".npy"):
        source = torch.from_numpy(np.load(path)).float()
    else:
        source = load_source_png(path)
    return prepare_init_source(source, N_s).to(device)


def _gen_litho_socs_provider(cfg, device, ckpt_path: str):
    from lithosim.gen_litho.infer import load_model as load_gen_litho, predict_socks

    gl_model = load_gen_litho(ckpt_path, device)
    gl_cfg = gl_model.config
    so = cfg.cpw.so
    mismatch = []
    for gl_name, so_name in (
        ("wavelength_nm", "wavelength_nm"), ("na", "na"),
        ("n_medium", "n_medium"), ("sigma_max", "sigma_max"), ("N_s", "N_s"),
        ("n_kernels_tcc0", "n_kernels_socs0"),
        ("n_kernels_tcc2", "n_kernels_socs2"),
    ):
        a, b = getattr(gl_cfg, gl_name), getattr(so, so_name)
        if abs(float(a) - float(b)) > 1e-9:
            mismatch.append((gl_name, a, b))
    if mismatch:
        raise SystemExit(
            f"GenLitho checkpoint optics do not match the CPW-SMO config: {mismatch}"
        )
    _, _, fx_hop, fy_hop, _, _, ds = build_hopkins_grids(
        so.N_s, so.sigma_max, device,
    )

    def socks_fn(source: torch.Tensor):
        with torch.no_grad():
            sym = symmetrize_source(map_source_to_hopkins(
                source.detach(), fx_hop, fy_hop, so.sigma_max, ds,
            ))
            return predict_socks(
                sym, gl_model, gl_cfg, tcc_type="both", device=device,
            )

    return socks_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--groups", default="CHIP-1,CHIP-2,CHIP-3,CHIP-4,ICCAD-L,ICCAD-M")
    ap.add_argument("--target_root", default="testdata")
    ap.add_argument("--init_source", default="init_source.npy")
    ap.add_argument("--refiner_ckpt", default=None)
    ap.add_argument("--dense_map_size", type=int, default=None)
    ap.add_argument(
        "--socs_backend", choices=("full", "gen_litho"), default="full",
        help="SOCS provider: 'full' = physical simulator (default); "
             "'gen_litho' = transformer surrogate in lithosim/gen_litho",
    )
    ap.add_argument(
        "--gen_litho_ckpt", default=None,
        help="GenLitho checkpoint (default: lithosim/gen_litho/genlitho_final.pt)",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, dev)
    if args.dense_map_size:
        cfg.model.dense_map_size = int(args.dense_map_size)
        model.cfg.model.dense_map_size = int(args.dense_map_size)
        model.dense_mask.R = int(args.dense_map_size)
    model.eval()
    if args.socs_backend == "gen_litho":
        gen_litho_ckpt = args.gen_litho_ckpt or os.path.join(
            _proj, "lithosim", "gen_litho", "genlitho_final.pt",
        )
        socks_fn = _gen_litho_socs_provider(cfg, dev, gen_litho_ckpt)
    else:
        socks_fn = lambda src: _socs_fast(src, cfg, dev)
    init = _load_init_source(args.init_source, cfg.N_s, dev)
    refiner_v2 = None
    _refiner_payload = None
    if args.refiner_ckpt:
        _refiner_payload = torch.load(
            args.refiner_ckpt, map_location="cpu", weights_only=False)
    elif getattr(model, "_bundle_postprocessor", None) is not None:
        _refiner_payload = model._bundle_postprocessor
    if _refiner_payload is not None and _refiner_payload.get("arch") == "point2":
        from cpw_smo.generative_cpw_smo.point_refiner_v2 import load_refiner_v2
        refiner_v2 = load_refiner_v2(_refiner_payload, dev)
    _feature_socs_cache = []

    def feature_socs(src):
        for k, v in _feature_socs_cache:
            if float((k - src).abs().max()) < 1e-6:
                return v
        v = socks_fn(src)
        _feature_socs_cache.append((src.detach().clone(), v))
        return v

    res = {}
    for g in args.groups.split(","):
        mt, st = TH[g]
        paths = sorted(glob.glob(os.path.join(args.target_root, g, "*.png")))
        if not paths:
            raise SystemExit(f"no PNGs under {os.path.join(args.target_root, g)}")
        gres = generate_group(
            model, cfg, dev, paths, init,
            main_threshold=mt, sraf_threshold=st, source="model",
            refiner_v2=refiner_v2, feature_socs=feature_socs,
        )
        fulls, names, cs, src = (
            gres["fulls"], gres["names"], gres["cs"], gres["src"],
        )
        s0, s2 = feature_socs(src) if refiner_v2 is not None else socks_fn(src)
        shifted = [_translate_curves(c, float(cr.x0), float(cr.y0))
                   for c, cr in zip(cs, gres["crops"])]
        jobs = warm_start_jobs(fulls, names, shifted, cfg, dev,
                               edges=gres["edge_list"])
        m = per_condition_table(jobs, cfg.cpw, s0, s2)
        w = m["common_window_mean"]
        res[g] = {"n_pass": int(w["n_pass"]), "n_conditions": int(w["n_conditions"]),
                  "thresholds": [mt, st],
                  "mean_worst": float(np.mean(list(m["per_target_worst_mean_abs_epe_nm"].values()))),
                  "n_curves": [c.n_curves for c in cs]}
        cond_worst = {}
        for tname, rows in m["targets"].items():
            for r in rows:
                key = (float(r["dose"]), float(r["defocus_nm"]))
                val = float(r["mean_abs_epe_nm"])
                cond_worst[key] = max(cond_worst.get(key, 0.0), val)
        res[g]["condition_worst_mean_abs_epe_nm"] = [
            {"dose": k[0], "defocus_nm": k[1], "worst_mean_abs_epe_nm": round(v, 3)}
            for k, v in sorted(cond_worst.items())
        ]
        print(g, res[g]["n_pass"], "/", res[g]["n_conditions"], flush=True)
    vals = [v["n_pass"] for v in res.values()]
    print("MEAN", sum(vals) / len(vals), vals, flush=True)
    if args.out:
        json.dump({"checkpoint": os.path.abspath(args.checkpoint),
                   "socs_backend": args.socs_backend,
                   "groups": res,
                   "mean": sum(vals) / len(vals)}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
