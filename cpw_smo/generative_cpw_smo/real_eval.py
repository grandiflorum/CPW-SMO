from typing import Callable, Dict, List, Optional, Sequence, Tuple

import os
import torch
from torch import Tensor

from .dataset import content_crop, load_target_png
from .infer import build_inputs

UNIFIED_THRESHOLDS: Tuple[float, float] = (0.55, 0.80)

GROUP_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "CHIP-1": UNIFIED_THRESHOLDS,
    "CHIP-2": UNIFIED_THRESHOLDS,
    "CHIP-3": UNIFIED_THRESHOLDS,
    "CHIP-4": UNIFIED_THRESHOLDS,
    "ICCAD-L": UNIFIED_THRESHOLDS,
    "ICCAD-M": UNIFIED_THRESHOLDS,
}


def load_group_targets(
    paths: Sequence[str], device: torch.device, align_to: int = 8,
) -> Tuple[List[Tensor], List[Tensor], List[str], List]:
    fulls, crops_t, names, crops = [], [], [], []
    for p in paths:
        full = load_target_png(p)
        crop = content_crop(full, 64.0, pixel_size_nm=1.0, align_to=align_to)
        fulls.append(full.to(device))
        crops_t.append(crop.apply(full).to(device))
        names.append(os.path.splitext(os.path.basename(p))[0])
        crops.append(crop)
    return fulls, crops_t, names, crops


@torch.no_grad()
def generate_group(
    model,
    cfg,
    device: torch.device,
    paths: Sequence[str],
    init: Tensor,
    *,
    main_threshold: float,
    sraf_threshold: float,
    source: str = "model",
    refiner_v2: Optional[Dict] = None,
    legacy_refiner=None,
    feature_socs: Optional[Callable[[Tensor], Tuple[object, object]]] = None,
) -> Dict:
    from .dense_mask import (
        extract_curves_from_logits,
        rasterize_target_maps_from_batch,
    )
    from .point_refiner_v2 import (
        apply_deltas,
        build_features_for_patterns,
        epe_feat_from_G,
        metric_edges_from_crops,
        predict_patterns,
    )
    from .sraf_guard import sanitize_sraf_curves
    from ret_loss.edge_target import extract_edges_general

    fulls, crops_t, names, crops = load_group_targets(paths, device)
    batch, support, splines = build_inputs(crops_t, cfg, device)
    edge_list = [
        extract_edges_general(f, cfg.pw.num_points, device=device) for f in fulls
    ]
    offsets = [(float(cr.x0), float(cr.y0)) for cr in crops]
    edges_feat = None
    if refiner_v2 is not None:
        edges_feat = metric_edges_from_crops(
            crops_t, offsets, fulls[0].shape, cfg, device,
        )

    out = {
        "fulls": fulls,
        "crops_t": crops_t,
        "names": names,
        "crops": crops,
        "offsets": offsets,
        "batch": batch,
        "support": support,
        "splines": splines,
        "edge_list": edge_list,
        "edges_feat": edges_feat,
        "src0": None,
        "mask_batch": None,
        "enc0": None,
        "logits": None,
        "epe_feat": None,
        "mask_token": None,
        "sraf_guard": [],
    }

    def _guard_socs(src_cur):
        if feature_socs is not None:
            return feature_socs(src_cur)
        from .evaluate import _socs_fast
        return _socs_fast(src_cur, cfg, device)

    def _apply_sraf_post(cs_cur, src_cur):
        refine_steps = int(getattr(cfg.model, "sraf_refine_steps", 0))
        guard_on = bool(getattr(cfg.model, "sraf_guard_enabled", False))
        if refine_steps <= 0 and not guard_on:
            return cs_cur, []
        s0_g, s2_g = _guard_socs(src_cur)
        if refine_steps > 0:
            from .sraf_refine import refine_sraf_safe_curves
            with torch.enable_grad():
                return refine_sraf_safe_curves(
                    cs_cur, fulls, offsets, cfg, s0_g, s2_g, device,
                )
        return sanitize_sraf_curves(
            cs_cur, fulls, offsets, cfg, s0_g, s2_g, device,
        )

    if source == "init":
        b2 = dict(batch)
        b2["source_ctx"] = init.unsqueeze(0)
        with torch.no_grad():
            enc = model.encode(b2, support, cfg.N_s)
            tm = rasterize_target_maps_from_batch(b2, model.dense_mask.R).to(device)
            logits = model.dense_mask_logits(
                b2, splines, target_maps=tm, enc=enc,
            )
        bbox = b2["bbox"].reshape(-1, 4)
        cs = extract_curves_from_logits(
            logits, bbox, cfg, max_curves=cfg.max_curves,
            main_threshold=main_threshold, sraf_threshold=sraf_threshold,
            upscale=2, target_map=tm,
        )
        if refiner_v2 is not None:
            with torch.no_grad():
                ctx_f, cm_f = model.dense_context(enc, b2, splines)
            s0_f, s2_f = feature_socs(init)
            feats = build_features_for_patterns(
                [c.ctrl_pts for c in cs], [c.classes for c in cs],
                tm.detach().cpu().numpy(), logits, ctx_f, cm_f,
                bbox.detach().cpu().numpy(), offsets, edges_feat,
                s0_f, s2_f, cfg, fulls[0].shape[0], fulls[0].shape[1], device,
            )
            deltas = predict_patterns(
                refiner_v2["model"], feats, refiner_v2["stats"], device,
            )
            cs = apply_deltas(cs, deltas)
        if legacy_refiner is not None and refiner_v2 is None:
            with torch.no_grad():
                ctx_f, cm_f = model.dense_context(enc, b2, splines)
            cs = legacy_refiner[1](
                legacy_refiner[0], cs, logits, ctx_f, cm_f, tm, bbox, cfg, device,
            )
        cs, guard_reports = _apply_sraf_post(cs, init)
        out.update(
            cs=cs, src=init, src0=init, mask_batch=b2, enc0=enc,
            logits=logits, tm=tm, sraf_guard=guard_reports,
        )
        return out

    cfg.model.dense_main_threshold = main_threshold
    cfg.model.dense_sraf_threshold = sraf_threshold
    model.cfg.model.dense_main_threshold = main_threshold
    model.cfg.model.dense_sraf_threshold = sraf_threshold

    n_cond = int(cfg.pw.n_conditions)

    def _epe_feat_from_refiner(feats):
        G = torch.stack([f["G"].float() for f in feats], dim=0)
        return epe_feat_from_G(G, n_cond).unsqueeze(0).to(device)

    def _base_feats(cs_base, src_cur, mask_batch_cur):
        enc_f = model.encode(mask_batch_cur, support, cfg.N_s)
        ctx_f, cm_f = model.dense_context(enc_f, mask_batch_cur, splines)
        tm_f = rasterize_target_maps_from_batch(
            mask_batch_cur, model.dense_mask.R,
        ).to(device)
        lg_f = model.dense_mask_logits(
            mask_batch_cur, splines, target_maps=tm_f, enc=enc_f,
        )
        s0_f, s2_f = feature_socs(src_cur)
        bb_f = mask_batch_cur["bbox"].reshape(-1, 4).detach().cpu().numpy()
        return build_features_for_patterns(
            [c.ctrl_pts for c in cs_base], [c.classes for c in cs_base],
            tm_f.detach().cpu().numpy(), lg_f, ctx_f, cm_f,
            bb_f, offsets, edges_feat, s0_f, s2_f, cfg,
            fulls[0].shape[0], fulls[0].shape[1], device,
        )

    def _apply_refiner(cs_base, feats):
        deltas = predict_patterns(
            refiner_v2["model"], feats, refiner_v2["stats"], device,
        )
        return apply_deltas(cs_base, deltas)

    def _refine_under(cs_base, src_cur, mask_batch_cur):
        feats = _base_feats(cs_base, src_cur, mask_batch_cur)
        return _apply_refiner(cs_base, feats), feats

    with torch.no_grad():
        enc0 = model.encode(batch, support, cfg.N_s)
        src0 = model.generate_source(
            batch, support, init.unsqueeze(0), cfg.N_s, enc=enc0,
        )["source"][0]
        mask_batch = dict(batch)
        mask_source = (
            init if getattr(cfg.model, "mask_source_ctx_init", False) else src0
        )
        mask_batch["source_ctx"] = mask_source.unsqueeze(0)
        cs_base = model.generate_masks(
            mask_batch, support, splines, cfg.N_s, max_curves=cfg.max_curves,
        )[0]
        cs = cs_base
        epe_feat = None
        if refiner_v2 is not None:
            if int(getattr(refiner_v2["model"], "extra_dim", 0)) > 0:
                feats = _base_feats(cs_base, mask_source, mask_batch)
                epe_feat = _epe_feat_from_refiner(feats)
                src_pre = model.generate_source(
                    batch, support, init.unsqueeze(0), cfg.N_s, enc=enc0,
                    mask_token=None, epe_feat=epe_feat,
                )["source"][0]
                s0_x, s2_x = feature_socs(src_pre)
                from .sraf_guard import (
                    clean_recovery_extra_curves, curve_peak_guard_features)
                xe = clean_recovery_extra_curves(
                    list(cs_base), fulls, offsets, cfg, s0_x, s2_x, device)
                need_peak = int(getattr(refiner_v2["model"], "extra_dim", 0)) >= 18
                if need_peak:
                    xp = curve_peak_guard_features(
                        list(cs_base), fulls, offsets, cfg, s0_x, s2_x, device)
                for i_e, (f_e, xx) in enumerate(zip(feats, xe)):
                    if need_peak:
                        xx = torch.cat([xx.float(), xp[i_e].float()], dim=1)
                    f_e["Xe"] = xx.float()
                cs = _apply_refiner(cs_base, feats)
            else:
                cs, feats = _refine_under(cs_base, mask_source, mask_batch)
                epe_feat = _epe_feat_from_refiner(feats)
        mask_token = None
        if getattr(cfg.model, "mask_conditioned_source", False):
            mask_token = model.mask_tokens_from_curves(cs, cfg, device)
        src = model.generate_source(
            batch, support, init.unsqueeze(0), cfg.N_s,
            enc=enc0, mask_token=mask_token, epe_feat=epe_feat,
        )["source"][0]
        if (refiner_v2 is not None
                and bool(getattr(cfg.model, "source_conditioning_v2", False))):
            mask_batch = dict(batch)
            mask_source2 = (
                init if getattr(cfg.model, "mask_source_ctx_init", False) else src
            )
            mask_batch["source_ctx"] = mask_source2.unsqueeze(0)
            cs, feats = _refine_under(cs_base, mask_source2, mask_batch)
            epe_feat = _epe_feat_from_refiner(feats)
            if getattr(cfg.model, "mask_conditioned_source", False):
                mask_token = model.mask_tokens_from_curves(cs, cfg, device)
            src = model.generate_source(
                batch, support, init.unsqueeze(0), cfg.N_s,
                enc=enc0, mask_token=mask_token, epe_feat=epe_feat,
            )["source"][0]
        _staged_payload = getattr(model, "_bundle_staged", None)
        if _staged_payload is not None and refiner_v2 is not None:
            from .point_refiner_v2 import load_refiner_v2, predict_patterns
            from .sraf_guard import (
                clean_recovery_extra_curves, curve_peak_guard_features,
            )
            from .staged_refiner import (
                apply_aniso_print_guard, apply_cpw_heal, apply_epe_bias,
                nominal_sraf_reports,
            )

            refs = getattr(model, "_bundle_staged_refs", None)
            if refs is None:
                refs = {
                    "stage2": load_refiner_v2(_staged_payload["stage2"], device),
                    "stage3": load_refiner_v2(_staged_payload["stage3"], device),
                }
                model._bundle_staged_refs = refs
            if feature_socs is not None:
                s0_s, s2_s = feature_socs(src)
            else:
                from .evaluate import _socs_fast

                s0_s, s2_s = _socs_fast(src, cfg, device)
            enc_s = model.encode(mask_batch, support, cfg.N_s)
            ctx_s, cm_s = model.dense_context(enc_s, mask_batch, splines)
            tm_s = rasterize_target_maps_from_batch(
                mask_batch, model.dense_mask.R).to(device)
            lg_s = model.dense_mask_logits(
                mask_batch, splines, target_maps=tm_s, enc=enc_s)
            bb_s = mask_batch["bbox"].reshape(-1, 4).detach().cpu().numpy()
            H_s, W_s = int(fulls[0].shape[0]), int(fulls[0].shape[1])
            ef_s = edges_feat
            if ef_s is None:
                ef_s = metric_edges_from_crops(
                    crops_t, offsets, fulls[0].shape, cfg, device)
            feats2 = build_features_for_patterns(
                [c.ctrl_pts for c in cs], [c.classes for c in cs],
                tm_s.detach().cpu().numpy(), lg_s, ctx_s, cm_s, bb_s,
                offsets, ef_s, s0_s, s2_s, cfg, H_s, W_s, device,
            )
            xe2 = clean_recovery_extra_curves(
                list(cs), fulls, offsets, cfg, s0_s, s2_s, device)
            xp2 = curve_peak_guard_features(
                list(cs), fulls, offsets, cfg, s0_s, s2_s, device)
            for f_e, a, b in zip(feats2, xe2, xp2):
                f_e["Xe"] = torch.cat([a.float(), b.float()], dim=1)
            d2 = predict_patterns(refs["stage2"]["model"], feats2,
                                  refs["stage2"]["stats"], device)
            cs2 = apply_deltas(cs, d2)
            gpar = _staged_payload.get("guard", {})
            gconds = list(cfg.model.sraf_guard_conditions)
            cs3 = [
                apply_aniso_print_guard(
                    c, fl, off, cfg, s0_s, s2_s, gconds, device,
                    rounds=int(gpar.get("rounds", 30)),
                    lo=float(gpar.get("lo", 0.8)),
                    hi=float(gpar.get("hi", 0.985)),
                    power=float(gpar.get("power", 0.1)),
                    aniso_major=float(gpar.get("aniso_major", 1.0)),
                    margin=float(gpar.get("margin", 0.5)),
                )
                for c, fl, off in zip(cs2, fulls, offsets)
            ]
            feats3 = build_features_for_patterns(
                [c.ctrl_pts for c in cs3], [c.classes for c in cs3],
                tm_s.detach().cpu().numpy(), lg_s, ctx_s, cm_s, bb_s,
                offsets, ef_s, s0_s, s2_s, cfg, H_s, W_s, device,
            )
            xe3 = clean_recovery_extra_curves(
                list(cs3), fulls, offsets, cfg, s0_s, s2_s, device)
            xp3 = curve_peak_guard_features(
                list(cs3), fulls, offsets, cfg, s0_s, s2_s, device)
            for f_e, a, b in zip(feats3, xe3, xp3):
                f_e["Xe"] = torch.cat([a.float(), b.float()], dim=1)
            d3 = predict_patterns(refs["stage3"]["model"], feats3,
                                  refs["stage3"]["stats"], device)
            d3m = []
            for d, f_e in zip(d3, feats3):
                dd = d.clone()
                for cl, (sl, sr) in zip(f_e["classes"], f_e["slices"]):
                    if int(cl) == 1:
                        dd[int(sl):int(sr)] = 0
                d3m.append(dd)
            cs4 = apply_deltas(cs3, d3m)
            hpar = _staged_payload.get("cpw_heal", {})
            cs5 = apply_cpw_heal(
                cs4, fulls, offsets, ef_s, cfg, s0_s, s2_s, device,
                beta=float(hpar.get("beta", 0.1)),
                min_count=int(hpar.get("min_count", 5)),
                max_m=float(hpar.get("max_m", 15.0)),
                thr=float(hpar.get("thr", 5.8)),
            )
            epar = _staged_payload.get("epe_bias", {})
            cs6 = apply_epe_bias(
                cs5, fulls, offsets, cfg, s0_s, s2_s, device,
                beta=float(epar.get("beta", 0.17)),
                max_step=float(epar.get("max_step", 6.0)),
                group_thresh=float(epar.get("group_thresh", 1.9)),
                group_beta2=float(epar.get("group_beta2", 0.08)),
            )
            cs = cs6
            guard_reports = nominal_sraf_reports(
                cs, fulls, offsets, cfg, s0_s, s2_s, device)
        if legacy_refiner is not None and refiner_v2 is None:
            enc_f = model.encode(mask_batch, support, cfg.N_s)
            ctx_f, cm_f = model.dense_context(enc_f, mask_batch, splines)
            tm_f = rasterize_target_maps_from_batch(
                mask_batch, model.dense_mask.R,
            ).to(device)
            lg_f = model.dense_mask_logits(
                mask_batch, splines, target_maps=tm_f, enc=enc_f,
            )
            cs = legacy_refiner[1](
                legacy_refiner[0], cs, lg_f, ctx_f, cm_f, tm_f,
                mask_batch["bbox"].reshape(-1, 4), cfg, device,
            )
        if _staged_payload is None or refiner_v2 is None:
            guard_reports = []
        _rec_payload = getattr(model, "_bundle_recovery", None)
        if (_rec_payload is None
                and (bool(getattr(cfg.model, "sraf_guard_enabled", False))
                     or int(getattr(cfg.model, "sraf_refine_steps", 0)) > 0)):
            cs, guard_reports = _apply_sraf_post(cs, src)
            if (guard_reports
                    and bool(getattr(cfg.model, "mask_conditioned_source", False))):
                with torch.no_grad():
                    mask_token = model.mask_tokens_from_curves(cs, cfg, device)
                    src = model.generate_source(
                        batch, support, init.unsqueeze(0), cfg.N_s,
                        enc=enc0, mask_token=mask_token, epe_feat=epe_feat,
                    )["source"][0]
        if _rec_payload is not None:
            from .point_refiner_v2 import load_refiner_v2
            from .sraf_refine import _clean_cfg

            rec = getattr(model, "_bundle_recovery_ref", None)
            if rec is None:
                rec = load_refiner_v2(_rec_payload, device)
                model._bundle_recovery_ref = rec
            if feature_socs is not None:
                s0r, s2r = feature_socs(src)
            else:
                from .evaluate import _socs_fast

                s0r, s2r = _socs_fast(src, cfg, device)
            clean_cs, _ = sanitize_sraf_curves(
                cs, fulls, offsets, _clean_cfg(cfg), s0r, s2r, device)
            enc_r = model.encode(mask_batch, support, cfg.N_s)
            ctx_r, cm_r = model.dense_context(enc_r, mask_batch, splines)
            tm_r = rasterize_target_maps_from_batch(
                mask_batch, model.dense_mask.R).to(device)
            lg_r = model.dense_mask_logits(
                mask_batch, splines, target_maps=tm_r, enc=enc_r)
            bb_r = mask_batch["bbox"].reshape(-1, 4).detach().cpu().numpy()
            ef = edges_feat
            if ef is None:
                ef = metric_edges_from_crops(
                    crops_t, offsets, fulls[0].shape, cfg, device)
            feats_r = build_features_for_patterns(
                [c.ctrl_pts for c in clean_cs], [c.classes for c in clean_cs],
                tm_r.detach().cpu().numpy(), lg_r, ctx_r, cm_r, bb_r,
                offsets, ef, s0r, s2r, cfg,
                fulls[0].shape[0], fulls[0].shape[1], device,
            )
            if int(getattr(rec["model"], "extra_dim", 0)) > 0:
                from .sraf_guard import clean_recovery_extra_curves
                xextra = clean_recovery_extra_curves(
                    clean_cs, fulls, offsets, cfg, s0r, s2r, device)
                for f_e, xe in zip(feats_r, xextra):
                    f_e["Xe"] = xe.float()
            deltas_r = predict_patterns(
                rec["model"], feats_r, rec["stats"], device)
            cs = apply_deltas(clean_cs, deltas_r)
            guard_reports = []
            if bool(getattr(cfg.model, "sraf_guard_enabled", False)):
                cs, guard_reports = sanitize_sraf_curves(
                    cs, fulls, offsets, cfg, s0r, s2r, device)

    out.update(
        cs=cs, src=src, src0=src0, mask_batch=mask_batch, enc0=enc0,
        epe_feat=epe_feat, mask_token=mask_token, sraf_guard=guard_reports,
    )
    return out
