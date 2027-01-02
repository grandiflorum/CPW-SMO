from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .config import GenerativeConfig
from .curve_decoder import CurveDecoder
from .curves import END, CurveSet
from .layers import masked_mean
from .polygon_encoder import PolygonEncoder
from .source_decoder import SourceDecoder, physical_spectrum_from_batch

class GenerativeCPWSMO(nn.Module):

    def __init__(self, cfg: GenerativeConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = PolygonEncoder(cfg)
        self.curve_decoder = CurveDecoder(cfg)
        self.source_decoder = SourceDecoder(cfg)
        self.dense_mask = None
        if getattr(cfg.model, "use_dense_mask_decode", False):
            from .dense_mask import DenseMaskDecoder

            self.dense_mask = DenseMaskDecoder(cfg)

    def encode(self, batch: Dict[str, Tensor], support: Tensor, N_s: int) -> Dict[str, Tensor]:
        return self.encoder(
            batch, support, N_s,
            support_per_target=batch.get("support_per_target"),
        )

    @staticmethod
    def mask_conditioning(
        enc: Dict[str, Tensor], batch: Dict[str, Tensor],
        splines: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Tensor]:

        out = {
            "contour_tokens": enc.get("contour_tokens"),
            "contour_mask": enc.get("contour_mask"),
            "target_bbox": batch.get("bbox"),
        }
        if batch.get("target_raster") is not None:
            out["target_raster"] = batch.get("target_raster")
        if batch.get("source_ctx") is not None:
            out["source_ctx"] = batch.get("source_ctx")
        if batch.get("sraf_map") is not None:
            out["sraf_map"] = batch.get("sraf_map")
        if enc.get("vertex_tokens") is not None:
            out["vertex_tokens"] = enc.get("vertex_tokens")
            out["vertex_token_mask"] = enc.get("vertex_token_mask")
        if splines is not None:
            out["spline_ctrl"] = splines.get("ctrl")
            out["spline_mask"] = splines.get("mask")
        return out

    def encode_mask_tokens(self, teacher, target_mask=None) -> Tensor:

        classes = teacher["classes"]
        ctrl = teacher["ctrl_pts"]
        n_valid = teacher["n_valid"]
        step_mask = teacher.get("mask")
        B, T = classes.shape[:2]
        K = ctrl.shape[2]
        d = self.cfg.model.d_model
        N = B * T
        flat = ctrl.reshape(N * K, -1)
        cls = classes[:, :, :K].reshape(N * K)
        nv = n_valid.reshape(N * K)
        emb = self.curve_decoder._embed_curve(flat, cls, nv).reshape(N, K, d)
        valid = cls.reshape(N, K) != END
        if step_mask is not None:
            valid = valid & step_mask[:, :, :K].reshape(N, K).to(torch.bool)
        if target_mask is not None:
            valid = valid & target_mask.reshape(N, 1).to(torch.bool)
        w = valid.unsqueeze(-1).to(emb.dtype)
        pooled = (emb * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return pooled.reshape(B, T, d)

    def mask_tokens_from_curves(self, curve_sets, cfg, device) -> Tensor:

        from .dataset import ar_target_batch

        teacher = ar_target_batch(curve_sets, cfg, device)
        return self.encode_mask_tokens(teacher)

    def spline_token(self, splines: Dict[str, Tensor]) -> Tensor:

        ctrl = splines["ctrl"]
        mask = splines["mask"]
        B, T, C = mask.shape
        n_main = self.cfg.n_ctrl_pts
        flat = ctrl.reshape(B * T * C, n_main, 2).reshape(B * T * C, 2 * n_main)
        emb = self.curve_decoder.embed_main(flat).reshape(B * T, C, self.cfg.model.d_model)
        return masked_mean(emb, mask.reshape(B * T, C)).reshape(B, T, -1)

    def dense_context(self, enc: Dict[str, Tensor], batch: Dict[str, Tensor],
                      splines: Dict[str, Tensor]):

        B, T, d = enc["embed_targets"].shape
        N = B * T
        dev = enc["embed_targets"].device
        parts = [
            enc["embed_targets"].reshape(N, 1, d),
            enc["set_token"].unsqueeze(1).expand(B, T, d).reshape(N, 1, d),
            self.spline_token(splines).reshape(N, 1, d),
        ]
        masks = [torch.ones(N, 3, dtype=torch.bool, device=dev)]
        ct = enc.get("contour_tokens")
        cm = enc.get("contour_mask")
        max_c = int(getattr(self.cfg.model, "max_ctx_contours", 0))
        if ct is not None and cm is not None and max_c > 0:
            c = min(ct.shape[2], max_c)
            parts.append(ct[:, :, :c].reshape(N, c, d))
            masks.append(cm[:, :, :c].reshape(N, c).to(torch.bool))
        spline_flat, spline_mask_flat = self.curve_decoder._spline_anchor_flat(
            splines.get("ctrl"), splines.get("mask"), B, T,
        )
        s_tok, s_mask = self.curve_decoder._spline_context_tokens(
            spline_flat, spline_mask_flat,
        )
        if s_tok is not None:
            parts.append(s_tok)
            masks.append(
                s_mask.to(torch.bool) if s_mask is not None
                else torch.ones(N, s_tok.shape[1], dtype=torch.bool, device=dev)
            )
        return torch.cat(parts, dim=1), torch.cat(masks, dim=1)

    def _dense_source_map(self, batch: Dict[str, Tensor], B: int, T: int):
        src = batch.get("source_ctx")
        if src is None:
            return None
        N = B * T
        if src.dim() == 2:
            return src.unsqueeze(0).expand(N, -1, -1)
        if src.dim() == 3:
            if src.shape[0] == B:
                return src.unsqueeze(1).expand(B, T, *src.shape[1:]).reshape(
                    N, *src.shape[1:])
            if src.shape[0] == N:
                return src
            return src.unsqueeze(0).expand(N, -1, -1)
        if src.dim() == 4:
            return src.reshape(N, *src.shape[-2:])
        return None

    def dense_mask_logits(
        self, batch: Dict[str, Tensor], splines: Dict[str, Tensor],
        target_maps: Optional[Tensor] = None, enc: Optional[Dict[str, Tensor]] = None,
        support: Optional[Tensor] = None, N_s: Optional[int] = None,
    ) -> Tensor:

        if self.dense_mask is None:
            raise RuntimeError("dense mask decoder is not enabled in this config")
        if enc is None:
            enc = self.encode(batch, support, N_s or self.cfg.N_s)
        B, T = enc["embed_targets"].shape[:2]
        ctx, ctx_mask = self.dense_context(enc, batch, splines)
        if target_maps is None:
            from .dense_mask import rasterize_target_maps_from_batch

            target_maps = rasterize_target_maps_from_batch(
                batch, self.dense_mask.R,
                ss=int(getattr(self.cfg.model, "dense_target_ss", 0))).to(ctx.device)
        source_map = self._dense_source_map(batch, B, T)
        return self.dense_mask(
            target_maps.to(ctx.device), ctx, ctx_mask, source_map=source_map,
        )

    def _generate_dense_masks(self, enc, batch, splines, max_curves):
        from .dense_mask import extract_curves_from_logits, rasterize_target_maps_from_batch

        target_maps = batch.get("dense_target_map")
        if target_maps is None or target_maps.shape[-1] != self.dense_mask.R:
            target_maps = rasterize_target_maps_from_batch(
                batch, self.dense_mask.R,
                ss=int(getattr(self.cfg.model, "dense_target_ss", 0)))
        logits = self.dense_mask_logits(
            batch, splines, target_maps=target_maps, enc=enc,
        )
        bbox = batch["bbox"].reshape(-1, 4)
        curves = extract_curves_from_logits(
            logits, bbox, self.cfg, max_curves=max_curves,
            target_map=target_maps,
        )
        B, T = enc["embed_targets"].shape[:2]
        return [curves[b * T:(b + 1) * T] for b in range(B)]

    def generate_masks(
        self,
        batch: Dict[str, Tensor],
        support: Tensor,
        splines: Dict[str, Tensor],
        N_s: int,
        max_curves: Optional[int] = None,
    ) -> List[List[CurveSet]]:

        enc = self.encode(batch, support, N_s)
        if self.dense_mask is not None:
            with torch.no_grad():
                return self._generate_dense_masks(enc, batch, splines, max_curves)
        tok = self.spline_token(splines)
        use_map = (
            getattr(self.cfg.model, "use_sraf_map_decode", False)
            and getattr(self.cfg.model, "sraf_map_head", True)
            and batch.get("target_raster") is not None
        )
        use_set = getattr(self.cfg.model, "use_set_sraf_decode", False)
        if use_set:
            with torch.no_grad():
                if getattr(self.cfg.model, "set_target_mains", False):
                    from .curves import CurveSet as _CS, MAIN as _MAIN
                    ctrl = splines["ctrl"].reshape(-1, splines["ctrl"].shape[-3], splines["ctrl"].shape[-2], 2)
                    sm = splines["mask"].reshape(-1, splines["mask"].shape[-1])
                    mains_flat = []
                    for i in range(ctrl.shape[0]):
                        C = int(sm[i].sum())
                        mains_flat.append(_CS([ctrl[i, k].detach().cpu() for k in range(C)], [_MAIN] * C))
                else:
                    mains_flat = self.curve_decoder.generate_mains(
                        enc["embed_targets"], enc["set_token"], tok,
                        max_curves=max_curves,
                        target_mask=batch.get("target_mask"),
                        **self.mask_conditioning(enc, batch, splines),
                    )
                set_out = self.curve_decoder.decode_set_sraf(
                    enc["embed_targets"], enc["set_token"], tok,
                    target_mask=batch.get("target_mask"),
                    **self.mask_conditioning(enc, batch, splines),
                )
            from .curves import CurveSet, SRAF
            pts = set_out["ctrl_pts"].detach().cpu()
            logits = set_out["exist_logits"].detach().cpu()
            flat = []
            for i, mains in enumerate(mains_flat):
                sel = torch.nonzero(logits[i] > float(self.cfg.model.set_sraf_threshold)).flatten().tolist()
                if not sel:
                    sel = [int(torch.argmax(logits[i]))]
                cap = max(0, int(max_curves or self.cfg.max_curves) - mains.n_curves)
                sel = sel[:cap]
                curves = [p.detach().cpu() for p in mains.ctrl_pts]
                classes = list(mains.classes)
                for q in sel:
                    curves.append(pts[i, q])
                    classes.append(SRAF)
                flat.append(CurveSet(curves, classes))
            T = enc["embed_targets"].shape[1]
            return [flat[b * T:(b + 1) * T] for b in range(enc["embed_targets"].shape[0])]
        if use_map:
            flat = self.curve_decoder.generate_mains(
                enc["embed_targets"], enc["set_token"], tok,
                max_curves=max_curves,
                target_mask=batch.get("target_mask"),
                **self.mask_conditioning(enc, batch, splines),
            )
        elif getattr(self.cfg.model, "use_forced_decode", False):
            main_counts = splines["mask"].reshape(
                -1, splines["mask"].shape[-1]
            ).sum(dim=-1).long()
            with torch.no_grad():
                curve_lists = self.curve_decoder.decode_forced(
                    enc["embed_targets"], enc["set_token"], tok,
                    main_counts, sraf_extra=int(self.cfg.model.sraf_extra),
                    grad_window=0,
                    target_mask=batch.get("target_mask"),
                    **self.mask_conditioning(enc, batch, splines),
                )
            from .curves import MAIN, SRAF, CurveSet

            flat = []
            for i, cs_list in enumerate(curve_lists):
                classes = [
                    MAIN if int(p.shape[0]) == self.cfg.n_ctrl_pts else SRAF
                    for p in cs_list
                ]
                flat.append(CurveSet([p.detach() for p in cs_list], classes))
        else:
            flat = self.curve_decoder.generate(
                enc["embed_targets"], enc["set_token"], tok,
                max_curves=max_curves,
                target_mask=batch.get("target_mask"),
                **self.mask_conditioning(enc, batch, splines),
            )
        T = enc["embed_targets"].shape[1]
        if use_map:
            flat = self._replace_srafs_from_map(flat, batch, enc, splines, N_s)
        return [flat[b * T:(b + 1) * T] for b in range(enc["embed_targets"].shape[0])]

    @torch.no_grad()
    def _replace_srafs_from_map(self, flat, batch, enc, splines, N_s):

        import cv2
        import numpy as np
        from mo.B_spline_mo.initialization import fit_closed_bspline

        from .curves import MAIN, SRAF, CurveSet

        ctrl = self.curve_decoder
        T = enc["embed_targets"].shape[1]
        B = enc["embed_targets"].shape[0]
        N = B * T
        bbox = batch.get("bbox")
        if bbox is None:
            return flat
        bbox_flat = bbox.reshape(N, 4)
        _, _, _, map_logits = ctrl._raster_tokens(
            batch["target_raster"], bbox_flat, batch.get("target_mask"),
            N, source_ctx=batch.get("source_ctx"),
        )
        if map_logits is None:
            return flat
        probs = torch.sigmoid(map_logits).detach().cpu().numpy()
        R = probs.shape[-1]
        out = []
        for i, cs in enumerate(flat):
            mains = [
                (p, c) for p, c in zip(cs.ctrl_pts, cs.classes) if c == MAIN
            ]
            mask = (probs[i] > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cx, cy, sx, sy = [float(v) for v in bbox_flat[i].detach().cpu()]
            extent = 1.5 * max(sx, sy, 1e-1)
            srafs = []
            for cnt in contours:
                if len(cnt) < 3 or cv2.contourArea(cnt) < 1.0:
                    continue
                xy = cnt[:, 0, :].astype(np.float64)
                x = cx + ((xy[:, 0] + 0.5) / R - 0.5) * extent
                y = cy + ((xy[:, 1] + 0.5) / R - 0.5) * extent
                verts = torch.tensor(np.stack([x, y], axis=1), dtype=torch.float32)
                pts = fit_closed_bspline(verts, self.cfg.n_sraf_ctrl_pts)
                srafs.append((pts, SRAF))
            all_curves = mains + srafs
            out.append(
                CurveSet(
                    [p for p, _ in all_curves],
                    [c for _, c in all_curves],
                    cs.samples_per_segment,
                )
            )
        return out

    def generate_source(
        self,
        batch: Dict[str, Tensor],
        support: Tensor,
        init_source: Tensor,
        N_s: int,
        enc: Optional[Dict[str, Tensor]] = None,
        mask_token: Optional[Tensor] = None,
        epe_feat: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:

        if enc is None:
            enc = self.encode(batch, support, N_s)
        geometry = None
        tr = batch.get("target_raster")
        if tr is not None:
            tm = batch.get("target_mask")
            if tm is not None:
                tr = tr * tm.reshape(tr.shape[0], tr.shape[1], 1, 1).to(tr.dtype)
            geometry = tr.sum(dim=1)
        phys_spec = batch.get("phys_spec")
        if phys_spec is None and getattr(self.cfg.model, "use_phys_source_features", True):
            if "verts" in batch and "bbox" in batch:
                phys_spec = physical_spectrum_from_batch(batch, device=init_source.device)
        return self.source_decoder(
            init_source,
            enc["embed_targets"],
            enc["spectral"],
            set_token=enc["set_token"],
            target_mask=batch.get("target_mask"),
            mask_token=mask_token,
            support=support,
            geometry=geometry,
            phys_spec=phys_spec,
            epe_feat=epe_feat,
        )
