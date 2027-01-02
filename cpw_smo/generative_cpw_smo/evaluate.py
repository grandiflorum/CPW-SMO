import torch

from .config import GenerativeConfig
from .curves import CurveSet


def _translate_curves(cs: CurveSet, dx: float, dy: float) -> CurveSet:
    pts = []
    for p in cs.ctrl_pts:
        q = p.clone()
        q[:, 0] += dx
        q[:, 1] += dy
        pts.append(q)
    return CurveSet(pts, list(cs.classes), cs.samples_per_segment)


def _socs_fast(source: torch.Tensor, cfg: GenerativeConfig, device):
    from .physics import socs_from_sym
    from .pixel_source import map_source_to_hopkins
    from optics.source import build_hopkins_grids
    from so.doe_so.symmetry import symmetrize_source

    so = cfg.cpw.so
    _, _, fx_hop, fy_hop, _, _, ds = build_hopkins_grids(
        so.N_s, so.sigma_max, device,
    )
    sym = symmetrize_source(map_source_to_hopkins(
        source.detach(), fx_hop, fy_hop, so.sigma_max, ds,
    ))
    with torch.no_grad():
        return socs_from_sym(
            sym, cfg, device,
            fx_hop=fx_hop, fy_hop=fy_hop, df=ds,
            backend="full",
        )
