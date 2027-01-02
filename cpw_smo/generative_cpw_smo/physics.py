import os
import sys
from typing import Optional, Tuple

import torch
from torch import Tensor

_proj_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


def socs_from_sym(
    sym: Tensor,
    cfg,
    device: torch.device,
    *,
    fx_hop: Tensor,
    fy_hop: Tensor,
    df: float,
    backend: Optional[str] = None,
) -> Tuple["object", "object"]:
    from optics.source import SourceConfig as HopkinsSourceConfig

    so = cfg.cpw.so
    backend = backend or cfg.cpw.socs_backend
    if backend != "full":
        raise ValueError(f"socs backend must be 'full', got {backend!r}")
    out = []
    for tcc_type, n_kernels in (
        ("tcc0", so.n_kernels_socs0),
        ("tcc2", so.n_kernels_socs2),
    ):
        from optics.cache import compute_socks_from_source

        hop = HopkinsSourceConfig(
            wavelength_nm=so.wavelength_nm, na=so.na, n_medium=so.n_medium,
        )
        out.append(compute_socks_from_source(
            sym, hop, fx=fx_hop, fy=fy_hop, N_f=sym.shape[0], df=df,
            n_kernels=n_kernels, tcc_type=tcc_type, device=device,
        ))
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out[0], out[1]
