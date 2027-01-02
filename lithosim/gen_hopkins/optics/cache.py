from typing import Dict, Optional

import os

import torch
from torch import Tensor

from .source import SourceConfig
from .socs import SOCKernels

_MODULES: Dict[str, "torch.jit.ScriptModule"] = {}
_MODULE_FILES = {"tcc0": "tcco.pt", "tcc2": "tcc2.pt"}


def _load_tcc_module(tcc_type: str) -> "torch.jit.ScriptModule":
    mod = _MODULES.get(tcc_type)
    if mod is None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            _MODULE_FILES[tcc_type],
        )
        mod = torch.jit.load(path, map_location="cpu")
        mod.eval()
        _MODULES[tcc_type] = mod
    return mod


def compute_socks_from_source(
    source: Tensor,
    config: SourceConfig,
    fx: Tensor,
    fy: Tensor,
    *,
    N_f: int = None,
    df: float = None,
    energy_frac: float = 0.999,
    n_kernels: Optional[int] = None,
    tcc_type: str = "tcc0",
    device: Optional[torch.device] = None,
) -> SOCKernels:

    if tcc_type not in ("tcc0", "tcc2"):
        raise ValueError(f"tcc_type must be 'tcc0' or 'tcc2', got {tcc_type!r}")

    if df is None:
        df = 4.0 / ((N_f if N_f is not None else source.shape[0]) - 1)

    module = _load_tcc_module(tcc_type)
    with torch.jit.optimized_execution(False):
        eigenvalues, eigenfunctions = module(
            source,
            fx,
            fy,
            float(config.wavelength_nm),
            float(config.na),
            float(config.n_medium),
            float(df),
            -1 if n_kernels is None else int(n_kernels),
            float(energy_frac),
        )
    n = int(source.shape[0])
    return SOCKernels(
        eigenvalues=eigenvalues,
        eigenfunctions=eigenfunctions,
        grid_shape=(n, n),
    )
