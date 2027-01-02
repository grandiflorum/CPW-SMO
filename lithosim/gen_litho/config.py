from __future__ import annotations

import os
import sys
from dataclasses import dataclass, asdict
from typing import Any, Dict

_HERE = os.path.dirname(os.path.abspath(__file__))
_HOPKINS = os.path.join(os.path.dirname(_HERE), "gen_hopkins")
if _HOPKINS not in sys.path:
    sys.path.insert(0, _HOPKINS)

from optics.source import SourceConfig, build_hopkins_grids


@dataclass
class GenLithoConfig:


    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414
    sigma_max: float = 1.0
    N_s: int = 65


    n_kernels_tcc0: int = 128
    n_kernels_tcc2: int = 64


    d_model: int = 128
    encoder_depth: int = 6
    decoder_depth: int = 3
    num_heads: int = 4
    mlp_ratio: float = 2.0
    attn_k: int = 8
    dropout: float = 0.0
    query_chunk: int = 8192
    source_threshold: float = 0.0
    global_attn_layers: int = 1
    orthonormalize_fields: bool = True


    field_norm_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.N_s % 2 != 1:
            raise ValueError(f"N_s must be odd, got {self.N_s}")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if self.N_s < 3:
            raise ValueError("N_s must be >= 3")

    @property
    def N_f(self) -> int:
        return 2 * self.N_s - 1

    @property
    def df(self) -> float:
        return 2.0 * self.sigma_max / (self.N_s - 1)

    def source_config(self) -> SourceConfig:
        return SourceConfig(
            wavelength_nm=self.wavelength_nm,
            na=self.na,
            n_medium=self.n_medium,
            sigma_max=self.sigma_max,
            N_s=self.N_s,
        )

    def grids(self, device=None):
        return build_hopkins_grids(self.N_s, self.sigma_max, device=device)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GenLithoConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
