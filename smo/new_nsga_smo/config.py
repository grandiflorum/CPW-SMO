
import os
import sys
from dataclasses import dataclass, field

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_root = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in (_proj_root, _hopkins_root):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from so.ga_so.config import GAConfig
from mo.nsga_mo.config import NSGAMOConfig


@dataclass
class NewNSGASMOConfig:

    so: GAConfig = field(default_factory=GAConfig)
    mo: NSGAMOConfig = field(default_factory=NSGAMOConfig)

    n_outer_iters: int = 3

    save_dir: str = "./results/new_nsga_smo/"
    init_source_path: str = "init_source.npy"
    seed: int = 0
    log_interval: int = 1

    def __post_init__(self):
        if self.n_outer_iters < 1:
            raise ValueError(
                f"n_outer_iters must be >= 1, got {self.n_outer_iters}"
            )
        for name in ("wavelength_nm", "na", "n_medium", "N_s"):
            if getattr(self.so, name) != getattr(self.mo, name):
                raise ValueError(
                    f"so.{name} ({getattr(self.so, name)}) must equal "
                    f"mo.{name} ({getattr(self.mo, name)})"
                )
        for name in ("n_kernels_socs0", "n_kernels_socs2"):
            if getattr(self.so, name) != getattr(self.mo, name):
                raise ValueError(
                    f"so.{name} ({getattr(self.so, name)}) must equal "
                    f"mo.{name} ({getattr(self.mo, name)})"
                )
        if self.so.resist_threshold != self.mo.resist_threshold:
            raise ValueError(
                f"so.resist_threshold ({self.so.resist_threshold}) must equal "
                f"mo.resist_threshold ({self.mo.resist_threshold})"
            )
        if self.so.pw is not self.mo.pw:
            self.mo.pw = self.so.pw


    @property
    def wavelength_nm(self) -> float: return self.so.wavelength_nm

    @property
    def na(self) -> float: return self.so.na

    @property
    def n_medium(self) -> float: return self.so.n_medium

    @property
    def sigma_max(self) -> float: return self.so.sigma_max

    @property
    def N_s(self) -> int: return self.so.N_s

    @property
    def n_kernels_socs0(self) -> int: return self.so.n_kernels_socs0

    @property
    def n_kernels_socs2(self) -> int: return self.so.n_kernels_socs2

    @property
    def pixel_size_nm(self) -> float: return self.mo.pixel_size_nm

    @property
    def resist_threshold(self) -> float: return self.so.resist_threshold

    @property
    def pw(self): return self.so.pw
