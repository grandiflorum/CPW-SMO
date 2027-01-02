from dataclasses import dataclass, field

from so.doe_so.config import SOConfig
from mo.B_spline_mo.config import BSplineMOConfig

@dataclass
class PBGDSMOConfig:

    so: SOConfig = field(default_factory=SOConfig)
    mo: BSplineMOConfig = field(default_factory=BSplineMOConfig)

    gamma_init: float = 50.0
    gamma_growth: float = 1.2
    gamma_max: float = 1e4
    lr_source: float = 0.1
    lr_mask: float = 0.5
    n_outer_iters: int = 50

    adjoint_batch_size: int = 16

    save_dir: str = "./results/pbgd_smo/"
    init_source_path: str = "img/source/annular.png"
    init_source_steps: int = 500
    save_interval: int = 5

    def __post_init__(self):

        if self.so.N_s != self.mo.N_s:
            raise ValueError(
                f"so.N_s ({self.so.N_s}) must equal mo.N_s ({self.mo.N_s}) "
                f"— source grid size must be consistent for SOCS computation"
            )
        if self.so.N_s % 2 != 1:
            raise ValueError(f"N_s must be odd, got {self.so.N_s}")
        if self.gamma_init <= 0:
            raise ValueError(f"gamma_init must be > 0, got {self.gamma_init}")
        if self.gamma_growth < 1.0:
            raise ValueError(f"gamma_growth must be >= 1.0, got {self.gamma_growth}")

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
    def resist_threshold(self) -> float: return self.mo.resist_threshold

    @property
    def resist_steepness(self) -> float: return self.mo.resist_steepness

    @property
    def loss_resist_steepness(self) -> float: return self.mo.loss_resist_steepness

    @property
    def pw(self): return self.mo.pw
