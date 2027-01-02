from dataclasses import dataclass, field
from typing import Optional, Tuple

from ret_loss.config import PWConfig

@dataclass
class BSplineMOConfig:
    wavelength_nm: float = 193.0
    na: float = 1.35
    n_medium: float = 1.414

    freq_grid_size: int = 129
    N_s: int = 65
    n_kernels_socs0: int = 128
    n_kernels_socs2: int = 64

    pixel_size_nm: float = 1.0

    working_pixel_nm: float = 4.0

    n_ctrl_pts: int = 120
    n_sraf_ctrl_pts: int = 40
    polygon_samples_per_segment: int = 6
    n_srafs: int = 100
    sraf_radius_nm: float = 15.0

    sraf_min_edge_dist_nm: float = 50.0
    sraf_fit_bulge_nm: float = 10.0
    freq_margin: float = 0.002

    use_ctm_init: bool = True
    ctm_iterations: int = 1000
    ctm_working_pixel_nm: float = 1.0
    ctm_n_kernels_socs0: Optional[int] = None
    ctm_n_kernels_socs2: Optional[int] = None
    ctm_lr: float = 0.01
    ctm_temperature_init: float = 0.8
    ctm_temperature_final: float = 0.3
    ctm_soft_scale: float = 0.3
    ctm_tv_weight: float = 0.005
    ctm_doses: Tuple[float, ...] = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12)
    ctm_defocuses_nm: Tuple[float, ...] = (0.0, 40.0, 80.0, 120.0)
    ctm_sraf_level: float = 0.6
    ctm_sraf_min_area: int = 50
    ctm_closing_kernel: int = 11
    ctm_max_srafs: int = 200
    ctm_save_diagnostics: bool = True

    ctm_edge_weight_beta: float = 8.0
    ctm_edge_sigma_nm: float = 30.0

    ctm_sraf_level_mode: str = "fixed"
    ctm_sraf_level_min: float = 0.15
    ctm_sraf_level_max: float = 0.60

    use_distance_constraint: bool = True
    al_d_min_nm: float = 50.0
    al_rho_init: float = 50.0
    al_rho_growth: float = 1.5
    al_tolerance: float = 1
    al_soft_alpha: float = 50.0
    al_n_samples: int = 1000

    al_self_d_min_nm: float = 1.5
    al_self_arc_frac: float = 0.08
    al_self_weight: float = 30.0

    redistribute_interval: int = 50

    w_tension: float = 1
    w_bend: float = 1

    lr: float = 0.5
    mo_outer_iters: int = 10
    mo_inner_iters: int = 500
    weight_decay: float = 0.0

    resist_threshold: float = 0.225
    resist_steepness: float = 50.0
    loss_resist_steepness: float = 20.0

    pw: PWConfig = field(default_factory=PWConfig)

    save_dir: str = ""
    save_interval: int = 50
    progress: bool = False

    label_validate: bool = True
    label_repair: bool = True
    label_min_area_px: float = 50.0
