from dataclasses import dataclass, field
from typing import Optional

from cpw_smo.pbgd_cpw_smo.config import CPWSMOConfig

@dataclass
class ModelConfig:

    d_model: int = 256
    n_heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.0

    n_layers_vertex: int = 2
    n_layers_polygon: int = 2
    n_layers_set: int = 2

    n_layers_ar: int = 6
    n_layers_source: int = 6

    max_ctx_contours: int = 16
    max_ctx_vertices: int = 0

    per_target_spectral: bool = True
    cpw_pool: bool = True
    spline_residual: bool = True
    spline_context: bool = True
    bbox_normalized: bool = True
    sraf_prev_residual: bool = False
    sraf_center_head: bool = False
    sraf_map_head: bool = True
    use_sraf_map_decode: bool = False
    use_forced_decode: bool = False
    sraf_extra: int = 16
    self_feed: bool = False
    set_sraf_queries: int = 96
    use_set_sraf_decode: bool = False
    use_dense_mask_decode: bool = False
    dense_map_size: int = 384
    dense_width: int = 32
    dense_model_dim: int = 128
    dense_heads: int = 4
    dense_layers: int = 2
    dense_threshold: float = 0.5
    dense_main_threshold: Optional[float] = None
    dense_sraf_threshold: Optional[float] = None
    dense_upscale: int = 2
    dense_main_min_area: float = 0.4
    dense_sraf_min_area: float = 0.12
    dense_target_ss: int = 0
    dense_main_match_area: bool = False
    dense_main_area_ratio: float = 0.998
    dense_sraf_match_area: bool = False
    dense_sraf_area_ratio: float = 0.0
    set_sraf_threshold: float = 0.0
    set_target_mains: bool = False
    mask_conditioned_source: bool = True
    harmonic_unconditional: bool = False
    use_target_raster: bool = True
    target_raster_size: int = 64
    target_patch: int = 8
    use_source_context: bool = True
    source_ctx_size: int = 32
    source_ctx_patch: int = 4
    use_phys_source_features: bool = True
    source_conditioning_v2: bool = False
    source_label_weight: float = 0.0
    source_residual_gain: float = 1.0
    mask_source_ctx_init: bool = False
    sraf_guard_enabled: bool = False
    sraf_guard_area_cap: float = 0.25
    sraf_guard_component_cap: float = 0.05
    sraf_guard_min_area_ratio: float = 0.002
    sraf_guard_shrink_factor: float = 0.75
    sraf_guard_print_margin: float = 0.5
    sraf_guard_print_dilate_nm: float = 10.0
    sraf_guard_near_nm: float = 8.0
    sraf_guard_rounds: int = 6
    sraf_guard_conditions: tuple = (
        (1.0, 0.0), (1.12, 0.0), (1.08, 0.0), (1.04, 0.0),
        (1.0, 90.0), (0.96, 60.0), (0.92, 0.0),
    )
    sraf_refine_steps: int = 0
    sraf_refine_clean_init: bool = False
    sraf_refine_auto: bool = False
    sraf_refine_clean_threshold: float = 0.01
    sraf_refine_clean_steps: int = 100
    sraf_refine_clean_stage1_frac: float = 0.4
    sraf_refine_clean_mse_weight_stage1: float = 20.0
    sraf_refine_clean_mse_weight: float = 100.0
    sraf_refine_clean_epe_stage_steps: int = 20
    sraf_refine_clean_area_stage_steps: int = 30
    sraf_refine_area_weight: float = 0.0
    sraf_refine_area_cap: float = 0.4
    sraf_refine_component_cap: float = 0.1
    sraf_refine_wp: float = 16.0
    sraf_refine_sp: int = 2
    sraf_refine_lr: float = 0.2
    sraf_refine_mse_weight: float = 100.0
    sraf_refine_mse_weight_stage1: float = 20.0
    sraf_refine_stage1_frac: float = 0.5
    sraf_refine_epe_mean_weight: float = 0.0
    sraf_refine_epe_worst_weight: float = 0.0
    sraf_refine_epe_stage_steps: int = 0
    sraf_refine_guard_margin: float = 0.4
    sraf_refine_guard_steepness: float = 20.0
    sraf_refine_clean_shrink: float = 0.85
    sraf_refine_clean_rounds: int = 8
    sraf_refine_clean_near_nm: float = 8.0
    sraf_refine_final_guard: bool = True

@dataclass
class GenerativeConfig:

    cpw: CPWSMOConfig = field(default_factory=CPWSMOConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    max_targets: int = 16
    n_vertices_per_polygon: int = 64
    max_contours_per_target: int = 64
    max_curves: int = 176
    source_patch: int = 5

    refine_steps: int = 200

    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 4
    epochs: int = 100
    warmup_frac: float = 0.05
    grad_window: int = 8
    grad_clip: float = 1.0
    sraf_spatial_order: bool = True

    save_dir: str = "./results/generative_cpw_smo/"
    verbose: bool = True

    def __post_init__(self) -> None:
        if self.max_targets < 1:
            raise ValueError(f"max_targets must be >= 1, got {self.max_targets}")
        if self.max_curves < 1:
            raise ValueError(f"max_curves must be >= 1, got {self.max_curves}")
        if self.n_vertices_per_polygon < 4:
            raise ValueError(
                f"a closed polygon needs >= 4 vertices, got "
                f"n_vertices_per_polygon={self.n_vertices_per_polygon}"
            )
        if self.max_contours_per_target < 1:
            raise ValueError(
                f"max_contours_per_target must be >= 1, got "
                f"{self.max_contours_per_target}"
            )
        if self.source_patch < 1:
            raise ValueError(f"source_patch must be >= 1, got {self.source_patch}")
        if self.model.d_model % self.model.n_heads != 0:
            raise ValueError(
                f"d_model ({self.model.d_model}) must be divisible by n_heads "
                f"({self.model.n_heads})"
            )
        if self.grad_window < 0:
            raise ValueError(f"grad_window must be >= 0, got {self.grad_window}")
        if self.model.max_ctx_contours < 0:
            raise ValueError(
                f"max_ctx_contours must be >= 0, got {self.model.max_ctx_contours}"
            )


    @property
    def N_s(self) -> int:
        return self.cpw.so.N_s

    @property
    def n_ctrl_pts(self) -> int:
        return self.cpw.mo.n_ctrl_pts

    @property
    def n_sraf_ctrl_pts(self) -> int:
        return self.cpw.mo.n_sraf_ctrl_pts

    @property
    def pw(self):
        return self.cpw.pw
