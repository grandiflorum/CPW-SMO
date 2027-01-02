from dataclasses import dataclass, field, replace
from typing import List, Optional, Union

from optics.source import find_nearest_valid_Ns

from batch_mo.B_spline_batch_mo.config import BatchBSplineMOConfig
from smo.pbgd_smo.config import PBGDSMOConfig

@dataclass
class StageSpec:

    n_iters: int
    N_s: Optional[int] = None
    n_kernels_socs0: Optional[int] = None
    n_kernels_socs2: Optional[int] = None
    mo_outer_iters: Optional[int] = None
    mo_inner_iters: Optional[int] = None

def nearest_doe_grid(sigma_max: float, target: int) -> int:

    base = target if target % 2 == 1 else target + 1
    residue = (base - 1) % 4
    base = base - residue if residue <= 2 else base + (4 - residue)
    return find_nearest_valid_Ns(sigma_max, max(5, base), step=4)

def coarse_to_fine_stages(config: "CPWSMOConfig") -> List[StageSpec]:

    total = config.n_outer_iters
    if total < 3:
        return [StageSpec(n_iters=total)]

    n_coarse = max(1, round(0.3 * total))
    n_medium = max(1, round(0.3 * total))
    n_fine = max(1, total - n_coarse - n_medium)

    follow_outer = max(1, round(0.5 * config.mo.mo_outer_iters))
    follow_inner = max(1, round(0.5 * config.mo.mo_inner_iters))

    N_coarse = nearest_doe_grid(config.sigma_max, round(0.5 * config.so.N_s))
    N_medium = nearest_doe_grid(config.sigma_max, round(0.75 * config.so.N_s))
    if N_medium <= N_coarse:
        N_medium = nearest_doe_grid(config.sigma_max, N_coarse + 4)

    coarse_stage = StageSpec(
        n_iters=n_coarse if N_medium < config.so.N_s else total - n_fine,
        N_s=N_coarse,
        n_kernels_socs0=max(1, round(0.25 * config.so.n_kernels_socs0)),
        n_kernels_socs2=max(1, round(0.25 * config.so.n_kernels_socs2)),
        mo_outer_iters=follow_outer, mo_inner_iters=follow_inner,
    )
    fine_stage = StageSpec(n_iters=n_fine)
    if N_medium >= config.so.N_s:
        return [coarse_stage, fine_stage]

    return [
        coarse_stage,
        StageSpec(
            n_iters=n_medium, N_s=N_medium,
            n_kernels_socs0=max(1, round(0.5 * config.so.n_kernels_socs0)),
            n_kernels_socs2=max(1, round(0.5 * config.so.n_kernels_socs2)),
            mo_outer_iters=follow_outer, mo_inner_iters=follow_inner,
        ),
        fine_stage,
    ]

def resolve_stages(config: "CPWSMOConfig") -> Optional[List[StageSpec]]:

    stages = config.stages
    if isinstance(stages, str):
        if stages != "coarse-to-fine":
            raise ValueError(
                f"stages must be None, a list of StageSpec, or 'coarse-to-fine'; "
                f"got {stages!r}"
            )
        stages = coarse_to_fine_stages(config)
    if not stages:
        return None

    stages = [
        replace(
            stage,
            N_s=config.so.N_s if stage.N_s is None else stage.N_s,
            n_kernels_socs0=(
                config.so.n_kernels_socs0 if stage.n_kernels_socs0 is None
                else stage.n_kernels_socs0
            ),
            n_kernels_socs2=(
                config.so.n_kernels_socs2 if stage.n_kernels_socs2 is None
                else stage.n_kernels_socs2
            ),
            mo_outer_iters=(
                config.mo.mo_outer_iters if stage.mo_outer_iters is None
                else stage.mo_outer_iters
            ),
            mo_inner_iters=(
                config.mo.mo_inner_iters if stage.mo_inner_iters is None
                else stage.mo_inner_iters
            ),
        )
        for stage in stages
    ]
    for stage in stages:
        if stage.n_iters <= 0:
            raise ValueError(f"stage n_iters must be positive; got {stage.n_iters}")
        if stage.N_s is not None and stage.N_s % 4 != 1:
            raise ValueError(
                f"stage N_s must be 1 mod 4 (the DOE quadrant is N_s // 2 + 1 and "
                f"only mirrors back to an odd N_s when it is itself odd); "
                f"got {stage.N_s}"
            )

    last = stages[-1]
    for name, staged, base in (
        ("N_s", last.N_s, config.so.N_s),
        ("n_kernels_socs0", last.n_kernels_socs0, config.so.n_kernels_socs0),
        ("n_kernels_socs2", last.n_kernels_socs2, config.so.n_kernels_socs2),
    ):
        if staged is not None and staged != base:
            raise ValueError(
                f"the last stage must run at the full-fidelity settings: "
                f"stage {name}={staged} but so.{name}={base}"
            )
    return stages

@dataclass
class CPWSMOConfig(PBGDSMOConfig):

    mo: BatchBSplineMOConfig = field(default_factory=BatchBSplineMOConfig)

    socs_backend: str = "full"
    cpw_metric: bool = True
    save_first_snapshot: bool = True

    stages: Optional[Union[str, List[StageSpec]]] = None

    save_dir: str = "./results/pbgd_cpw_smo/"

    final_refresh: bool = False
    final_refresh_outer_iters: int = 2

    verbose: bool = True
    progress: bool = False
    progress_path: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.socs_backend not in ("full", "fast"):
            raise ValueError(
                f"socs_backend must be 'full' or 'fast', got {self.socs_backend!r}"
            )
        for name in ("wavelength_nm", "na", "n_medium"):
            if getattr(self.so, name) != getattr(self.mo, name):
                raise ValueError(
                    f"so.{name} ({getattr(self.so, name)}) must equal "
                    f"mo.{name} ({getattr(self.mo, name)}) — the mask spectrum and "
                    f"the source adjoint must share one optical model"
                )
        self.mo.verbose = False

        resolve_stages(self)
