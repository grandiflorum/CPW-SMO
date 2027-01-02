from dataclasses import dataclass
from typing import Optional

from mo.B_spline_mo.config import BSplineMOConfig

@dataclass
class BatchBSplineMOConfig(BSplineMOConfig):

    num_mask: Optional[int] = None

    segment_size: int = 1
    use_checkpoint: bool = True
    kernel_chunk_size: int = 8
    curve_chunk_size: int = 8
    condition_chunk_size: int = 4
    ctm_segment_size: Optional[int] = None

    verbose: bool = True

    def __post_init__(self):

        if self.ctm_segment_size is None:
            self.ctm_segment_size = self.segment_size
