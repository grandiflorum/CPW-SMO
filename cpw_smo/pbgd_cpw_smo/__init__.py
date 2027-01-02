import os
import sys

_proj_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_hopkins_dir = os.path.join(_proj_root, "lithosim", "gen_hopkins")
for _p in [_proj_root, _hopkins_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .config import CPWSMOConfig

__all__ = ["CPWSMOConfig"]
