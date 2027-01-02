
import torch
import torch.nn.functional as F
from torch import Tensor


def load_source_on_hopkins(
    path: str,
    fx: Tensor,
    fy: Tensor,
    sigma_max: float = 1.0,
    device: torch.device = None,
) -> Tensor:
    if device is None:
        device = fx.device
    if path.endswith(".npy"):
        import numpy as np

        arr = np.load(path).astype("float32")
        data = torch.from_numpy(arr).to(device)
    else:
        from PIL import Image
        import numpy as np

        img = Image.open(path).convert("L")
        data = torch.from_numpy(
            np.asarray(img, dtype="float32") / 255.0
        ).to(device)

    grid = torch.stack([fx / sigma_max, fy / sigma_max], dim=-1).unsqueeze(0)
    sampled = F.grid_sample(
        data[None, None], grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    )[0, 0]
    r2 = fx ** 2 + fy ** 2
    return sampled * (r2 <= 1.0).float()


def socs_from_png_source(
    source_path: str,
    config,
    n_kernels_socs0: int,
    n_kernels_socs2: int,
    device: torch.device,
    sigma_max: float = 1.0,
):
    from optics.cache import compute_socks_from_source
    from optics.source import SourceConfig, build_hopkins_grids

    src_fx, src_fy, fx, fy, _N_s, N_f, ds = build_hopkins_grids(
        config.N_s, sigma_max, device,
    )
    source_grid = load_source_on_hopkins(
        source_path, src_fx, src_fy, sigma_max, device,
    )
    grid = torch.stack([fx / sigma_max, fy / sigma_max], dim=-1).unsqueeze(0)
    source = F.grid_sample(
        source_grid[None, None], grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    )[0, 0]
    source = source * (((fx ** 2 + fy ** 2) <= 1.0).float())
    total = source.sum() * (ds ** 2)
    if total > 0:
        source = source / total

    hop = SourceConfig(
        wavelength_nm=float(config.wavelength_nm),
        na=float(config.na),
        n_medium=float(config.n_medium),
    )
    socs0 = compute_socks_from_source(
        source, hop, fx=fx, fy=fy, N_f=N_f, df=ds,
        n_kernels=n_kernels_socs0, tcc_type="tcc0", device=device,
    )
    socs2 = compute_socks_from_source(
        source, hop, fx=fx, fy=fy, N_f=N_f, df=ds,
        n_kernels=n_kernels_socs2, tcc_type="tcc2", device=device,
    )
    return socs0, socs2
