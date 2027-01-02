import torch
import torch.nn.functional as F

def _sample(field, u, v):
    grid = torch.stack([u, v], -1).view(1, 1, -1, 2).to(
        device=field.device, dtype=torch.float32) * 2.0
    return F.grid_sample(field[None, None].float(), grid, mode="bilinear",
                         padding_mode="border", align_corners=False).reshape(-1).to(u.device)

def _grad_fields(field):
    gx = torch.zeros_like(field)
    gy = torch.zeros_like(field)
    gx[:, :-1] = field[:, 1:] - field[:, :-1]
    gy[:-1, :] = field[1:, :] - field[:-1, :]
    return gx, gy

def point_features(pb, cls, cx, cy, sx, sy, ext, area,
                   tmap, sdf, sdf_gx, sdf_gy, logit_ch, logit_gx, logit_gy,
                   R):

    pb = pb.reshape(-1, 2).float()
    n = pb.shape[0]
    u = (pb[:, 0] - cx) / ext
    v = (pb[:, 1] - cy) / ext
    occ = _sample(tmap, u, v)
    sd = _sample(sdf, u, v)
    sgx = _sample(sdf_gx, u, v)
    sgy = _sample(sdf_gy, u, v)
    lg = _sample(logit_ch, u, v) / 5.0
    lgx = _sample(logit_gx, u, v) / 5.0
    lgy = _sample(logit_gy, u, v) / 5.0
    nb = torch.roll(pb, -1, 0)
    pv = torch.roll(pb, 1, 0)
    tang = (nb - pv)
    tang_n = tang.norm(dim=1).clamp_min(1e-6)
    tanx = tang[:, 0] / tang_n
    tany = tang[:, 1] / tang_n
    tn = (nb - pb)
    tn = tn / tn.norm(dim=1).clamp_min(1e-6).unsqueeze(1)
    curv = (tn * torch.roll(tn, 1, 0)).sum(1)
    class_feat = torch.full((n,), float(cls), dtype=torch.float32)
    bbox_feat = torch.tensor([sx / ext, sy / ext, area], dtype=torch.float32)
    X = torch.stack([
        u, v, occ, sd, sgx, sgy, lg, lgx, lgy,
        tanx, tany, curv, class_feat,
        bbox_feat[0].expand(n), bbox_feat[1].expand(n),
    ], dim=-1)
    X = torch.cat([X, bbox_feat[2].expand(n, 1)], dim=-1)
    return X, u, v
