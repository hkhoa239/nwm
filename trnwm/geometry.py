"""Geometry for TR-NWM: camera model, lifting, SE(2) transport, z-buffer splatting.

Frames
  body   : x forward, y left, z up; origin on the ground below the robot.
  camera : x right, y down, z forward (OpenCV); mounted at height h with pitch phi (positive = down).
Intrinsics are normalised: K = (fx/W, fy/H, cx/W, cy/H).
An SE(2) motion dxi = (dx, dy, dtheta) is the pose of the NEW body frame expressed in the OLD one.

The transport operator has no learned parameters and takes no action embedding (proposal §5.2).
"""
import math
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- SE(2)
def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def se2_compose(a, b):
    """a ⊕ b for poses (..., 3)."""
    c, s = torch.cos(a[..., 2]), torch.sin(a[..., 2])
    x = a[..., 0] + c * b[..., 0] - s * b[..., 1]
    y = a[..., 1] + s * b[..., 0] + c * b[..., 1]
    return torch.stack([x, y, wrap(a[..., 2] + b[..., 2])], -1)


def se2_inverse(a):
    c, s = torch.cos(a[..., 2]), torch.sin(a[..., 2])
    x = -(c * a[..., 0] + s * a[..., 1])
    y = -(-s * a[..., 0] + c * a[..., 1])
    return torch.stack([x, y, -a[..., 2]], -1)


def relative_se2(pos_a, yaw_a, pos_b, yaw_b):
    """Pose of b expressed in the frame of a (works for numpy-like tensors)."""
    d = pos_b - pos_a
    c, s = torch.cos(yaw_a), torch.sin(yaw_a)
    dx = c * d[..., 0] + s * d[..., 1]
    dy = -s * d[..., 0] + c * d[..., 1]
    return torch.stack([dx, dy, wrap(yaw_b - yaw_a)], -1)


def transform_points(X, dxi):
    """Body-frame points X (B,N,3) -> coordinates in the new body frame after motion dxi (B,3)."""
    c, s = torch.cos(dxi[:, 2])[:, None], torch.sin(dxi[:, 2])[:, None]
    x = X[..., 0] - dxi[:, 0:1]
    y = X[..., 1] - dxi[:, 1:2]
    return torch.stack([c * x + s * y, -s * x + c * y, X[..., 2]], -1)


# ---------------------------------------------------------------- camera
def cam_to_body_rotation(pitch):
    """R_bc (B,3,3): camera axes -> body axes for a camera pitched down by `pitch` (rad)."""
    pitch = torch.as_tensor(pitch, dtype=torch.float32).reshape(-1)
    B = pitch.shape[0]
    R0 = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]], device=pitch.device).expand(B, 3, 3)
    c, s = torch.cos(pitch), torch.sin(pitch)
    Ry = torch.zeros(B, 3, 3, device=pitch.device)
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = c, s, 1, -s, c
    return Ry @ R0


def pixel_rays(H, W, K, device):
    """Camera-frame rays (B,H,W,3) with z=1 at pixel centres of an H x W grid. K: (B,4) normalised."""
    v, u = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    un = (u.float() + 0.5) / W
    vn = (v.float() + 0.5) / H
    x = (un[None] - K[:, 2, None, None]) / K[:, 0, None, None]
    y = (vn[None] - K[:, 3, None, None]) / K[:, 1, None, None]
    return torch.stack([x, y, torch.ones_like(x)], -1)


def lift(depth, K, height, pitch):
    """depth (B,H,W) metres (0 = invalid; MoGe depth is z-depth) -> body points (B,H,W,3), valid (B,H,W)."""
    B, H, W = depth.shape
    rays = pixel_rays(H, W, K, depth.device)
    Xc = rays * depth[..., None]
    R = cam_to_body_rotation(pitch.to(depth.device))
    Xb = torch.einsum("bij,bhwj->bhwi", R, Xc)
    Xb = Xb + torch.stack([torch.zeros_like(height), torch.zeros_like(height), height], -1).to(depth.device)[:, None, None, :]
    return Xb, depth > 0


def project(Xb, K, height, pitch, H, W):
    """Body points (B,N,3) -> pixel coords u,v in [0,W),[0,H) of an H x W grid, camera depth z (B,N)."""
    R = cam_to_body_rotation(pitch.to(Xb.device))
    t = torch.stack([torch.zeros_like(height), torch.zeros_like(height), height], -1).to(Xb.device)
    Xc = torch.einsum("bji,bnj->bni", R, Xb - t[:, None, :])
    z = Xc[..., 2]
    zc = z.clamp(min=1e-6)
    un = Xc[..., 0] / zc * K[:, 0, None] + K[:, 2, None]
    vn = Xc[..., 1] / zc * K[:, 1, None] + K[:, 3, None]
    return un * W, vn * H, z


# ---------------------------------------------------------------- splatting
def splat(feat, u, v, z, valid, H, W, rel_band=0.1, cover_count=3.0):
    """Soft z-buffer splat of points into an H x W grid.

    feat (B,N,C), u,v,z (B,N), valid (B,N). Returns F (B,C,H,W), M (B,H,W) coverage in [0,1],
    D (B,H,W) front-surface depth (0 where empty). Points within rel_band*z_min of the nearest surface
    in a cell are averaged with weights exp(-(z - z_min)/(rel_band*z_min)).
    """
    B, N, C = feat.shape
    feat, u, v, z = feat.float(), u.float(), v.float(), z.float()   # geometry in fp32 even under autocast
    ui, vi = torch.floor(u).long(), torch.floor(v).long()
    ok = valid & (z > 0.05) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    cell = (torch.arange(B, device=feat.device)[:, None] * (H * W) + vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1))
    cell = torch.where(ok, cell, torch.full_like(cell, B * H * W))  # dump bin
    big = torch.full((B * H * W + 1,), float("inf"), device=feat.device)
    zmin = big.scatter_reduce(0, cell.reshape(-1), torch.where(ok, z, torch.full_like(z, float("inf"))).reshape(-1), reduce="amin")
    zm = zmin[cell]
    band = rel_band * zm.clamp(min=1e-3)
    front = ok & (z <= zm + 2 * band)
    w = torch.where(front, torch.exp(-(z - zm) / band), torch.zeros_like(z))
    acc = torch.zeros(B * H * W + 1, C, device=feat.device, dtype=feat.dtype)
    acc.index_add_(0, cell.reshape(-1), (feat * w[..., None]).reshape(-1, C))
    wsum = torch.zeros(B * H * W + 1, device=feat.device).index_add_(0, cell.reshape(-1), w.reshape(-1))
    cnt = torch.zeros(B * H * W + 1, device=feat.device).index_add_(0, cell.reshape(-1), front.float().reshape(-1))
    Fo = (acc[:-1] / wsum[:-1, None].clamp(min=1e-8)).reshape(B, H, W, C).permute(0, 3, 1, 2)
    M = (cnt[:-1] / cover_count).clamp(max=1.0).reshape(B, H, W)
    D = torch.where(torch.isfinite(zmin[:-1]), zmin[:-1], torch.zeros_like(zmin[:-1])).reshape(B, H, W)
    Fo = Fo * (M > 0).unsqueeze(1)
    return Fo, M, D


# ---------------------------------------------------------------- transport
def sample_features(feat_grid, H, W):
    """Bilinearly resample a feature grid (B,C,h,w) at the pixel centres of an H x W grid -> (B,H*W,C)."""
    up = F.interpolate(feat_grid.float(), size=(H, W), mode="bilinear", align_corners=False)
    return up.flatten(2).transpose(1, 2)


def transport(feat_grid, depth, K_src, h_src, p_src, dxi, K_tgt, h_tgt, p_tgt, out_hw):
    """Exact geometric transport of frozen features (proposal §5.2).

    feat_grid (B,C,gh,gw), depth (B,dh,dw) metres, K_* (B,4), h_*/p_* (B,), dxi (B,3).
    Returns F (B,C,H,W), M (B,H,W), D (B,H,W) for the target camera after motion dxi.
    """
    B, C = feat_grid.shape[:2]
    dh, dw = depth.shape[1:]
    Xb, valid = lift(depth.float(), K_src, h_src, p_src)
    feats = sample_features(feat_grid, dh, dw)
    X1 = transform_points(Xb.reshape(B, -1, 3), dxi)
    H, W = out_hw
    u, v, z = project(X1, K_tgt, h_tgt, p_tgt, H, W)
    return splat(feats, u, v, z, valid.reshape(B, -1), H, W)


def ray_embedding(K, H, W, device):
    """(B,2,H,W) normalised ray directions (x/z, y/z) of a target camera: lets the residual know the camera."""
    r = pixel_rays(H, W, K, device)
    return r[..., :2].permute(0, 3, 1, 2)


# ---------------------------------------------------------------- v16 additions (proposal/wm_prediction_plan.md)
SKY_DEPTH = 500.0


def sky_fill(depth, K, pitch, static=None, far=SKY_DEPTH):
    """Lift invalid, non-ego depth cells whose camera ray points above the horizon at `far` metres (rotation-only
    transport for sky). depth (B,H,W) metres, 0 = invalid; K (B,4); pitch (B,); static (H,W) bool, True = ego-pixel."""
    B, H, W = depth.shape
    rays = pixel_rays(H, W, K, depth.device)
    R = cam_to_body_rotation(pitch.to(depth.device))
    up = torch.einsum("bij,bhwj->bhwi", R, rays)[..., 2] > 0
    fill = (depth <= 0) & up
    if static is not None:
        fill = fill & ~torch.as_tensor(static, device=depth.device)[None]
    return torch.where(fill, torch.full_like(depth, far), depth)


def transport_multi(feats, depths, K_src, h_src, p_src, dxis, K_tgt, h_tgt, p_tgt, out_hw):
    """Transport of several source frames into one target view with a single soft z-buffer.
    feats (B,F,C,gh,gw), depths (B,F,dh,dw) metres (all 0 = frame absent), dxis (B,F,3) = target pose in each
    source frame's body frame. Calibration tensors are per item (B,...). Returns F (B,C,H,W), M (B,H,W), D (B,H,W)."""
    B, Fn, C = feats.shape[:3]
    dh, dw = depths.shape[2:]
    rep = lambda x: x.repeat_interleave(Fn, 0)
    Xb, valid = lift(depths.reshape(B * Fn, dh, dw).float(), rep(K_src), rep(h_src), rep(p_src))
    f = sample_features(feats.reshape(B * Fn, C, *feats.shape[3:]), dh, dw)            # (B*F, N, C)
    X1 = transform_points(Xb.reshape(B * Fn, -1, 3), dxis.reshape(B * Fn, 3))
    H, W = out_hw
    u, v, z = project(X1, rep(K_tgt), rep(h_tgt), rep(p_tgt), H, W)
    N = dh * dw
    return splat(f.reshape(B, Fn * N, C), u.reshape(B, Fn * N), v.reshape(B, Fn * N), z.reshape(B, Fn * N),
                 valid.reshape(B, Fn * N), H, W)
