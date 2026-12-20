"""Frozen front-end: DINOv2-S patch features (semantic) and MoGe-2 metric depth (geometry). Proposal §5.1."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import CKPT, IMG_H, IMG_W, GRID_H, GRID_W, DEPTH_H, DEPTH_W

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Frontend:
    def __init__(self, device="cuda", load_dino=True, load_moge=True):
        self.device = device
        if load_dino:
            from transformers import Dinov2Model
            self.dino = Dinov2Model.from_pretrained(str(CKPT / "dinov2-small")).to(device).eval().half()
        if load_moge:
            from moge.model.v2 import MoGeModel
            self.moge = MoGeModel.from_pretrained(str(CKPT / "moge-2-vits-normal" / "model.pt")).to(device).eval()
        self.pca_mean = self.pca_comp = None

    # ---------------------------------------------------------------- DINOv2
    @torch.no_grad()
    def dino_tokens(self, img_u8):
        """img_u8 (B,3,H,W) uint8 -> (B,384,GRID_H,GRID_W) float16 patch tokens."""
        x = img_u8.to(self.device).float().div(255)
        x = F.interpolate(x, size=(IMG_H, IMG_W), mode="bilinear", antialias=True, align_corners=False)
        x = ((x - _MEAN.to(x.device)) / _STD.to(x.device)).half()
        out = self.dino(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS
        return out.transpose(1, 2).reshape(x.shape[0], -1, GRID_H, GRID_W)

    def set_pca(self, mean, comp):
        self.pca_mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.pca_comp = torch.as_tensor(comp, dtype=torch.float32, device=self.device)  # (384, D)

    @torch.no_grad()
    def project(self, tok):
        """(B,384,h,w) -> (B,D,h,w) PCA-reduced, float16."""
        B, C, h, w = tok.shape
        x = tok.float().permute(0, 2, 3, 1).reshape(-1, C)
        y = (x - self.pca_mean) @ self.pca_comp
        return y.reshape(B, h, w, -1).permute(0, 3, 1, 2).half()

    # ---------------------------------------------------------------- MoGe-2
    @torch.no_grad()
    def moge_raw(self, img_u8, fov_x_deg=None, num_tokens=None):
        x = img_u8.to(self.device).float().div(255)
        fov = None if fov_x_deg is None else torch.full((x.shape[0],), float(fov_x_deg), device=self.device)
        return self.moge.infer(x, fov_x=fov, num_tokens=num_tokens, use_fp16=True)

    @torch.no_grad()
    def depth_grid(self, img_u8, fov_x_deg, num_tokens=900, chunk=16):
        """Metric z-depth pooled to (B,DEPTH_H,DEPTH_W) float16, 0 where invalid (sky, MoGe mask).

        num_tokens=900 runs ~5x faster than MoGe's default for our <=640x480 images (median depth within ~8%,
        measured 2026-12-10); MoGe is run in sub-batches because large batches overflow 32-bit indexing.
        """
        outs = [self.moge_raw(img_u8[s:s + chunk], fov_x_deg, num_tokens) for s in range(0, img_u8.shape[0], chunk)]
        d = torch.cat([o["depth"] for o in outs]).float()
        m = torch.cat([o["mask"] for o in outs]).float() * torch.isfinite(d).float()
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0) * m
        num = F.adaptive_avg_pool2d(d[:, None], (DEPTH_H, DEPTH_W))
        den = F.adaptive_avg_pool2d(m[:, None], (DEPTH_H, DEPTH_W))
        g = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.zeros_like(num))[:, 0]
        return g.clamp(max=80.0).half()


def fit_pca(token_batches, dim):
    """token_batches: list of (B,384,h,w) tensors -> (mean[384], comp[384,dim], explained_ratio)."""
    X = torch.cat([t.float().permute(0, 2, 3, 1).reshape(-1, t.shape[1]) for t in token_batches], 0)
    mean = X.mean(0)
    Xc = X - mean
    cov = Xc.T @ Xc / (X.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order], evecs[:, order]
    return mean.cpu().numpy(), evecs[:, :dim].cpu().numpy(), float(evals[:dim].sum() / evals.sum())
