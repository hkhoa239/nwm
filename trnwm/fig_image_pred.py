"""Image-space qualitative results (docs/ijcai/figures/trnwm_image_pred.drawio).

Same four test items as the feature-space figure (assets_qualitative/provenance.json; goal 8 steps ahead, ground-truth pose).
Columns (all in the rectified camera used by the model):
  o_t                         input frame
  transport (pixels)          the model's exact SE(2) transport function (geometry.transport) applied to the RGB frame at
                              pixel resolution, with the cached MoGe-2 depth upsampled 8x (validity-normalised bilinear);
                              grey = no point lands there (not co-visible); thin splatting cracks (gaps closed by a 5x5
                              morphological closing) are filled from covered neighbours. No learning involved.
  copy / ours / true (dec.)   the visualization-only decoder (trnwm.vis_decoder; trained on training trajectories only,
                              not part of TR-NWM) applied to Phi(o_t), to the model's prediction F_hat (transport +
                              residual) and to the true future features Phi(o_{t+8}); the last shows the decoder's own blur.
  o_{t+8}                     true future frame

python -m trnwm.fig_image_pred   ->   docs/ijcai/figures/assets_image_pred/
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .eval_items import Index
from .fig_motivation import cal_tensors
from .fig_qualitative import CACHE, K, model, predict
from .vis_decoder import OUT as DEC_DIR, load as load_decoder

OUT = ROOT / "docs" / "ijcai" / "figures" / "assets_image_pred"
SRC = ROOT / "docs" / "ijcai" / "figures" / "assets_qualitative" / "provenance.json"
DEV = "cuda"
HW = (120, 160)            # display resolution (H, W)
SS = 8                      # depth / point supersampling for the pixel transport (8x: no splat cracks under magnification)
GREY = 0.82


def rect_frame(ds, name, t):
    from .camera import rectifier
    img = np.array(Image.open(DATA / ds / name / f"{t}.jpg").convert("RGB"))
    r = rectifier(ds)
    if r is not None:
        img = r(img)
    return np.array(Image.fromarray(img).resize((HW[1], HW[0]), Image.BICUBIC))


@torch.no_grad()
def pixel_transport(img, dc, cal, xi):
    """img (H,W,3) uint8, dc (1,48,64) metric depth (0 = invalid) -> warped RGB (H,W,3) in [0,1], coverage (H,W) bool."""
    H, W = HW
    x = torch.as_tensor(img, device=DEV).permute(2, 0, 1)[None].float() / 255
    v = (dc > 0).float()[:, None]
    up = lambda a, mode: F.interpolate(a, size=(H * SS, W * SS), mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))
    d = (up(dc[:, None] * v, "bilinear") / up(v, "bilinear").clamp(min=1e-6))[:, 0]
    d = d * (up(v, "nearest")[:, 0] > 0.5)
    Fo, M, _ = G.transport(x, d, *cal, xi, *cal, (H, W))
    c = (M > 0).float()[:, None]
    # close thin splatting cracks only (gaps a 5x5 morphological closing marks as covered), with a coverage-normalised
    # 5x5 average of covered neighbours; larger holes (not co-visible) stay grey
    closed = 1 - F.max_pool2d(1 - F.max_pool2d(c, 5, 1, 2), 5, 1, 2)
    num = F.avg_pool2d(Fo * c, 5, 1, 2); den = F.avg_pool2d(c, 5, 1, 2)
    fill = (closed > 0.5) & (c < 0.5) & (den > 0)
    Fo = torch.where(fill, num / den.clamp(min=1e-6), Fo); cov_t = (c > 0.5) | fill
    cov = cov_t[0, 0].cpu().numpy()
    out = Fo[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    out[~cov] = GREY
    return out, cov


def save(a, path):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(a).save(path, quality=93)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = json.load(open(SRC)); residual, res_path = model(); dec = load_decoder()
    prov = {"script": "trnwm/trnwm/fig_image_pred.py", "items_from": str(SRC.relative_to(ROOT)), "residual": res_path,
            "decoder": str((DEC_DIR / "decoder.pt").relative_to(ROOT)), "decoder_log": json.load(open(DEC_DIR / "log.json"))["log"][-1],
            "items": {}}
    for ds, it in src["items"].items():
        z = dict(np.load(CACHE / f"{ds}.npz")); ix = Index(ds); r = it["item_index"]; name, t = it["trajectory"], it["t"]
        assert str(z["names"][r]) == name and int(z["t"][r]) == t
        o = predict(ds, [r], z, ix, residual)
        s, cal = cal_tensors(ds, 1)
        dc = torch.as_tensor(z["depth_c"][[r]].astype(np.float32), device=DEV) * s
        P, yaw = ix.local_path(int(z["traj"][r]), t, K)
        xi = torch.tensor([[P[-1][0], P[-1][1], yaw]], dtype=torch.float32, device=DEV)
        cur, fut = rect_frame(ds, name, t), rect_frame(ds, name, t + K)
        warp, cov = pixel_transport(cur, dc, cal, xi)
        rgb = lambda f: F.interpolate(dec(f), size=HW, mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        save(cur, OUT / f"{ds}_cur.jpg"); save(fut, OUT / f"{ds}_fut.jpg"); save(warp, OUT / f"{ds}_warp.jpg")
        for k, f in (("copy", o["fc"]), ("ours", o["F_hat"]), ("true", o["fg"])):
            save(rgb(f), OUT / f"{ds}_dec_{k}.jpg")
        fut_f = fut.astype(np.float32) / 255
        l1 = lambda a: round(float(np.abs(a - fut_f).mean()), 4)
        prov["items"][ds] = {"item_index": r, "trajectory": name, "t": t, "pixel_coverage": round(float(cov.mean()), 3),
                             "pixel_transport_l1_on_covered": round(float(np.abs(warp - fut_f)[cov].mean()), 4),
                             "decoded_l1_vs_true_frame": {"copy": l1(rgb(o["fc"])), "ours": l1(rgb(o["F_hat"])), "true_features": l1(rgb(o["fg"]))}}
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


def baselines():
    """RAE-NWM-B frames (trnwm.baseline_frames, 224 x 224 = its 4:3 centre crop squashed) -> our display camera: un-squash to
    the raw 4:3 frame size, then the same fisheye rectification as our pipeline (RECON, SACSoN), then the display size."""
    from .camera import rectifier
    rd = OUT / "raenwm"; prov = json.load(open(rd / "provenance.json"))
    src = json.load(open(SRC))["items"]
    for ds in prov["items"]:
        raw = Image.open(DATA / ds / src[ds]["trajectory"] / f"{src[ds]['t']}.jpg").size        # (W, H), 4:3
        r = rectifier(ds)
        for k in ("pred224", "gt224"):
            im = np.array(Image.open(rd / f"{ds}_{k}.png").convert("RGB").resize(raw, Image.BICUBIC))
            if r is not None:
                im = r(im)
            Image.fromarray(im).resize((HW[1], HW[0]), Image.BICUBIC).save(OUT / f"{ds}_rae{'' if k == 'pred224' else '_gt'}.jpg", quality=93)
    print("RAE-NWM-B frames written for", list(prov["items"]))


if __name__ == "__main__":
    import sys
    baselines() if sys.argv[1:] == ["baselines"] else main()
