"""Feature-space comparison for the slides (qualitative only): RAE-NWM-B's predicted frame vs our prediction, both in OUR
frozen DINOv2-S + PCA-128 feature space, against the true future features (same items as Fig. 3, goal 8 steps ahead,
ground-truth motion; RAE-NWM-B was not trained on TartanDrive, so three datasets).

RAE-NWM-B frame (trnwm.baseline_frames, 224 x 224 = its 4:3 view squashed) -> un-squash to the raw 4:3 frame -> the same
fisheye rectification as our cache -> our Frontend (DINOv2-S, PCA) -> 12 x 16 x 128. Checks: (i) our true future frame
through the same Frontend reproduces the cached future features; (ii) RAE-NWM-B's OWN ground-truth frame through the same
224 path gives the error floor of that path. No metric is reported anywhere; numbers are kept in provenance as checks.

python -m trnwm.fig_feat_compare   ->   docs/ijcai/figures/assets_feat_compare/
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .camera import rectifier, static_mask
from .config import CACHE as FCACHE, DATA, GRID_H, GRID_W, ROOT
from .eval_items import Index
from .fig_overview import cmap_png, rgb_of, save_grid
from .fig_qualitative import CACHE, ERR_MAX, model, predict

OUT = ROOT / "docs" / "ijcai" / "figures" / "assets_feat_compare"
SRC = ROOT / "docs" / "ijcai" / "figures" / "assets_qualitative" / "provenance.json"
RAE = ROOT / "docs" / "ijcai" / "figures" / "assets_image_pred" / "raenwm"
DSS = ("recon", "scand", "sacson")


def frame_u8(ds, arr):
    r = rectifier(ds)
    if r is not None:
        arr = r(arr)
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)[None]


@torch.no_grad()
def main():
    from .frontend import Frontend
    OUT.mkdir(parents=True, exist_ok=True)
    fe = Frontend("cuda", load_moge=False); p = np.load(FCACHE / "pca.npz"); fe.set_pca(p["mean"], p["comp"])
    residual, _ = model(); src = json.load(open(SRC))["items"]; prov = {"script": "trnwm/trnwm/fig_feat_compare.py", "items": {}}
    for ds in DSS:
        it = src[ds]; z = dict(np.load(CACHE / f"{ds}.npz")); ix = Index(ds); r = it["item_index"]; name, t = it["trajectory"], it["t"]
        o = {k: v[0].float() for k, v in predict(ds, [r], z, ix, residual).items()}
        keep = torch.as_tensor(~static_mask(ds, (GRID_H, GRID_W)), device="cuda")
        enc = lambda u8: fe.project(fe.dino_tokens(u8))[0].float()
        raw = np.array(Image.open(DATA / ds / name / f"{t + 8}.jpg").convert("RGB"))
        f_true_re = enc(frame_u8(ds, raw))                                            # check (i)
        W, H = raw.shape[1], raw.shape[0]
        sq = lambda f: np.array(Image.open(RAE / f).convert("RGB").resize((W, H), Image.BICUBIC))
        f_rae = enc(frame_u8(ds, sq(f"{ds}_pred224.png")))
        f_rae_gt = enc(frame_u8(ds, sq(f"{ds}_gt224.png")))                          # check (ii)
        cd = lambda a: 1 - F.cosine_similarity(a, o["fg"], dim=0)
        m = lambda e: round(float(e[keep].mean()), 4)
        stack = np.concatenate([o["fc"][:3].reshape(3, -1).cpu().numpy(), o["fg"][:3].reshape(3, -1).cpu().numpy()], 1)
        lo, hi = np.percentile(stack, 2, 1), np.percentile(stack, 98, 1)                # identical to fig_qualitative
        save_grid(rgb_of(f_rae.cpu().numpy(), lo, hi), OUT / f"{ds}_rae_feat.png")
        e = cd(f_rae).cpu().numpy(); cmap_png(np.where(keep.cpu().numpy(), e, 0.0), OUT / f"{ds}_e_rae.png", "magma", 0.0, ERR_MAX)
        prov["items"][ds] = {"trajectory": name, "t": t, "check_true_frame_reencoded_vs_cache": m(cd(f_true_re)),
                             "check_rae_path_floor_on_its_gt_frame": m(cd(f_rae_gt)),
                             "cos_dist_rae_pred": m(cd(f_rae)), "cos_dist_ours": m(o["e_hat"]), "cos_dist_copy": m(o["e_copy"])}
        print(ds, prov["items"][ds], flush=True)
    prov["note"] = ("qualitative only; numbers are pipeline checks, not results. Feature colours: PCA channels 0-2 with the same "
                    "per-row scale as Fig. 3; error maps: per-cell cosine distance to the true future features, 0..%.1f" % ERR_MAX)
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
