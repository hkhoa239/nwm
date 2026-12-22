"""v16: world-model feature prediction, Step 0 diagnostics and Step 1 evaluation on DEV data only
(pre-registered in proposal/wm_prediction_plan.md). Never reads the frozen test items or split==1 trajectories.

python -m trnwm.wmdev split                       # dev trajectories (10% of training) + 300 dev items per dataset
python -m trnwm.wmdev cache recon scand ...      # dev item features/depth + Step 0a representation ceiling
python -m trnwm.wmdev selfcheck                  # v16 code path == original code path
python -m trnwm.wmdev eval --name V0 --ckpt runs/v16/V0/residual.pt     (--name T: transport only, no ckpt)
python -m trnwm.wmdev report                     # runs/v16/WMPRED_RESULTS.md
"""
import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .camera import rectifier, static_mask
from .config import CACHE, DATA, DEPTH_H, DEPTH_W, GRID_H, GRID_W, RUNS
from .prepare import load_calib, load_index

OUT = RUNS / "v16"
DSETS = ["recon", "scand", "sacson", "tartan"]
N_ITEMS = 300
NB = np.arange(-3, 4)                      # goal neighbours: frame t + 8 + j
CTX_BACK = (3, 2, 1)                       # past context frames t-3, t-2, t-1 (evaluation memory)
REPS = ("R0", "R1", "R2", "R3", "R4")
REP_DESC = {"R0": "DINOv2-S 168×224, PCA-128, 12×16 (current)", "R1": "DINOv2-S 168×224, 384-d, 12×16",
            "R2": "DINOv2-S 336×448, PCA-128, 24×32", "R3": "DINOv2-S 336×448, 384-d, 24×32",
            "R4": "DINOv2-B+reg 168×224, 768-d, 12×16"}
PAIRS = [(-1, -2), (-1, -3), (-2, -3), (1, 2), (1, 3), (2, 3)]
MIN_SEP = 0.10                             # m: pairs whose distances to the goal differ by less are skipped
HARNESS_COLS = ("recon", "sacson", "sacson_cal", "scand")
RULE_COLS = ("recon", "scand", "sacson_cal")
EVAL_SEEDS = (0, 1, 2)


def rel(idx, i, t0, t1):
    o = idx["offsets"][i]
    p0, y0 = idx["positions"][o + t0], idx["yaw"][o + t0]
    p1, y1 = idx["positions"][o + t1], idx["yaw"][o + t1]
    d = p1 - p0; c, s = np.cos(y0), np.sin(y0)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], np.arctan2(np.sin(y1 - y0), np.cos(y1 - y0))])


# ============================================================================ split
def split():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_items").mkdir(exist_ok=True)
    sp = {}
    for ds in DSETS:
        idx = load_index(ds); off = idx["offsets"]
        tr = np.where(idx["split"] == 0)[0]
        perm = np.random.default_rng(16).permutation(len(tr))
        held = np.sort(tr[perm[:math.ceil(0.1 * len(tr))]])
        sp[ds] = [int(i) for i in held]
        win = [(int(i), t) for i in held for t in range(3, int(off[i + 1] - off[i]) - 11)]
        items = []
        for k in np.random.default_rng(0).permutation(len(win)):
            i, t = win[k]; n = str(idx["names"][i])
            if all((DATA / ds / n / f"{t + d}.jpg").exists() for d in range(-3, 12)):
                items.append((i, n, int(t)))
                if len(items) == N_ITEMS:
                    break
        sha = hashlib.sha256(json.dumps(items).encode()).hexdigest()
        json.dump({"ds": ds, "rule": "proposal/wm_prediction_plan.md", "items": items, "items_sha256": sha},
                  open(OUT / "dev_items" / f"{ds}.json", "w"))
        print(f"[split] {ds}: {len(held)}/{len(tr)} training trajectories held out; {len(win)} windows; {len(items)} items; sha {sha[:12]}", flush=True)
    json.dump(sp, open(OUT / "dev_split.json", "w"))


# ============================================================================ dev cache + Step 0a
class Encoders:
    def __init__(self, dev="cuda"):
        from transformers import Dinov2WithRegistersModel
        from .frontend import Frontend
        self.fe = Frontend(dev)
        p = np.load(CACHE / "pca.npz"); self.fe.set_pca(p["mean"], p["comp"])
        self.dinob = Dinov2WithRegistersModel.from_pretrained("facebook/dinov2-with-registers-base").to(dev).eval().half()
        self.nreg = self.dinob.config.num_register_tokens
        self.dev = dev

    @torch.no_grad()
    def tokens(self, model, img_u8, hw, skip):
        from .frontend import _MEAN, _STD
        x = img_u8.to(self.dev).float().div(255)
        x = F.interpolate(x, size=hw, mode="bilinear", antialias=True, align_corners=False)
        x = ((x - _MEAN.to(x.device)) / _STD.to(x.device)).half()
        out = model(pixel_values=x).last_hidden_state[:, skip:, :]
        return out.transpose(1, 2).reshape(x.shape[0], -1, hw[0] // 14, hw[1] // 14).float()

    @torch.no_grad()
    def all_reps(self, x):
        fe = self.fe
        r1 = fe.dino_tokens(x).float()                                             # exactly the cache's tokens
        r3 = self.tokens(fe.dino, x, (336, 448), 1)
        proj = lambda t: fe.project(t).float()
        r4 = self.tokens(self.dinob, x, (168, 224), 1 + self.nreg)
        return {"R0": proj(r1), "R1": r1, "R2": proj(r3), "R3": r3, "R4": r4}


def _load_imgs(ds, name_t, rect):
    def one(nt):
        im = np.array(Image.open(DATA / ds / nt[0] / f"{nt[1]}.jpg").convert("RGB"))
        return rect(im) if rect is not None else im
    with ThreadPoolExecutor(8) as ex:
        ims = list(ex.map(one, name_t))
    return torch.from_numpy(np.ascontiguousarray(np.stack(ims))).permute(0, 3, 1, 2)


def _cell_cos(a, b, keep):
    """mean over kept cells of the per-cell cosine; a, b (B,C,h,w), keep (h,w) bool."""
    c = F.cosine_similarity(a, b, dim=1)
    return (c * keep).sum((1, 2)) / keep.sum()


def cache(ds, bs_items=8, dev="cuda", enc=None, n_items=None):
    rec = json.load(open(OUT / "dev_items" / f"{ds}.json"))
    items = rec["items"][:n_items] if n_items else rec["items"]
    idx = load_index(ds); calib = load_calib(ds); rect = rectifier(ds)
    s48 = static_mask(ds, (DEPTH_H, DEPTH_W))
    keep = {12: torch.from_numpy(~static_mask(ds, (12, 16))).float().to(dev), 24: torch.from_numpy(~static_mask(ds, (24, 32))).float().to(dev)}
    enc = enc or Encoders(dev)
    N = len(items)
    fc = np.zeros((N, 4, 128, GRID_H, GRID_W), np.float16); dc = np.zeros((N, 4, DEPTH_H, DEPTH_W), np.float16)
    fg = np.zeros((N, 128, GRID_H, GRID_W), np.float16); dg = np.zeros((N, DEPTH_H, DEPTH_W), np.float16)
    sims = {r: np.zeros((N, len(NB)), np.float32) for r in REPS}
    nb_pose = np.zeros((N, len(NB), 3)); dist_goal = np.zeros((N, len(NB))); ctx_rel = np.zeros((N, 3, 3)); gt_path = np.zeros((N, 8, 2)); gt_yaw = np.zeros(N)
    for a in range(0, N, bs_items):
        its = items[a:a + bs_items]; B = len(its)
        ctx = [(n, t + d) for _, n, t in its for d in (-3, -2, -1, 0)]
        nbs = [(n, t + 8 + j) for _, n, t in its for j in NB]
        x = _load_imgs(ds, ctx + nbs, rect)
        xc, xn = x[:len(ctx)], x[len(ctx):]
        with torch.no_grad():
            reps = enc.all_reps(xn)                                                     # (B*7, ...)
            for r, v in reps.items():
                v = v.view(B, len(NB), *v.shape[1:])
                g = v[:, 3:4].expand_as(v)
                kp = keep[12 if v.shape[-2] == 12 else 24]
                sims[r][a:a + B] = _cell_cos(v.flatten(0, 1), g.flatten(0, 1), kp).view(B, len(NB)).cpu().numpy()
            fe = enc.fe
            fctx = fe.project(fe.dino_tokens(xc)).cpu().numpy().reshape(B, 4, 128, GRID_H, GRID_W)
            fgoal = reps["R0"].view(B, len(NB), 128, GRID_H, GRID_W)[:, 3].half().cpu().numpy()
            dd = fe.depth_grid(torch.cat([xc, xn.reshape(B, len(NB), *xn.shape[1:])[:, 3]]), calib["fov_x_deg"]).cpu().numpy()
        dd[:, s48] = 0
        fc[a:a + B] = fctx; fg[a:a + B] = fgoal
        dc[a:a + B] = dd[:4 * B].reshape(B, 4, DEPTH_H, DEPTH_W); dg[a:a + B] = dd[4 * B:]
        for b, (i, n, t) in enumerate(its):
            k = a + b
            nb_pose[k] = np.stack([rel(idx, i, t, t + 8 + j) for j in NB])
            gpos = nb_pose[k, 3, :2]
            dist_goal[k] = np.linalg.norm(nb_pose[k, :, :2] - gpos, axis=1)
            ctx_rel[k] = np.stack([rel(idx, i, t - m, t) for m in CTX_BACK])           # pose of frame t in frame t-m
            P = np.stack([rel(idx, i, t, t + s) for s in range(1, 9)])
            gt_path[k] = P[:, :2]; gt_yaw[k] = P[-1, 2]
        if (a // bs_items) % 10 == 0:
            print(f"[cache] {ds} {a + B}/{N}", flush=True)
    (OUT / "devcache").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "devcache" / f"{ds}.npz", traj=np.array([i for i, _, _ in items]), t=np.array([t for _, _, t in items]),
             feats_ctx=fc, depth_ctx=dc, feats_g=fg, depth_g=dg, nb_pose=nb_pose, dist_goal=dist_goal, ctx_rel=ctx_rel,
             gt_path=gt_path, gt_yaw=gt_yaw, items_sha256=rec["items_sha256"], **{f"sims_{r}": v for r, v in sims.items()})
    print(f"[cache] {ds} done: {N} items", flush=True)
    return enc


# ============================================================================ rendering on dev items
class DevItems:
    def __init__(self, ds, dev="cuda"):
        self.ds, self.dev = ds, dev
        self.z = dict(np.load(OUT / "devcache" / f"{ds}.npz"))
        self.N = len(self.z["t"])
        cal = load_calib(ds); s = float(cal.get("depth_scale", 1.0))
        self.s = s
        self.K = torch.tensor(cal["K_norm"], dtype=torch.float32, device=dev)
        self.h, self.p = float(cal["height_m"]) * s, float(cal["pitch_rad"])
        self.static48 = torch.from_numpy(static_mask(ds, (DEPTH_H, DEPTH_W))).to(dev)
        self.keep12 = torch.from_numpy(~static_mask(ds, (GRID_H, GRID_W))).float().to(dev)
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
        self.fc = T(self.z["feats_ctx"][:, 3]); self.dc = T(self.z["depth_ctx"][:, 3]) * s
        self.pf = T(self.z["feats_ctx"][:, :3]); self.pd = T(self.z["depth_ctx"][:, :3]) * s
        self.ctx_rel = T(self.z["ctx_rel"]); self.fg = T(self.z["feats_g"])

    def cal(self, B):
        return (self.K[None].expand(B, -1), torch.full((B,), self.h, device=self.dev), torch.full((B,), self.p, device=self.dev))

    @torch.no_grad()
    def render(self, model, items, ends, sky=False, memory=False, chunk=None):
        """items (B,) long, ends (B,N,3) metric target poses in the current frame. Returns F_hat, M, (B,N,C,h,w)/(B,N,h,w)."""
        from .wmcore import render
        B, N = ends.shape[:2]
        chunk = chunk or (240 if memory else 960)
        per = max(1, chunk // N)
        outF, outM = [], []
        for a in range(0, B, per):
            it = items[a:a + per]; b = len(it)
            rep = lambda x: x[it].repeat_interleave(N, 0)
            e = ends[a:a + per].reshape(-1, 3)
            past = None
            if memory:
                px = G.se2_compose(rep(self.ctx_rel), e[:, None, :].expand(-1, len(CTX_BACK), -1))
                past = (rep(self.pf), rep(self.pd), px)
            Fh, _, M, _, _ = render(model, rep(self.fc), rep(self.dc), e, self.cal(b * N), self.cal(b * N), sky, self.static48, past)
            outF.append(Fh.view(b, N, *Fh.shape[1:])); outM.append(M.view(b, N, *M.shape[1:]))
        return torch.cat(outF), torch.cat(outM)

    def scores(self, Fh, M, items, residual):
        """operational score (= goal.expert2_scores weights) and uniform non-ego score; (B,N) each."""
        g = self.fg[items][:, None].expand_as(Fh)
        cos = F.cosine_similarity(Fh, g, dim=2)
        w = M + 0.3 * (1 - M) if residual else M
        op = (cos * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-6)
        uni = (cos * self.keep12).sum((2, 3)) / self.keep12.sum()
        return op, uni


def load_variant(ckpt, dev="cuda"):
    from .residual import Residual
    if not ckpt:
        return None, {"sky": False, "memory": False, "soft": False}
    ck = torch.load(ckpt, map_location=dev)
    a = ck["args"]
    m = Residual(d=a.get("d", 256), layers=a.get("layers", 6), use_source=not a.get("no_source", False), action_embedding=a.get("action_embedding", False), soft=a.get("soft", False)).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m, {"sky": bool(a.get("sky", False)), "memory": bool(a.get("memory", False)), "soft": bool(a.get("soft", False))}


# ============================================================================ evaluation of one variant
@torch.no_grad()
def eval_variant(name, ckpt, dev="cuda", n_items=None, s1=True, dsets=DSETS):
    from .harness_matnwm import COLUMNS, SP, action_stats, ate_units, ctrl_to_plan, mu_sigma, N_CAND, N_CTRL, T_STEPS, TOPK
    from .metrics import metric_errors
    model, opt = load_variant(ckpt, dev)
    res, arrays = {"name": name, "ckpt": str(ckpt), "opts": opt}, {}
    for ds in dsets:
        D = DevItems(ds, dev)
        N = min(n_items or D.N, D.N)
        items = torch.arange(N, device=dev)
        # ---- ranking renders: 7 along-track neighbour poses (j=0 = goal), cross ±0.5 m, yaw ±10°
        nb = torch.as_tensor(D.z["nb_pose"][:N], dtype=torch.float32, device=dev)
        goal = nb[:, 3]
        pert = torch.tensor([[0, 0.5, 0], [0, -0.5, 0], [0, 0, math.radians(10)], [0, 0, -math.radians(10)]], device=dev)
        pp = G.se2_compose(goal[:, None].expand(-1, 4, -1).reshape(-1, 3), pert[None].expand(N, -1, -1).reshape(-1, 3)).view(N, 4, 3)
        ends = torch.cat([nb, pp], 1)
        Fh, M = D.render(model, items, ends, opt["sky"], opt["memory"])
        op, uni = D.scores(Fh, M, items, model is not None)
        arrays[f"{ds}/rank_op"] = op.cpu().numpy(); arrays[f"{ds}/rank_uni"] = uni.cpu().numpy()
        arrays[f"{ds}/cov_goal"] = (M[:, 3] > 0.5).float().mul(D.keep12).sum((1, 2)).div(D.keep12.sum()).cpu().numpy()
        # prediction error at the true goal pose (non-ego cells; 8 steps)
        cd = 1 - F.cosine_similarity(Fh[:, 3], D.fg[items], dim=1)
        arrays[f"{ds}/err_goal"] = ((cd * D.keep12).sum((1, 2)) / D.keep12.sum()).cpu().numpy()
        del Fh, M
        # ---- Step 0c coverage budget (geometry only)
        if model is None:
            gi = goal[:, None]
            for tag, sky, mem in (("base", False, False), ("sky", True, False), ("mem", False, True), ("sky_mem", True, True)):
                _, Mg = D.render(None, items, gi, sky, mem)
                arrays[f"{ds}/cov0c_{tag}"] = ((Mg[:, 0] > 0.5).float() * D.keep12).sum((1, 2)).div(D.keep12.sum()).cpu().numpy()
                if tag == "base":
                    dgv = torch.as_tensor(D.z["depth_g"][:N].astype(np.float32), device=dev)
                    inval = F.adaptive_avg_pool2d((dgv <= 0).float()[:, None], (GRID_H, GRID_W))[:, 0] > 0.5
                    unc = (Mg[:, 0] <= 0.5) & (D.keep12 > 0)
                    arrays[f"{ds}/unc_skylike"] = ((unc & inval).float().sum((1, 2)) / unc.float().sum((1, 2)).clamp(min=1)).cpu().numpy()
        # ---- harness ATE on dev items
        cols = [c for c in HARNESS_COLS if (c if c != "sacson_cal" else "sacson") == ds]
        for col in cols:
            stats = action_stats(); mu0, sig0 = mu_sigma(col); sp = SP[ds]
            gt_u = D.z["gt_path"][:N] / sp; gt_yaw = D.z["gt_yaw"][:N]
            ate = np.zeros((len(EVAL_SEEDS), N)); head = np.zeros((len(EVAL_SEEDS), N))
            ctl = {"random": np.zeros((len(EVAL_SEEDS), N)), "oracle": np.zeros((len(EVAL_SEEDS), N))} if model is None else None
            for si, sd in enumerate(EVAL_SEEDS):
                g = torch.Generator().manual_seed(1000 * sd + COLUMNS.index(col))
                gc = torch.Generator().manual_seed(7000 + 1000 * sd + COLUMNS.index(col))
                for a in range(0, N, 10):
                    B = min(10, N - a)
                    ctrl = torch.randn(B, N_CAND, N_CTRL, 3, generator=g) * sig0 + mu0
                    pos, yaw = ctrl_to_plan(ctrl.flatten(0, 1), stats)
                    pos = pos.view(B, N_CAND, T_STEPS, 2); yaw = yaw.view(B, N_CAND)
                    e = torch.cat([pos[:, :, -1] * sp, yaw[..., None]], -1).to(dev)
                    it = items[a:a + B]
                    Fh, M = D.render(model, it, e, opt["sky"], opt["memory"])
                    s2, _ = D.scores(Fh, M, it, model is not None)
                    top = s2.float().topk(TOPK, dim=1).indices.cpu()
                    for b in range(B):
                        c = ctrl[b, top[b]].mean(0, keepdim=True)
                        p_, y_ = ctrl_to_plan(c, stats)
                        ate[si, a + b] = ate_units(p_[0].numpy(), gt_u[a + b])
                        head[si, a + b] = metric_errors(p_[0].numpy() * sp, float(y_[0]), gt_u[a + b] * sp, gt_yaw[a + b])[2]
                    if ctl is not None:
                        pn = pos.numpy()
                        fresh = torch.randn(B, N_CAND, N_CTRL, 3, generator=gc) * sig0 + mu0
                        fpos, _ = ctrl_to_plan(fresh.flatten(0, 1), stats); fpos = fpos.view(B, N_CAND, T_STEPS, 2).numpy()
                        for b in range(B):
                            k = a + b
                            ctl["random"][si, k] = np.mean([ate_units(pn[b, torch.randperm(N_CAND, generator=gc)[:TOPK].numpy()].mean(0), gt_u[k]) for _ in range(20)])
                            ctl["oracle"][si, k] = np.sort([ate_units(fpos[b, j], gt_u[k]) for j in range(N_CAND)])[:TOPK].mean()
            arrays[f"{col}/ate"] = ate; arrays[f"{col}/head"] = head
            if ctl is not None:
                pm, _ = ctrl_to_plan(mu0.expand(1, N_CTRL, 3).clone(), stats)
                arrays[f"{col}/prior_mean"] = np.array([ate_units(pm[0].numpy(), gt_u[k]) for k in range(N)])
                for k, v in ctl.items():
                    arrays[f"{col}/{k}"] = v
            print(f"[eval {name}] {col}: ATE {ate.mean():.3f} (seeds {', '.join(f'{x:.3f}' for x in ate.mean(1))})", flush=True)
        arrays[f"{ds}/traj"] = D.z["traj"][:N]
        if s1:
            res[f"{ds}/S1"] = s1_errors(ds, model, opt, dev)
        print(f"[eval {name}] {ds}: goal err {arrays[f'{ds}/err_goal'].mean():.3f}, coverage {arrays[f'{ds}/cov_goal'].mean():.3f}"
              + (f", S1 {json.dumps({k: round(v, 3) for k, v in res[f'{ds}/S1'].items()})}" if s1 else ""), flush=True)
    od = OUT / ("eval" if n_items is None else "eval_smoke")
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / f"{name}.npz", **arrays)
    json.dump(res, open(od / f"{name}.json", "w"), indent=1)


@torch.no_grad()
def s1_errors(ds, model, opt, dev="cuda", n=2048):
    """S1: cosine distance at the true pose on dev-trajectory pairs (offsets 2/4/8/16; training-style memory)."""
    from .data import DSCache
    from .wmcore import Batcher, forward_v16, pairs_v16
    c = DSCache(ds, in_ram=False)
    held = json.load(open(OUT / "dev_split.json"))[ds]
    V = pairs_v16(c, (2, 4, 8, 16), held, opt["memory"])
    V = V[np.sort(np.random.default_rng(0).choice(len(V), min(n, len(V)), replace=False))]
    bt = Batcher(c, dev)
    acc = {k: [] for k in ("cov", "unc", "all", "copy_all")}
    for s0 in range(0, len(V), 256):
        b = bt.batch(V, np.arange(s0, min(s0 + 256, len(V))), opt["memory"])
        F_hat, _, ft, _, M, _, fs = forward_v16(model, bt, b, opt["sky"], opt["memory"], 0.0, use_residual=model is not None)
        cd = 1 - F.cosine_similarity(F_hat, ft, dim=1)
        ok = (bt.keep > 0)[None].expand_as(M)
        acc["cov"].append(cd[(M > 0.5) & ok]); acc["unc"].append(cd[(M <= 0.5) & ok]); acc["all"].append(cd[ok])
        acc["copy_all"].append((1 - F.cosine_similarity(fs, ft, dim=1))[ok])
    return {k: float(torch.cat(v).mean()) for k, v in acc.items()}


# ============================================================================ self-check
@torch.no_grad()
def selfcheck(dev="cuda"):
    from .data import DSCache
    from .goal import expert2_scores
    from .train_residual import forward as forward_orig, make_batch
    from .wmcore import Batcher, forward_v16, pairs_v16
    model, _ = load_variant(RUNS / "v2" / "residual" / "residual.pt", dev)
    c = DSCache("scand", in_ram=False)
    tr = np.where(c.idx["split"] == 0)[0][:5]
    P = pairs_v16(c, (2, 4, 8, 16), tr, memory=True)
    sel = np.arange(0, len(P), max(1, len(P) // 64))[:64]
    bt = Batcher(c, dev)
    b = bt.batch(P, sel, memory=True)
    o1 = forward_orig(model, c, make_batch(c, P[:, :5], sel, dev), dev)
    o2 = forward_v16(model, bt, b, False, False, 0.0)
    ok1 = all(torch.allclose(x, y, atol=1e-4) for x, y in zip(o1, o2))
    # memory with every past frame absent must equal no memory
    b0 = dict(b); b0["pd"] = torch.zeros_like(b["pd"])
    o3 = forward_v16(model, bt, b0, False, True, 0.0)
    ok2 = all(torch.allclose(x, y, atol=1e-4) for x, y in zip(o2[:5], o3[:5]))
    # dev-item scorer == goal.expert2_scores
    D = DevItems("scand", dev)
    it = torch.arange(6, device=dev)
    ends = torch.as_tensor(D.z["nb_pose"][:6], dtype=torch.float32, device=dev)
    Fh, M = D.render(model, it, ends)
    op, _ = D.scores(Fh, M, it, True)
    ref = expert2_scores(D.fc[it], D.dc[it], D.cal(6), D.fg[it], D.cal(6), ends, model)
    ok3 = torch.allclose(op, ref, atol=1e-4)
    print(f"[selfcheck] v16 forward == original: {ok1}; absent memory == no memory: {ok2}; dev scorer == expert2_scores: {ok3}", flush=True)
    assert ok1 and ok2 and ok3


# ============================================================================ statistics
def _cluster_boot(num, den, cl, n=2000, seed=0):
    """ratio-of-sums bootstrap over clusters; num/den per item. Returns (point, draws)."""
    u, inv = np.unique(cl, return_inverse=True)
    cn = np.bincount(inv, weights=num, minlength=len(u)); cd = np.bincount(inv, weights=den, minlength=len(u))
    idx = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    return num.sum() / den.sum(), cn[idx].sum(1) / np.maximum(cd[idx].sum(1), 1e-12)


def pair_acc(score, dist):
    """along-track pair accuracy per item: (correct, valid) counts; score/dist (N,7) indexed by NB."""
    c = np.zeros(len(score)); v = np.zeros(len(score))
    for j1, j2 in PAIRS:
        a, b = j1 + 3, j2 + 3
        ok = np.abs(dist[:, a] - dist[:, b]) >= MIN_SEP
        win = np.where(score[:, a] > score[:, b], 1.0, np.where(score[:, a] == score[:, b], 0.5, 0.0))
        c += win * ok; v += ok
    return c, v


def true_vs(score, dist):
    """S2: true goal pose scored above each perturbation. Returns dict of (correct, valid) per family."""
    out = {}
    nb_ok = np.zeros(len(score)); nb_c = np.zeros(len(score))
    for j in (-3, -2, -1, 1, 2, 3):
        ok = dist[:, j + 3] >= MIN_SEP
        w = np.where(score[:, 3] > score[:, j + 3], 1.0, np.where(score[:, 3] == score[:, j + 3], 0.5, 0.0))
        nb_c += w * ok; nb_ok += ok
    out["along"] = (nb_c, nb_ok)
    for fam, cols in (("cross", (7, 8)), ("yaw", (9, 10))):
        c = sum(np.where(score[:, 3] > score[:, k], 1.0, np.where(score[:, 3] == score[:, k], 0.5, 0.0)) for k in cols)
        out[fam] = (c, np.full(len(score), 2.0))
    return out


def ci(draws):
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def fmt(p, d, nd=3):
    lo, hi = ci(d)
    return f"{p:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ============================================================================ report
def report():
    L = []
    w = L.append
    w("# v16: world-model feature prediction, Step 0 and Step 1 (dev data only)\n")
    w("Generated by `python -m trnwm.wmdev report`. Pre-registration: `proposal/wm_prediction_plan.md` (written before the runs). "
      "All numbers are on held-out *training* trajectories (dev split); no test item was used. "
      "[ ] = 95% cluster-bootstrap CI over trajectories (2000 resamples).\n")
    sp = json.load(open(OUT / "dev_split.json"))
    zs = {ds: dict(np.load(OUT / "devcache" / f"{ds}.npz")) for ds in DSETS if (OUT / "devcache" / f"{ds}.npz").exists()}
    w("Dev data: " + "; ".join(f"{ds} {len(sp[ds])} trajectories, {len(z['t'])} items" for ds, z in zs.items()) + ".\n")

    # ---- 0a
    w("## Step 0a: representation ceiling (real future frames as a perfect world model)\n")
    w("Along-track pair accuracy: frame t+8+j1 more similar to the goal frame t+8 than frame t+8+j2, 0<|j1|<|j2|≤3, same side; "
      f"pairs whose distances to the goal differ by < {MIN_SEP} m are skipped. Chance = 0.5.\n")
    w("| Representation | " + " | ".join(zs) + " | pooled |")
    w("|---|" + "---|" * (len(zs) + 1))
    pooled0a = {}
    for r in REPS:
        cells, draws, pts = [], [], []
        for ds, z in zs.items():
            c, v = pair_acc(z[f"sims_{r}"], z["dist_goal"])
            p, d = _cluster_boot(c, v, z["traj"])
            cells.append(fmt(p, d)); draws.append(d); pts.append(p)
        pooled0a[r] = (float(np.mean(pts)), np.mean(draws, 0))
        w(f"| {r}: {REP_DESC[r]} | " + " | ".join(cells) + f" | {fmt(*pooled0a[r])} |")
    w("")
    r0 = pooled0a["R0"][0]
    w(f"- Rule 1 (R0 pooled ≥ 0.80 → representation is not the main along-track limit): R0 = {r0:.3f} → "
      + ("**representation is NOT the main limit**" if r0 >= 0.80 else "**R0 below 0.80: representation limits along-track**"))
    better = []
    for r in REPS[1:]:
        dd = pooled0a[r][1] - pooled0a["R0"][1]; diff = pooled0a[r][0] - r0
        lo, hi = ci(dd)
        flag = diff >= 0.05 and lo > 0
        better.append(r) if flag else None
        w(f"- {r} − R0 pooled: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (" → **≥ 0.05 with CI > 0: flags Step 2**" if flag else ""))
    w(f"- Rule 2 (any R1–R4 ≥ R0 + 0.05, CI excluding 0): " + (f"**met by {', '.join(better)}** (Step 2 worth doing; needs go-ahead)" if better else "**not met**"))
    w("")

    ev = {}
    for f in sorted((OUT / "eval").glob("*.npz")):
        ev[f.stem] = (dict(np.load(f)), json.load(open(f.with_suffix(".json"))))
    order = [k for k in ("T", "V0", "V1", "V2", "V3", "V4", "V5") if k in ev]

    # ---- 0b
    if order:
        w("## Step 0b: prediction loss on the same pairs (R0, predicted from frame t at the true poses)\n")
        w("Uniform weights over non-ego cells, as in 0a. Operational scorer weights in parentheses.\n")
        w("| World model | " + " | ".join(zs) + " | pooled |")
        w("|---|" + "---|" * (len(zs) + 1))
        w("| ceiling (true features, R0) | " + " | ".join(fmt(*_cluster_boot(*pair_acc(z["sims_R0"], z["dist_goal"]), z["traj"])) for z in zs.values()) + f" | {fmt(*pooled0a['R0'])} |")
        pooled0b = {}
        for k in order:
            a, _ = ev[k]
            cells, draws, pts, ops = [], [], [], []
            for ds, z in zs.items():
                p, d = _cluster_boot(*pair_acc(a[f"{ds}/rank_uni"][:, :7], z["dist_goal"]), z["traj"])
                po, _ = _cluster_boot(*pair_acc(a[f"{ds}/rank_op"][:, :7], z["dist_goal"]), z["traj"])
                cells.append(f"{fmt(p, d)} ({po:.3f})"); draws.append(d); pts.append(p); ops.append(po)
            pooled0b[k] = (float(np.mean(pts)), np.mean(draws, 0))
            w(f"| {k} | " + " | ".join(cells) + f" | {fmt(*pooled0b[k])} ({np.mean(ops):.3f}) |")
        w("")
        if "V0" in pooled0b:
            gap = r0 - pooled0b["V0"][0]
            w(f"- Rule 3 (ceiling R0 − V0 ≥ 0.10 → prediction is a main along-track bottleneck): gap = {gap:+.3f} → "
              + ("**prediction IS a main along-track bottleneck**" if gap >= 0.10 else "**gap < 0.10**"))
        w("")

    # ---- 0c
    if "T" in ev:
        a, _ = ev["T"]
        w("## Step 0c: coverage at the true goal pose (8 steps; share of non-ego cells with M > 0.5)\n")
        w("| | " + " | ".join(zs) + " |")
        w("|---|" + "---|" * len(zs))
        for tag, lab in (("base", "transport (current)"), ("sky", "+ sky at infinity"), ("mem", "+ 4-frame memory"), ("sky_mem", "+ both")):
            w(f"| {lab} | " + " | ".join(f"{a[f'{ds}/cov0c_{tag}'].mean():.3f}" for ds in zs) + " |")
        w("| uncovered cells whose goal depth is invalid (sky-like), share | " + " | ".join(f"{a[f'{ds}/unc_skylike'].mean():.3f}" for ds in zs) + " |")
        w("")

    # ---- Step 1 primary
    vs = [k for k in order if k != "T"]
    if vs:
        w("## Step 1: dev harness ATE (Experiment 1 harness; 120 candidates, top-3 CEM, terminal frame; mean of 3 evaluation seeds)\n")
        w("ATE in MatNWM step units. Same candidates for every world model within a column and seed (paired).\n")
        cols = [c for c in HARNESS_COLS if f"{c}/ate" in ev[vs[0]][0]]
        w("| | " + " | ".join(cols) + " |")
        w("|---|" + "---|" * len(cols))
        if "T" in ev:
            a = ev["T"][0]
            for lab, key in (("CEM prior mean", "prior_mean"), ("random shooting (3 of 120)", "random"), ("oracle (3 closest of a fresh 120)", "oracle")):
                w(f"| {lab} | " + " | ".join(f"{np.mean(a[f'{c}/{key}']):.3f}" for c in cols) + " |")
            w("| transport only (T) | " + " | ".join(f"{a[f'{c}/ate'].mean():.3f}" for c in cols) + " |")
        for k in vs:
            a = ev[k][0]
            w(f"| {k} | " + " | ".join(f"{a[f'{c}/ate'].mean():.3f}" for c in cols) + " |")
        w("")

        def contrast(k, ref):
            a, b = ev[k][0], ev[ref][0]
            per, draws, pts, worse = {}, [], [], []
            for c in [c for c in RULE_COLS if f"{c}/ate" in a]:
                ds = "sacson" if c == "sacson_cal" else c
                d = a[f"{c}/ate"].mean(0) - b[f"{c}/ate"].mean(0)
                p, dr = _cluster_boot(d, np.ones_like(d), a[f"{ds}/traj"])
                per[c] = (p, dr); draws.append(dr); pts.append(p)
                if ci(dr)[0] > 0:
                    worse.append(c)
            pooled = (float(np.mean(pts)), np.mean(draws, 0))
            ok = ci(pooled[1])[1] < 0 and not worse
            return per, pooled, ok

        w("### Decision rule (pass: pooled CI upper < 0 and no rule column with CI lower > 0)\n")
        w("| Contrast | " + " | ".join(RULE_COLS) + " | pooled | pass |")
        w("|---|" + "---|" * (len(RULE_COLS) + 2))
        verdict = {}
        plan = [("V1", "V0"), ("V2", "V1"), ("V3", "V1"), ("V4", "V1"), ("V2", "V0"), ("V3", "V0"), ("V4", "V0"), ("V5", "best")]
        best = None
        for k, ref in plan:
            if ref == "best":
                continue
            if k in ev and ref in ev:
                per, pooled, ok = contrast(k, ref)
                verdict[(k, ref)] = (pooled, ok)
                w(f"| {k} − {ref} | " + " | ".join(fmt(per[c][0], per[c][1]) if c in per else "—" for c in RULE_COLS) + f" | {fmt(*pooled)} | {'**PASS**' if ok else 'fail'} |")
        w("")
        cand = [k for k in ("V1", "V2", "V3", "V4") if verdict.get((k, "V0"), (None, False))[1]]
        pooled_ate = {k: float(np.mean([ev[k][0][f"{c}/ate"].mean() for c in RULE_COLS if f"{c}/ate" in ev[k][0]])) for k in vs}
        changes = []
        if verdict.get(("V1", "V0"), (None, False))[1]:
            changes.append("soft")
        changes += [lab for k, lab in (("V2", "sky"), ("V3", "memory"), ("V4", "wide motions")) if verdict.get((k, "V1"), (None, False))[1]]
        w(f"- Variants passing against V0: {', '.join(cand) if cand else 'none'}.")
        w(f"- Changes passing their incremental test: {', '.join(changes) if changes else 'none'}.")
        if cand:
            best = min(cand, key=lambda k: pooled_ate[k])
            w(f"- Best single candidate by pooled dev ATE: **{best}** ({pooled_ate[best]:.3f}).")
        if len(changes) >= 2:
            w(f"- Rule: ≥ 2 changes pass → train V5 = {' + '.join(changes)} and test it against {best}.")
            if "V5" in ev and best:
                per, pooled, ok = contrast("V5", best)
                w(f"- V5 − {best}: pooled {fmt(*pooled)} → {'**V5 selected**' if ok else f'**{best} stays selected**'}.")
        w("")

        # ---- secondary
        w("## Secondary (descriptive, no rule)\n")
        w("### S2: the true goal pose is scored above a perturbed pose (operational scorer)\n")
        w("| World model | " + " | ".join(f"{ds} along / cross / yaw" for ds in zs) + " |")
        w("|---|" + "---|" * len(zs))
        for k in order:
            a = ev[k][0]
            cells = []
            for ds, z in zs.items():
                tv = true_vs(a[f"{ds}/rank_op"], z["dist_goal"])
                cells.append(" / ".join(f"{_cluster_boot(*tv[f], z['traj'])[0]:.2f}" for f in ("along", "cross", "yaw")))
            w(f"| {k} | " + " | ".join(cells) + " |")
        w("")
        w("### S1: cosine distance to the true future features at the true pose (dev-trajectory pairs, 2/4/8/16 steps)\n")
        w("| World model | " + " | ".join(f"{ds} covered / uncovered / all" for ds in zs) + " |")
        w("|---|" + "---|" * len(zs))
        if order:
            j = ev[order[0]][1]
            w("| copy current frame | " + " | ".join(f"— / — / {j[f'{ds}/S1']['copy_all']:.3f}" for ds in zs if f"{ds}/S1" in j) + " |")
        for k in order:
            j = ev[k][1]
            w(f"| {k} | " + " | ".join(f"{j[f'{ds}/S1']['cov']:.3f} / {j[f'{ds}/S1']['unc']:.3f} / {j[f'{ds}/S1']['all']:.3f}" for ds in zs if f"{ds}/S1" in j) + " |")
        w("")
        w("Mean cosine distance at the true dev goal pose (8 steps, non-ego cells): " + "; ".join(
            f"{k}: " + ", ".join(f"{ds} {ev[k][0][f'{ds}/err_goal'].mean():.3f}" for ds in zs) for k in order) + ".\n")
    (OUT / "WMPRED_RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "cache", "selfcheck", "eval", "report"])
    ap.add_argument("ds", nargs="*", default=DSETS)
    ap.add_argument("--name"); ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n", type=int, default=None, help="first n items (smoke test)")
    ap.add_argument("--no-s1", action="store_true")
    a = ap.parse_args()
    if a.cmd == "split":
        split()
    elif a.cmd == "cache":
        enc = None
        for ds in a.ds:
            enc = cache(ds, enc=enc, n_items=a.n)
    elif a.cmd == "selfcheck":
        selfcheck()
    elif a.cmd == "eval":
        eval_variant(a.name, a.ckpt, n_items=a.n, s1=not a.no_s1, dsets=a.ds)
    else:
        report()


if __name__ == "__main__":
    main()
