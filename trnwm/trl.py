"""TRL: transport-residual likelihood with posterior fusion over the learned path prior (validation stage of
proposal/wm_novel_mechanisms.md, M1-M3). Everything here uses validation data only (training-split trajectories).

M1  A proper Gaussian likelihood of the goal's (whitened) DINO features given an end pose xi and a depth scale s:
        log p(f_g | xi, s) = sum_u [ -1/2 ||f_g(u) - F_hat(u)||^2 / sigma^2(u) - C/2 log sigma^2(u) ]
    F_hat = v3's transport + residual render; sigma^2(u) from a small variance head trained by Gaussian NLL on the
    residual's own training pairs (frozen residual).
M2  Posterior over end poses by self-normalized importance sampling with the learned path prior as the proposal:
    S = 64 anchors x 4 samples; weights = likelihood^(1/T) x Expert-1 evidence (raw, calibrated std, no gate).
    Each sample carries its own depth scale log s ~ N(0, log(1.18)^2), so summing weights marginalizes the monocular
    scale (the Mellin integral of the proposal, done by Monte Carlo). One global temperature T, fitted on a separate
    calibration split by the log score of a kernel density of the weighted end poses (a proper scoring rule).
    Decision: the anchor with the largest posterior mass, and the weighted mean of its samples.
M3  Per item and axis (along-track x, lateral y, yaw): posterior vs prior variance of the end pose (information gain),
    credible-interval coverage, and the predicted-std vs actual-error relation.

python -m trnwm.trl train      # variance head, ~10 min
python -m trnwm.trl eval       # Q1-Q4 and controls -> runs/v11/TRL_VAL.md, runs/v11/trl_val.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry as G
from .config import GRID_H, GRID_W, METRIC_WAYPOINT_SPACING, RUNS, TRAIN_DATASETS
from .data import DSCache, train_pairs
from .eval_offline import load_models
from .goal_table import e1_evidence
from .planner import plan
from .speed_table import load_speed
from .train_residual import forward as res_forward, make_batch
from .valset import build_ctx, val_indices

V11 = RUNS / "v11"
SIG_LOGS = math.log(1.18)          # per-frame monocular depth-scale spread (Expert-1 v2 diagnosis, ~18 %)
N_ANCH_SAMPLES = 4
DEV = "cuda"


# ----------------------------------------------------------------------------- whitening and variance head
def feat_std(n=2000):
    f = V11 / "feat_std.npy"
    if f.exists():
        return torch.as_tensor(np.load(f), device=DEV)
    acc = []
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        rows = np.sort(np.random.default_rng(0).choice(len(c.feats), min(n, len(c.feats)), replace=False))
        x = np.asarray(c.feats[rows], dtype=np.float32)                       # (n,C,12,16)
        acc.append(x.transpose(1, 0, 2, 3).reshape(x.shape[1], -1))
    sd = np.concatenate(acc, 1).std(1).astype(np.float32)
    V11.mkdir(parents=True, exist_ok=True); np.save(f, sd)
    return torch.as_tensor(sd, device=DEV)


class VarHead(nn.Module):
    """Per-cell log sigma^2 of the whitened feature residual, from the residual's output, coverage, depth and ray."""

    def __init__(self, C=128, ray_ch=2):
        super().__init__()
        self.proj = nn.Conv2d(C, 16, 1)
        self.net = nn.Sequential(nn.Conv2d(16 + 2 + ray_ch, 32, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, F_hat, M, D_hat, ray):
        x = torch.cat([self.proj(F_hat.float()), M[:, None].float(), torch.log1p(D_hat.clamp(min=0))[:, None].float(), ray.float()], 1)
        return self.net(x)[:, 0].clamp(-6, 6)


def load_head():
    ck = torch.load(V11 / "varhead.pt", map_location=DEV)
    h = VarHead().to(DEV).eval(); h.load_state_dict(ck["model"])
    return h


def train(steps=3000, per=64, lr=1e-3):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, _ = load_models(tb["residual"], None, DEV)
    for p in residual.parameters():
        p.requires_grad_(False)
    sd = feat_std()
    caches = [DSCache(d, in_ram=False) for d in TRAIN_DATASETS]
    pairs = [train_pairs(c) for c in caches]
    head = VarHead().to(DEV)
    print(f"[trl] variance head params {sum(p.numel() for p in head.parameters())}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.time(); log = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True); tot = 0.0
        for c, P in zip(caches, pairs):
            b = make_batch(c, P, rng.integers(0, len(P), per), DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                F_hat, D_hat, ft, _, M, _, _ = res_forward(residual, c, b, DEV)
            B = F_hat.shape[0]
            K = c.K[None].expand(B, -1).to(DEV)
            ray = G.ray_embedding(K, GRID_H, GRID_W, DEV)
            r2 = (((ft.float() - F_hat.float()) / sd[None, :, None, None]) ** 2).sum(1)
            logv = head(F_hat, M, D_hat, ray)
            keep = (~c.static12).to(DEV).float()[None]
            C = F_hat.shape[1]
            nll = 0.5 * (r2 * torch.exp(-logv) + C * logv)
            loss = (nll * keep).sum() / (keep.sum() * B) / C
            (loss / len(caches)).backward(); tot += loss.item() / len(caches)
        opt.step()
        if step % 200 == 0:
            print(json.dumps({"step": step, "nll_per_channel": round(tot, 4), "it_s": round(step / (time.time() - t0), 2)}), flush=True)
            log.append(tot)
    V11.mkdir(parents=True, exist_ok=True)
    torch.save({"model": head.state_dict(), "steps": steps, "nll_curve": log}, V11 / "varhead.pt")
    print("[trl] saved", V11 / "varhead.pt", flush=True)


# ----------------------------------------------------------------------------- likelihood of sampled end poses
@torch.no_grad()
def loglik(fc, dc, cal, fg_list, ends, scales, residual, head, sd, chunk=1024):
    """fc (B,C,12,16), dc (B,48,64) metric depth, ends (B,S,3), scales (B,S); fg_list: goal feature tensors (B,C,12,16)
    to score against (e.g. true and shuffled goals). Returns per goal: dict(var=(B,S), const=(B,S), cos=(B,S))."""
    B, S = ends.shape[:2]
    K, h, p = cal
    out = [{k: torch.empty(B, S, device=DEV) for k in ("var", "const", "cos")} for _ in fg_list]
    bi_all = torch.arange(B, device=DEV).repeat_interleave(S)
    e_all = ends.reshape(-1, 3); s_all = scales.reshape(-1)
    for a in range(0, B * S, chunk):
        sl = slice(a, min(a + chunk, B * S)); bi = bi_all[sl]
        dsc = dc[bi] * s_all[sl][:, None, None]
        Ft, M, Dt = G.transport(fc[bi], dsc, K[bi], h[bi], p[bi], e_all[sl], K[bi], h[bi], p[bi], (GRID_H, GRID_W))
        ray = G.ray_embedding(K[bi], GRID_H, GRID_W, DEV)
        Ds = F.adaptive_avg_pool2d(dsc[:, None], (GRID_H, GRID_W))[:, 0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            F_hat, D_hat, _ = residual(Ft, M, Dt, ray, fc[bi], Ds, ray)
        F_hat = F_hat.float(); C = F_hat.shape[1]
        logv = head(F_hat, M, D_hat.float(), ray)
        w = M + 0.3 * (1 - M)
        for j, fg in enumerate(fg_list):
            g = fg[bi].float()
            r2 = (((g - F_hat) / sd[None, :, None, None]) ** 2).sum(1)
            ll_var = (-0.5 * (r2 * torch.exp(-logv) + C * logv)).sum((1, 2))
            ll_const = (-0.5 * r2).sum((1, 2)) / C
            cos = (F.cosine_similarity(F_hat, g, dim=1) * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1e-6)
            ar = torch.arange(sl.start, sl.stop, device=DEV); rows, cols = ar // S, ar % S
            out[j]["var"][rows, cols] = ll_var; out[j]["const"][rows, cols] = ll_const; out[j]["cos"][rows, cols] = cos
    return out


def sample_prior(prior, prior_in, gen):
    """Stratified prior samples: every anchor x N_ANCH_SAMPLES (the first is the anchor mean). Returns paths (B,S,8,2),
    end poses (B,S,3), anchor id (S,), log prior importance weight (B,S)."""
    logits, mu, logsig = prior(*prior_in)
    B, M, T, _ = mu.shape
    eps = torch.randn(B, M, N_ANCH_SAMPLES, T, 2, device=DEV, generator=gen); eps[:, :, 0] = 0
    paths = (mu[:, :, None] + torch.exp(logsig)[:, :, None, None, None] * eps).reshape(B, M * N_ANCH_SAMPLES, T, 2)
    d = paths[:, :, -1] - paths[:, :, -2]
    ends = torch.cat([paths[:, :, -1], torch.atan2(d[..., 1], d[..., 0])[..., None]], -1)
    anch = torch.arange(M, device=DEV).repeat_interleave(N_ANCH_SAMPLES)
    lw = F.log_softmax(logits, -1)[:, anch] + math.log(M)          # prior / stratified proposal
    return paths, ends, anch, lw


def e1_logw(ends, em, es, ok):
    d = ends - em[:, None]
    d[..., 2] = torch.atan2(torch.sin(d[..., 2]), torch.cos(d[..., 2]))
    lw = (-0.5 * (d / es[:, None]) ** 2 - torch.log(es[:, None])).sum(-1)
    return torch.where(ok[:, None], lw, torch.zeros_like(lw))


def decide(paths, ends, anch, logw):
    """Anchor with the largest posterior mass; weighted mean of its samples (path, end yaw)."""
    w = torch.softmax(logw, -1)
    M = int(anch.max()) + 1
    mass = torch.zeros(w.shape[0], M, device=DEV).index_add_(1, anch, w)
    m = mass.argmax(1)
    sel = (anch[None] == m[:, None]).float() * w
    sel = sel / sel.sum(1, keepdim=True).clamp(min=1e-12)
    xy = (sel[..., None, None] * paths).sum(1)
    yaw = torch.atan2((sel * torch.sin(ends[..., 2])).sum(1), (sel * torch.cos(ends[..., 2])).sum(1))
    return xy, yaw


def kde_logscore(ends, logw, gt_end, hxy, hyaw=0.1):
    """log of a weighted Gaussian-kernel density of the end poses at the true end pose (proper scoring rule)."""
    lw = torch.log_softmax(logw, -1)
    d = ends - gt_end[:, None]
    d[..., 2] = torch.atan2(torch.sin(d[..., 2]), torch.cos(d[..., 2]))
    hs = torch.tensor([hxy, hxy, hyaw], device=DEV)
    k = (-0.5 * (d / hs) ** 2 - torch.log(hs) - 0.5 * math.log(2 * math.pi)).sum(-1)
    return torch.logsumexp(lw + k, -1)


def wquant(x, w, qs):
    o = torch.argsort(x, -1); xs = torch.gather(x, -1, o); ws = torch.gather(w, -1, o)
    cw = torch.cumsum(ws, -1)
    return [torch.gather(xs, -1, torch.searchsorted(cw, torch.full((x.shape[0], 1), q, device=DEV)).clamp(max=x.shape[-1] - 1))[:, 0] for q in qs]


# ----------------------------------------------------------------------------- validation evaluation
TEMPS = [2.0 ** k for k in range(-10, 17)]


@torch.no_grad()
def collect(n=400, chunk=40):
    """Per dataset: validation items split into calibration (first half) and evaluation (second half). For every item:
    prior samples, likelihoods (true and shuffled goals; with and without scale marginalization), v3 plans."""
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json")); cfg = tb["selected"]["cfg"]
    residual, prior = load_models(tb["residual"], tb["prior"], DEV)
    head = load_head(); sd = feat_std()
    data = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z, _, va = val_indices(ds, n)
        vh, vs, vok = load_speed(ds, "train", c.calib, key="vo_speed_v3")     # the v3 prior's speed inputs
        R = {k: [] for k in ("paths", "ends", "lw_prior", "e1", "ll", "ll_noscale", "ll_shuf", "gt_path", "gt_end",
                             "v3_xy", "v3_yaw", "v3noE2_xy", "v3noE2_yaw")}
        anch = None
        for s0 in range(0, len(va), chunk):
            idx = va[s0:s0 + chunk]
            ctx, gt = build_ctx(c, z, idx, DEV, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim)
            gen = torch.Generator(device=DEV).manual_seed(1000 + s0)
            paths, ends, anch, lw = sample_prior(prior, ctx["prior_in"], gen)
            B, S = ends.shape[:2]
            scales = torch.exp(SIG_LOGS * torch.randn(B, S, device=DEV, generator=gen))
            fg = ctx["feat_g"]; fg_shuf = torch.roll(fg, shifts=len(idx) // 2, dims=0)     # goal of another item
            r1 = loglik(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg, fg_shuf], ends, scales, residual, head, sd)
            r0 = loglik(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg], ends, torch.ones_like(scales), residual, head, sd)
            em, es, ok = e1_evidence(z["est"][idx], c.calib)
            T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
            for tag, cf in (("v3", cfg), ("v3noE2", dict(cfg, use_expert2=False))):
                ctx["gen"] = torch.Generator(device=DEV).manual_seed(0)
                o = plan(ctx, cf, prior=prior, residual=residual)
                R[f"{tag}_xy"].append(o["xy"]); R[f"{tag}_yaw"].append(o["yaw"])
            R["paths"].append(paths); R["ends"].append(ends); R["lw_prior"].append(lw)
            R["e1"].append(e1_logw(ends, T(em), T(es), torch.as_tensor(ok, device=DEV)))
            R["ll"].append(r1[0]); R["ll_shuf"].append(r1[1]); R["ll_noscale"].append(r0[0])
            R["gt_path"].append(gt["path"]); R["gt_end"].append(gt["goal"])
        cat = lambda v: torch.cat(v) if isinstance(v[0], torch.Tensor) else {k: torch.cat([x[k] for x in v]) for k in v[0]}
        data[ds] = {k: cat(v) for k, v in R.items()}; data[ds]["anch"] = anch
        print(f"[trl] {ds}: {len(va)} validation items collected", flush=True)
    return data


def variant_logw(d, name, Tm):
    lw = d["lw_prior"].clone()
    if name.startswith("prior"):
        pass
    else:
        key = {"trl": ("ll", "var"), "trl_const": ("ll", "const"), "trl_noscale": ("ll_noscale", "var"),
               "trl_cos": ("ll", "cos"), "trl_shuf": ("ll_shuf", "var")}[name.replace("_e1", "")]
        lw = lw + d[key[0]][key[1]] / Tm
    if name.endswith("_e1"):
        lw = lw + d["e1"]
    return lw


def metrics(ds, xy, yaw, gt_path, gt_end):
    sp = METRIC_WAYPOINT_SPACING[ds]
    rmse = (xy - gt_path).norm(dim=-1).pow(2).mean(-1).sqrt()
    dh = torch.rad2deg(torch.atan2(torch.sin(yaw - gt_end[:, 2]), torch.cos(yaw - gt_end[:, 2]))).abs()
    return {"ate_m": rmse, "ate_legacy": rmse / sp, "head_deg": dh}


def boot(d, n=5000):
    d = np.asarray(d, float); rng = np.random.default_rng(0); m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate():
    data = collect()
    names = ["prior_e1", "trl_e1", "trl_const_e1", "trl_noscale_e1", "trl_cos_e1", "prior", "trl", "trl_shuf"]
    halves = {ds: (slice(0, len(d["ends"]) // 2), slice(len(d["ends"]) // 2, None)) for ds, d in data.items()}
    hxy = {ds: 0.05 * float(d["gt_path"][:, -1].norm(dim=-1).median()) + 0.05 for ds, d in data.items()}
    sub = lambda d, sl: {k: (v[sl] if isinstance(v, torch.Tensor) and k != "anch" else ({kk: vv[sl] for kk, vv in v.items()} if isinstance(v, dict) else v)) for k, v in d.items()}
    # ---- one global temperature per variant, fitted on the calibration halves by the KDE log score
    temps = {}
    for nm in names:
        if nm.startswith("prior"):
            temps[nm] = None; continue
        best = None
        for Tm in TEMPS:
            sc = sum(float(kde_logscore(sub(d, halves[ds][0])["ends"], variant_logw(sub(d, halves[ds][0]), nm, Tm),
                                        sub(d, halves[ds][0])["gt_end"], hxy[ds]).mean()) for ds, d in data.items())
            if best is None or sc > best[0]:
                best = (sc, Tm)
        temps[nm] = best[1]
    print("[trl] fitted temperatures:", temps, flush=True)
    # ---- evaluation halves
    res = {"temperatures": temps, "per_dataset": {}}
    for ds, d0 in data.items():
        d = sub(d0, halves[ds][1]); out = {}
        for tag in ("v3", "v3noE2"):
            out[tag] = metrics(ds, d[f"{tag}_xy"], d[f"{tag}_yaw"], d["gt_path"], d["gt_end"])
        post = {}
        for nm in names:
            lw = variant_logw(d, nm, temps[nm]) if temps[nm] else variant_logw(d, nm, 1.0)
            xy, yaw = decide(d["paths"], d["ends"], d["anch"], lw)
            out[nm] = metrics(ds, xy, yaw, d["gt_path"], d["gt_end"]); post[nm] = lw
        # ---- calibration and information (full TRL with E1 and WM-only TRL)
        cal = {}
        for nm in ("trl_e1", "trl", "prior_e1", "prior"):
            w = torch.softmax(post[nm], -1); wp = torch.softmax(d["lw_prior"], -1)
            ax = {"along": d["ends"][..., 0], "lateral": d["ends"][..., 1], "yaw": d["ends"][..., 2]}
            gt = {"along": d["gt_end"][:, 0], "lateral": d["gt_end"][:, 1], "yaw": d["gt_end"][:, 2]}
            cc = {}
            for a, x in ax.items():
                q05, q25, q75, q95 = wquant(x, w, [0.05, 0.25, 0.75, 0.95])
                mean = (w * x).sum(1); std = ((w * (x - mean[:, None]) ** 2).sum(1)).sqrt()
                stdp = ((wp * (x - (wp * x).sum(1, keepdim=True)) ** 2).sum(1)).sqrt()
                err = (mean - gt[a]).abs()
                cc[a] = {"cov50": float(((gt[a] >= q25) & (gt[a] <= q75)).float().mean()), "cov90": float(((gt[a] >= q05) & (gt[a] <= q95)).float().mean()),
                         "spearman_std_err": spearman(std.cpu().numpy(), err.cpu().numpy()),
                         "log_info_gain": float(torch.log((stdp / std.clamp(min=1e-6)) ** 2).mean()),
                         "mean_std": float(std.mean()), "mean_abs_err": float(err.mean())}
            cal[nm] = cc
        res["per_dataset"][ds] = {"n_eval": int(len(d["ends"])), "metrics": {k: {m: v.cpu().numpy().tolist() for m, v in mm.items()} for k, mm in out.items()},
                                  "calibration": cal}
        print(f"[trl] {ds}: " + " | ".join(f"{k} {float(v['ate_legacy'].mean()):.3f}" for k, v in out.items()), flush=True)
    V11.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(V11 / "trl_val.json", "w"))
    report(res)


def report(res):
    DS = list(res["per_dataset"]); NAME = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDrive"}
    L = []; w = L.append
    M = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["ate_legacy"])
    H = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["head_deg"])
    ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    w("# TRL validation stage (proposal/wm_novel_mechanisms.md, Q1–Q4)\n")
    w("Generated by `python -m trnwm.trl eval`. **Validation data only** (held-out 10% of the training-trajectory hindsight "
      "tables, goal 8 steps ahead). Calibration half (first 200 per dataset) fits one global temperature per variant; all "
      f"numbers below are on the evaluation half (last 200). Temperatures: {res['temperatures']}. Legacy ATE in step units.\n")
    w("## Planning ATE (evaluation half)\n")
    rows = [("v3", "v3 (λ₂, gate; as selected)"), ("v3noE2", "v3 without Expert 2"), ("prior_e1", "posterior: prior + Expert 1 (world model off)"),
            ("trl_e1", "**TRL: prior + Expert 1 + world-model likelihood**"), ("trl_const_e1", "TRL with constant variance (no M1 head)"),
            ("trl_noscale_e1", "TRL without scale marginalization"), ("trl_cos_e1", "same posterior on the old cosine score"),
            ("prior", "posterior: prior only"), ("trl", "TRL world model only (no Expert 1)"), ("trl_shuf", "TRL world model only, shuffled goals")]
    w("| Variant | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    for k, lab in rows:
        w(f"| {lab} | " + " | ".join(f"{M(d, k).mean():.3f} ({H(d, k).mean():.1f}°)" for d in DS) + " |")
    w("\n(heading error in brackets)\n")
    w("## Q3: world-model contribution (paired, item bootstrap; positive = the world model helps)\n")
    w("| | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    w("| v3: (no Expert 2) − v3 | " + " | ".join(ci(boot(M(d, "v3noE2") - M(d, "v3"))) for d in DS) + " |")
    w("| TRL: (world model off) − TRL | " + " | ".join(ci(boot(M(d, "prior_e1") - M(d, "trl_e1"))) for d in DS) + " |")
    w("| TRL − v3 | " + " | ".join(ci(boot(M(d, "trl_e1") - M(d, "v3"))) for d in DS) + " |")
    w("| heading: (world model off) − TRL (°) | " + " | ".join(ci(boot(H(d, "prior_e1") - H(d, "trl_e1"))) for d in DS) + " |")
    w("\n## Q4: negative control (world model only; shuffled goal images)\n")
    w("| | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    w("| shuffled-goal TRL − prior only (should be ≈ 0) | " + " | ".join(ci(boot(M(d, "trl_shuf") - M(d, "prior"))) for d in DS) + " |")
    w("| true-goal TRL − prior only | " + " | ".join(ci(boot(M(d, "trl") - M(d, "prior"))) for d in DS) + " |")
    w("\n## Q1 and Q2: calibration and information per axis (end pose; TRL with Expert 1)\n")
    w("| Dataset | axis | 50% coverage | 90% coverage | Spearman(pred. std, |error|) | log information gain (prior→posterior) | mean std | mean |error| |")
    w("|---|---|---|---|---|---|---|---|")
    for d in DS:
        for a, c in res["per_dataset"][d]["calibration"]["trl_e1"].items():
            w(f"| {NAME[d]} | {a} | {c['cov50']:.2f} | {c['cov90']:.2f} | {c['spearman_std_err']:+.2f} | {c['log_info_gain']:+.2f} | {c['mean_std']:.3f} | {c['mean_abs_err']:.3f} |")
    w("\nWorld-model-only information gain (TRL without Expert 1), log variance ratio per axis: " + "; ".join(
        f"{NAME[d]} " + ", ".join(f"{a} {c['log_info_gain']:+.2f}" for a, c in res["per_dataset"][d]["calibration"]["trl"].items()) for d in DS) + ".\n")
    (V11 / "TRL_VAL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "eval"]); ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    train(a.steps) if a.cmd == "train" else evaluate()
