"""Stage A selection diagnostics on validation items (proposal/next_hypotheses.md §5): T1, T3, T4, T5, T6, NC1, NC2.

T1  score spread in the top 64: std(lam2*s2/tau) vs std(beta*log pi) vs std(J/tau); lam2 sweep        (C1)
T3  endpoint error of the selected path split into along-track / cross-track                      (C3, R2)
T4  Spearman correlation of s2 with candidate endpoint error: all candidates vs top 64 of the pre-Expert-2 objective (C4)
T5  Expert 2 applied to every candidate instead of the top 64                                     (C2)
T6  across-candidate variance of the s2 contribution from co-visible vs non-co-visible cells      (C6)
NC1 Expert 2 against a goal image from another item;  NC2 random choice within the same top 64

Metric: path ATE (m) of the 8 waypoints vs the arc-length-resampled demonstrated path, as in tune_planner.
python -m trnwm.diag_selection --collision off|frame
"""
import argparse
import json

import numpy as np
import torch

from .config import RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .goal import expert2_scores
from .planner import plan
from .valset import build_ctx, val_indices

COLL = {"off": {"use_collision": False},
        "frame": {"use_collision": True, "ground": "frame", "z0": 0.3, "band_slope": 0.04},
        "global": {"use_collision": True}}


def boot(x, n=5000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def spearman_rows(a, b):
    """Row-wise Spearman correlation of (B,N) tensors."""
    ra = a.argsort(1).argsort(1).float(); rb = b.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True); rb = rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp(min=1e-9)


def path_ate(xy, gt):
    return (xy - gt).norm(dim=-1).pow(2).mean(-1).sqrt()


def decompose(end, gt_path):
    t = gt_path[:, -1] - gt_path[:, -2]; t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    d = end - gt_path[:, -1]
    along = (d * t).sum(-1); cross = d[:, 0] * (-t[:, 1]) + d[:, 1] * t[:, 0]
    return along, cross


@torch.no_grad()
def run_ds(ds, residual, prior, coll, n=200, dev="cuda", tau=0.1, beta=1.0):
    c = DSCache(ds, in_ram=False)
    z, _, va = val_indices(ds, n)
    base = dict({"use_prior": True, "beta": beta, "use_expert2": True, "use_residual": True, "lam_2": 1.0, "tau": tau}, **COLL[coll])
    variants = {"full": base, "no_expert2": dict(base, use_expert2=False)}
    for l2 in (3.0, 10.0, 30.0, 100.0):
        variants[f"lam2={l2:g}"] = dict(base, lam_2=l2)
    variants["expert2_all_candidates"] = dict(base, k2=100000)
    variants["expert2_all_candidates_lam2=10"] = dict(base, k2=100000, lam_2=10.0)
    acc = {k: [] for k in list(variants) + ["nc1_shuffled_goal", "nc2_random_top64", "oracle", "prior_only"]}
    T1, T3, T4, T6 = [], {"full": [], "nc2_random_top64": [], "oracle": []}, {"all": [], "top64": []}, []
    rng = torch.Generator(device=dev).manual_seed(1)
    for s in range(0, len(va), 25):
        idx = va[s:s + 25]
        ctx, gt = build_ctx(c, z, idx, dev)
        B = len(idx); ar = torch.arange(B, device=dev)
        outs = {}
        for k, cfg in variants.items():
            ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
            outs[k] = plan(ctx, cfg, prior=prior, residual=residual)
            acc[k].append(path_ate(outs[k]["xy"], gt["path"]).cpu().numpy())
        ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
        o_nc1 = plan(dict(ctx, feat_g=ctx["feat_g"].roll(1, 0)), base, prior=prior, residual=residual)
        acc["nc1_shuffled_goal"].append(path_ate(o_nc1["xy"], gt["path"]).cpu().numpy())
        f = outs["full"]; P = f["parts"]; cxy = f["cand_xy"]
        top = P["top"]
        j = torch.randint(0, top.shape[1], (B,), device=dev, generator=rng)
        rnd = top[ar, j]
        acc["nc2_random_top64"].append(path_ate(cxy[ar, rnd], gt["path"]).cpu().numpy())
        all_ate = path_ate(cxy, gt["path"][:, None])
        ob = all_ate.argmin(1)
        acc["oracle"].append(all_ate[ar, ob].cpu().numpy())
        logits, mu, _ = prior(*ctx["prior_in"])
        acc["prior_only"].append(path_ate(mu[ar, logits.argmax(1)], gt["path"]).cpu().numpy())
        # T1: spreads within the top 64 (per item)
        lp = P["logp"].gather(1, top); Jt = P["J"].gather(1, top)
        finite = Jt < 1e5
        for b in range(B):
            m = finite[b]
            if m.sum() >= 3:
                T1.append([float((P["s2"][b][m] / tau).std()), float((beta * lp[b][m]).std()), float((Jt[b][m] / tau).std())])
        # T3: along/cross decomposition
        for k, sel in (("full", f["xy"][:, -1]), ("nc2_random_top64", cxy[ar, rnd, -1]), ("oracle", cxy[ar, ob, -1])):
            a_, c_ = decompose(sel, gt["path"])
            T3[k].append(torch.stack([a_, c_], 1).cpu().numpy())
        # T4: Spearman(s2, -endpoint error) over all candidates and within top 64 of the pre-Expert-2 objective
        fa = outs["expert2_all_candidates"]; Pa = fa["parts"]
        order = Pa["top"]                                    # all candidates sorted by obj_pre (desc)
        end_err = (fa["cand_xy"][:, :, -1] - gt["path"][:, None, -1]).norm(dim=-1).gather(1, order)
        s2a = Pa["s2"]
        T4["all"].append(spearman_rows(s2a, -end_err).cpu().numpy())
        T4["top64"].append(spearman_rows(s2a[:, :64], -end_err[:, :64]).cpu().numpy())
        # T6: co-visible vs non-co-visible contributions for the top-64 endpoints of the full planner
        ends = torch.cat([cxy[:, :, -1, :], f["cand_yaw"][..., None]], -1).gather(1, top[..., None].expand(-1, -1, 3))
        _, cos, w, M = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends, residual, return_maps=True)
        W = w.sum((2, 3)).clamp(min=1e-6)
        cov = (cos * w * (M > 0.5)).sum((2, 3)) / W; unc = (cos * w * (M <= 0.5)).sum((2, 3)) / W
        T6.append(torch.stack([cov.var(1), unc.var(1)], 1).cpu().numpy())
    A = {k: np.concatenate(v) for k, v in acc.items()}
    full = A["full"]
    res = {"n": int(len(full)), "collision": coll,
           "ate_m": {k: boot(v) for k, v in A.items()},
           "vs_full": {k: boot(v - full) for k, v in A.items() if k != "full"}}
    t1 = np.array(T1)
    res["T1_spread_top64_median"] = {"expert2_s2_over_tau": float(np.median(t1[:, 0])), "beta_logpi": float(np.median(t1[:, 1])),
                                     "J_over_tau": float(np.median(t1[:, 2])),
                                     "ratio_expert2_to_logpi": float(np.median(t1[:, 0] / np.maximum(t1[:, 1], 1e-9)))}
    res["T3_rms_m"] = {}
    for k, v in T3.items():
        v = np.concatenate(v)
        ra, rc = float(np.sqrt((v[:, 0] ** 2).mean())), float(np.sqrt((v[:, 1] ** 2).mean()))
        res["T3_rms_m"][k] = {"along": ra, "cross": rc, "along_share_of_sq": ra ** 2 / max(ra ** 2 + rc ** 2, 1e-12),
                              "along_mean_bias": float(v[:, 0].mean())}
    res["T4_spearman_s2_vs_neg_endpoint_err"] = {k: boot(np.concatenate(v)) for k, v in T4.items()}
    t6 = np.concatenate(T6)
    res["T6_var_across_top64"] = {"covisible": float(t6[:, 0].mean()), "non_covisible": float(t6[:, 1].mean())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collision", default="off", choices=list(COLL))
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    residual, prior = load_models(str(RUNS / "v2" / "residual" / "residual.pt"), str(RUNS / "v2" / "prior" / "prior.pt"), "cuda")
    out = {}
    for ds in TRAIN_DATASETS:
        r = run_ds(ds, residual, prior, a.collision, n=a.n)
        out[ds] = r
        v = r["vs_full"]; t1 = r["T1_spread_top64_median"]; t3 = r["T3_rms_m"]["full"]; t4 = r["T4_spearman_s2_vs_neg_endpoint_err"]; t6 = r["T6_var_across_top64"]
        print(f"\n== {ds} [collision {a.collision}] n={r['n']}  full ATE {r['ate_m']['full'][0]:.3f} m  (oracle {r['ate_m']['oracle'][0]:.3f}, prior-only {r['ate_m']['prior_only'][0]:.3f})", flush=True)
        print("  vs full (m, 95% CI): " + "; ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for k, x in v.items()))
        print(f"  T1 top-64 spread: s2/tau {t1['expert2_s2_over_tau']:.3f}, beta*logpi {t1['beta_logpi']:.3f}, J/tau {t1['J_over_tau']:.3f}, ratio {t1['ratio_expert2_to_logpi']:.3f}")
        print(f"  T3 endpoint RMS: along {t3['along']:.3f} m, cross {t3['cross']:.3f} m, along share {t3['along_share_of_sq']:.2f}, along bias {t3['along_mean_bias']:+.3f} m")
        print(f"  T4 Spearman(s2, -err): all {t4['all'][0]:+.3f} [{t4['all'][1]:+.3f},{t4['all'][2]:+.3f}], top64 {t4['top64'][0]:+.3f} [{t4['top64'][1]:+.3f},{t4['top64'][2]:+.3f}]")
        print(f"  T6 variance across top 64: co-visible {t6['covisible']:.2e}, non-co-visible {t6['non_covisible']:.2e}", flush=True)
    json.dump(out, open(RUNS / "v2" / "stageA" / f"diag_selection_{a.collision}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
