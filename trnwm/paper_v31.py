"""Rows, paired contrasts and stored plans of the test on RAE-NWM's split, for the paper (descriptive; nothing is chosen here).

TRNWM_ROOT=$PWD/rae_root TRNWM_TRAIN_DS="recon scand sacson" python -m trnwm.paper_v31  -> rae_root/runs/v31/{paper.json,plans_<ds>.npz}
"""
import json

import numpy as np

from .config import METRIC_WAYPOINT_SPACING
from .fuse import bayes, length
from .paper_extra import summ
from .rae_split import DS3, MAT, OUT, UNIVERSAL, err, lik, pooled_lik, sized


def main():
    W = json.load(open(OUT / "weights.json")); P, T, seeds = {}, {}, {}
    for ds in DS3:
        z = np.load(OUT / f"test_{ds}.npz"); gt, u = z["gt"], METRIC_WAYPOINT_SPACING[ds]; w = tuple(W[ds]["weights"]); M, U = lik(ds), pooled_lik(); E = {}; keep = {"v30": [], "pick best of 32": []}; i = np.arange(len(gt)); tl = length(gt)
        add = lambda n, p: E.setdefault(n, []).append(err(p, gt))
        for k in range(3):
            mu, lg, s = z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"]; pm, av = bayes(mu, lg, s, 0), bayes(mu, lg, s, 80); full = sized(z, k, w, M, u); top = np.argsort(-lg, 1)[:, :32]; pick = mu[i, np.take_along_axis(top, np.take_along_axis(s, top, 1).argmax(1)[:, None], 1)[:, 0]]
            add("full", full); add("average", av); add("pick 32", pick); add("top 3", np.take_along_axis(mu, np.argsort(-s, 1)[:, :3][..., None, None], 1).mean(1)); add("universal", sized(z, k, UNIVERSAL, U, u)); add("universal, no world model", sized(z, k, UNIVERSAL, U, u, pm))
            add("no world model", sized(z, k, (w[0], 0, *w[2:]), M, u, pm)); add("prior top", mu[i, lg.argmax(1)]); add("prior mean", pm); add("average, true length", av * (tl / np.maximum(length(av), 1e-6))[:, None, None])
            E.setdefault("oracle 64", []).append(np.sqrt(((mu - gt[:, None]) ** 2).sum(-1).mean(-1)).min(1)); keep["v30"].append(full); keep["pick best of 32"].append(pick)
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); add("line", ln)
        P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = z["traj"]; seeds[ds] = {n: (np.mean(v, 1) / MAT[ds]).tolist() for n, v in E.items()}
        np.savez(OUT / f"plans_{ds}.npz", gt=gt, traj=z["traj"], t=z["t"], v_fit=z["v_fit"], mu0=z["mu0"], **{n: np.stack(v) for n, v in keep.items()})
    con = [("full", b) for b in ("average", "pick 32", "top 3", "no world model", "line")] + [("average", "pick 32"), ("average", "prior mean"), ("universal", "full"), ("universal", "pick 32"), ("universal", "universal, no world model")]
    R = summ(P, con, T, MAT, DS3); R["per_seed"] = seeds; R["weights"] = {d: W[d]["weights"] for d in DS3}
    A = json.load(open(OUT / "results.json")); B = json.load(open(OUT / "ablation.json"))["cues"]
    for j, ds in enumerate(DS3):                                                         # must equal the registered report and ablation
        for a, b in (("full", "PolarNWM"), ("universal", "PolarNWM, one configuration"), ("pick 32", "pick best of 32"), ("top 3", "mean of top 3"), ("line", "straight line"), ("prior mean", "prior average, no world model")): assert abs(R[ds]["ate"][a] - A[ds]["ate"][b]) < 1e-9, (ds, a)
        for a, b in (("no world model", "no world model"), ("average", "no distance step"), ("average, true length", "true length"), ("universal, no world model", "one configuration: no world model")): assert abs(R[ds]["ate"][a] - B[b]["ate"][j]) < 6e-4, (ds, a)
    json.dump(R, open(OUT / "paper.json", "w"), indent=1)
    for k in (*DS3, "pooled3"): print(k, {a: round(b, 3) for a, b in R[k]["ate"].items()}); print("    ", {a: np.round(b, 3).tolist() for a, b in R[k].items() if a != "ate"})
    print({d: np.std(seeds[d]["full"], ddof=1).round(4) for d in DS3})


if __name__ == "__main__": main()
