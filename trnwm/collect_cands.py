"""Store all 64 prior paths, prior logits and world-model scores (prior seeds 0-2): python -m trnwm.collect_cands DS... -> runs/v28/cand_<set>_<ds>.npz"""
import sys

import numpy as np
import torch

from .config import RUNS
from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
from .goal import expert2_scores
from .length_net import SETS
from .planner import path_yaw_end


def score(prior, residual, ctx):
    lg, mu, _ = prior(*ctx["prior_in"]); mu = mu.float(); e = torch.cat([mu[:, :, -1], path_yaw_end(mu)[..., None]], -1)
    s = torch.cat([expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], e[:, i:i + 16], residual) for i in range(0, 64, 16)], 1)
    return mu.cpu().numpy(), lg.float().cpu().numpy(), s.float().cpu().numpy()


if __name__ == "__main__":
    (RUNS / "v28").mkdir(exist_ok=True)
    for st in ("v20", "v22", "slow"):
        for ds in sys.argv[1:]:
            p = RUNS / SETS[st] / f"{ds}.npz"
            if not p.exists(): continue
            ix = Index(ds); z = dict(np.load(p)); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]; sp = speeds(ds, z, "NEW"); o = {}
            for k in range(3):
                w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda")
                with torch.no_grad(): r = run_cfg(ds, z, load_calib(ds), w, pr, score, sp, ix.train_fit_speed())[2]
                for i, n in enumerate(("mu", "lg", "sc")): o[f"{n}{k}"] = np.concatenate([a[i] for a in r])
            np.savez(RUNS / "v28" / f"cand_{st}_{ds}.npz", **o); print(ds, st, len(o["mu0"]), flush=True)
