"""Residual-model diagnostics on held-out test trajectories (H2): co-visible vs non-co-visible feature error.

python -m trnwm.diag_residual runs/residual/residual.pt runs/residual_soft/residual.pt
"""
import os
import json
import sys

import numpy as np
import torch

from .config import TRAIN_DATASETS
from .data import DSCache
from .residual import Residual
from .train_residual import validate


def main():
    caches = [DSCache(d, in_ram=False) for d in TRAIN_DATASETS]
    val_pairs = []
    for c in caches:
        P = []
        for i in np.where(c.idx["split"] == 1)[0]:
            L = c.traj_len(i)
            for t in range(0, L - 16, 4):
                for k in (2, 4, 8, 16):
                    if c.row(i, t) >= 0 and c.row(i, t + k) >= 0:
                        P.append((c.row(i, t), c.row(i, t + k), *c.rel_pose(i, t, t + k)))
        val_pairs.append(np.array(P, dtype=np.float64))
    out = {}
    for path in sys.argv[1:]:
        ck = torch.load(path, map_location="cuda")
        a = ck["args"]
        m = Residual(use_source=not a.get("no_source", False), action_embedding=a.get("action_embedding", False), soft=a.get("soft", False)).cuda()
        m.load_state_dict(ck["model"])
        out[path] = validate(m, caches, val_pairs, "cuda", n=4096)
        print(path, json.dumps({d: {k: round(v, 4) for k, v in r.items()} for d, r in out[path].items()}), flush=True)
    json.dump(out, open((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/diag_residual.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
