"""RAE-NWM's released checkpoint on NWM's items or the 500-item draw (proposal/raenwm_sacson77.md).

Calls the authors' WM_Planning_Evaluator.generate_actions unchanged with run_plan.sh's settings (CEM, 120 samples, top 3, 1 step,
1 repeat, 8 one-step rollouts, 50 Euler points, DINO score, curve sampler). One item at a time, seeded per item, saved per item: resumable.

python -m trnwm.eval_raenwm {nwm100|matnwm500} DATASET [--samples N --limit N --out NAME]     (~/venvs/nwm)
"""
import argparse
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .config import CKPT, DATA, METRIC_WAYPOINT_SPACING, ROOT, RUNS
from .eval_items import Index, metrics

SRC = Path(RUNS).parent / "external" / "raenwm"
S32 = {"matnwm500": RUNS / "iccv_test" / "per_item.json", "nwm100": RUNS / "nwm100_s32" / "per_item.json"}
MAT_SP = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}                       # equal to RAE-NWM's data_config.yaml


def workdir(ds, items):
    """The authors' code uses relative paths; give it a directory of links instead of editing it."""
    w = RUNS / "raenwm" / "work"; w.mkdir(parents=True, exist_ok=True)
    def link(a, b):
        b.parent.mkdir(parents=True, exist_ok=True)
        if not b.exists(): b.symlink_to(a)
    link(SRC / "config", w / "config"); 
    if not (w / "RAE").exists():                          # placeholder strings in the decoder config break transformers 5; rae.py overwrites these fields
        shutil.copytree(SRC / "RAE" / "configs", w / "RAE" / "configs"); c = w / "RAE" / "configs" / "decoder" / "ViTXL" / "config.json"
        j = json.load(open(c)); j.update({k: {"hidden_size": 768, "patch_size": 16, "image_size": 256}[k] for k, v in j.items() if isinstance(v, str) and "RELOAD" in v})
        json.dump(j, open(c, "w"))
    link(CKPT / "rae" / "models", w / "models")
    link(CKPT / "rae" / "dinov2-with-registers-base", w / "facebook" / "dinov2-with-registers-base"); link(DATA / ds, w / "data" / ds)
    s = w / "data_splits" / ds / "test"; s.mkdir(parents=True, exist_ok=True)
    (s / "traj_names.txt").write_text("\n".join(sorted({n for n, _ in items})))
    pickle.dump([(n, t, 8, 8) for n, t in items], open(s / "navigation_eval.pkl", "wb"))
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("which"); ap.add_argument("ds"); ap.add_argument("--samples", type=int, default=120)
    ap.add_argument("--chunk", type=int, default=40); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--out", default=None); a = ap.parse_args()
    r = json.load(open(S32[a.which]))["datasets"][a.ds]; ix = Index(a.ds); nm = ix.idx["names"]
    items = [(str(nm[i]), int(t)) for i, t in zip(r["traj"], r["t"])]
    out = RUNS / "raenwm" / f"{a.out or a.which + '_' + a.ds}.jsonl"; w = workdir(a.ds, items)
    done = {json.loads(l)["k"] for l in open(out)} if out.exists() else set()
    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", HF_HUB_OFFLINE="1"); os.chdir(w); sys.path.insert(0, str(SRC))
    torch.serialization.add_safe_globals([argparse.Namespace]); load = torch.load; torch.load = lambda *x, **k: load(*x, **{**k, "weights_only": True})      # downloaded files: tensors only
    import planning_eval as pe
    ev = pe.WM_Planning_Evaluator(SimpleNamespace(exp="config/raenwm.yaml", ckp="", datasets=a.ds, output_dir=str(RUNS / "raenwm" / "logs"), save_preds=False,
        num_workers=0, batch_size=1, checkpoint_path=str(CKPT / "raenwm" / "raenwm_b.pth.tar"), subset_items=0, subset_seed=0, run_tag="r",
        num_samples=a.samples, rollout_stride=1, topk=3, opt_steps=1, num_repeat_eval=1, prior_mix=0.0, backtrack_allow=0.0, prior_beta=0.8,
        traj_sampler="curve", plot=False, plot_topn=10, score_type="dino"))
    have = {k.replace("_orig_mod.", "") for k in load(str(CKPT / "raenwm" / "raenwm_b.pth.tar"), map_location="cpu", weights_only=True, mmap=True)["ema"]}
    want = {k.replace("_orig_mod.", "") for k in ev.model_without_ddp.state_dict()}
    print("weights missing", sorted(want - have)[:5], "unused", sorted(have - want)[:5], flush=True); assert not want - have   # authors load with strict=False
    # 12 GB GPU: candidates in chunks (same computation, noise drawn per chunk); the image decoder is not used by the DINO score
    ev.rae.decoder.cpu(); ev.decode_latent_to_img = lambda lat, h, w: torch.zeros(len(lat), 3, 1, 1, device=lat.device)
    so = ev.sampler.sample_ode                                      # xs[-1] is a view that keeps all 50 solver states alive: copy it
    ev.sampler.sample_ode = lambda **k: (lambda f: lambda *x, **q: [f(*x, **q)[-1].clone()])(so(**k))
    ro = ev.autoregressive_rollout_latent
    ev.autoregressive_rollout_latent = lambda o, d, st, return_sequence=True: torch.cat([ro(o[i:i + a.chunk], d[i:i + a.chunk], st, return_sequence) for i in range(0, len(o), a.chunk)])
    ev.model_without_ddp = getattr(ev.model_without_ddp, "_orig_mod", ev.model_without_ddp).requires_grad_(False); ev.model = None   # one GPU: no DDP buffers
    eager = ev.model_without_ddp; comp = torch.compile(eager); ev.model_without_ddp = lambda x, *y, **q: (comp if len(x) == a.chunk else eager)(x, *y, **q)
    import gc; gc.collect(); torch.cuda.empty_cache(); print("GPU GB before planning", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
    D = ev.datasets[a.ds].dataset; assert len(D) == len(items); sp = METRIC_WAYPOINT_SPACING[a.ds]
    for k in range(len(items) if a.limit is None else a.limit):
        if k in done: continue
        torch.manual_seed(k); np.random.seed(k); t0 = time.time()
        idx, obs, goal, gt, _ = [x[None] for x in D[k]]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act, _ = ev.generate_actions(None, a.ds, idx, obs[:, -4:], goal, gt, 8)
        xy = act[0].float().cpu().numpy() * MAT_SP[a.ds]                                             # steps -> metres
        z = {"traj": [r["traj"][k]], "t": [r["t"][k]]}; e = metrics(a.ds, ix, z, xy[None], np.zeros(1))[0, 0]
        g = ix.local_path(int(r["traj"][k]), int(r["t"][k]), 8)[0]; assert np.abs(g / MAT_SP[a.ds] - gt[0, :, :2].numpy()).max() < 1e-2, "path mismatch"
        with open(out, "a") as f: f.write(json.dumps({"k": k, "ate_legacy": float(e), "ate_mat": float(e * sp / MAT_SP[a.ds]), "xy_m": xy.tolist(), "sec": time.time() - t0}) + "\n")
        print(k, items[k], f"ATE {e:.2f}, S-32 {r['legacy_ate']['S-32'][k]:.2f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
