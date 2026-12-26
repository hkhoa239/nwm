"""RAE-NWM's released checkpoint in its own planner on the paper's 500 test items (proposal/raenwm_v30.md).

The authors' WM_Planning_Evaluator.generate_actions is called unchanged (120 candidates, curve sampler, top 3, one round, DINO score).
Settings: number of Euler evaluations per prediction (released: 49) and the rollout stride (released: 1, eight predictions per candidate).
Only work that cannot change the plan is skipped: the context, identical for all candidates, is encoded once; the preview of the final plan is not rendered.
One item at a time, seeded per item (same candidates under every setting), one file per item: resumable.

~/venvs/nwm/bin/python -m trnwm.raenwm_v30 pilot  DS N SETTING...   # NWM's 100 items, first N; SETTING = nfe x stride, e.g. 4x1 49x1
~/venvs/nwm/bin/python -m trnwm.raenwm_v30 {nwm100|new500} DS SETTING [seed]
~/venvs/nwm/bin/python -m trnwm.raenwm_v30 report                  # CPU; complete runs only -> runs/raenwm_v30/results.json
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from .config import CKPT, RUNS
from .eval_items import Index
from .eval_raenwm import MAT_SP, SRC, workdir

OUT = RUNS / "raenwm_v30"; N = int(os.environ.get("RAE_N", 120)); CHUNK = int(os.environ.get("RAE_CHUNK", 40))


class Runner:
    noise = None

    def __init__(self, ds, items):
        w = workdir(ds, items); os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", HF_HUB_OFFLINE="1"); os.chdir(w); sys.path.insert(0, str(SRC))
        torch.serialization.add_safe_globals([argparse.Namespace]); load = torch.load; torch.load = lambda *x, **k: load(*x, **{**k, "weights_only": True})     # downloaded files: tensors only
        import planning_eval as pe
        ck = str(CKPT / "raenwm" / "raenwm_b.pth.tar")
        ev = pe.WM_Planning_Evaluator(SimpleNamespace(exp="config/raenwm.yaml", ckp="", datasets=ds, output_dir=str(OUT / "logs"), save_preds=False, num_workers=0, batch_size=1, checkpoint_path=ck,
            subset_items=0, subset_seed=0, run_tag="r", num_samples=N, rollout_stride=1, topk=3, opt_steps=1, num_repeat_eval=1, prior_mix=0.0, backtrack_allow=0.0, prior_beta=0.8, traj_sampler="curve",
            plot=False, plot_topn=10, score_type="dino"))
        have = {k.replace("_orig_mod.", "") for k in load(ck, map_location="cpu", weights_only=True, mmap=True)["ema"]}; want = {k.replace("_orig_mod.", "") for k in ev.model_without_ddp.state_dict()}; assert have == want
        ev.rae.decoder.cpu(); ev.decode_latent_to_img = lambda lat, h, w: torch.zeros(len(lat), 3, 1, 1, device=lat.device)
        so = ev.sampler.sample_ode; ev.sampler.sample_ode = lambda **k: (lambda f: lambda *x, **q: [f(*x, **q)[-1].clone()])(so(**{**k, "num_steps": self.nfe + 1}))    # the authors hard-code 50 grid points
        enc = ev.rae.encode
        def encode(x):                                          # 120 copies of the same four context frames
            n = len(x) // 4
            return enc(x[:4]).repeat(n, 1, 1, 1) if n > 1 and torch.equal(x[:4], x[-4:]) else enc(x)
        ev.rae.encode = encode; ro = ev.autoregressive_rollout_latent
        def rollout(o, d, st, return_sequence=True):
            if len(o) == 1: return torch.zeros(1, ev.rae.latent_dim, ev.latent_size, ev.latent_size, device="cuda")                  # preview of the final plan; does not change it
            if self.noise is not None: torch.manual_seed(self.noise)                                                                # fidelity test: other flow noise, same candidates
            self.cand = d[..., :2].float().cpu().numpy(); return torch.cat([ro(o[i:i + CHUNK], d[i:i + CHUNK], st, return_sequence) for i in range(0, len(o), CHUNK)])
        ev.autoregressive_rollout_latent = rollout; dl = ev.dino_latent_loss
        def loss(p, g):
            l = dl(p, g)
            if len(l) > 1: self.loss = l.float().cpu().numpy()
            return l
        ev.dino_latent_loss = loss
        ev.model_without_ddp = getattr(ev.model_without_ddp, "_orig_mod", ev.model_without_ddp).requires_grad_(False); ev.model = None; ev.model_without_ddp = torch.compile(ev.model_without_ddp)
        import gc; gc.collect(); torch.cuda.empty_cache(); self.ev, self.ds, self.D = ev, ds, ev.datasets[ds].dataset; assert len(self.D) == len(items)

    def item(self, k, nfe, stride, seed=0):
        self.nfe = nfe; self.ev.args.rollout_stride = stride; torch.manual_seed(1000 * seed + k); np.random.seed(1000 * seed + k); t0 = time.time()
        idx, obs, goal, gt, _ = [x[None] for x in self.D[k]]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16): act, _ = self.ev.generate_actions(None, self.ds, idx, obs[:, -4:], goal, gt, 8)
        return act[0].float().cpu().numpy() * MAT_SP[self.ds], gt[0, :, :2].numpy() * MAT_SP[self.ds], time.time() - t0


def fidelity(ds, n):
    """Do few Euler steps rank the same candidates as the released 49? NWM's items (never the test items), 40 candidates, flow noise A or B. RAE_N=40."""
    z = np.load(RUNS / "v30_test" / f"nwm100_{ds}.npz"); nm = Index(ds).idx["names"]; R = Runner(ds, [(str(nm[int(i)]), int(t)) for i, t in zip(z["traj"], z["t"])]); f = OUT / f"fidelity_{ds}.jsonl"; f.parent.mkdir(exist_ok=True)
    for k in range(n):
        r = {"k": k}
        for tag, c, noise in (("4 A", (4, 1), 1), ("4 B", (4, 1), 2), ("49 B", (49, 1), 2), ("jump A", (4, 8), 1), ("jump B", (4, 8), 2)):
            R.noise = noise; xy, _, sec = R.item(k, *c); r[tag] = {"loss": R.loss.tolist(), "xy": xy.tolist(), "sec": sec}
        r["cand"] = R.cand.tolist(); r["gt"] = z["gt"][k].tolist(); open(f, "a").write(json.dumps(r) + "\n"); print(ds, k, {t: round(r[t]["sec"], 1) for t in r if isinstance(r[t], dict)}, flush=True)


def rule():
    """Pre-registered choice of the number of Euler evaluations from the fidelity test -> setting.txt"""
    from scipy.stats import spearmanr
    J = [json.loads(l) for l in open(OUT / "fidelity_recon.jsonl")]; assert len(J) == 12; c = lambda a, b: [float(spearmanr(j[a]["loss"], j[b]["loss"])[0]) for j in J]; gap = lambda a, b: [float(np.sqrt(((np.array(j[a]["xy"]) - np.array(j[b]["xy"])) ** 2).sum(-1).mean()) / .25) for j in J]
    r = {"rank correlation 4 vs 49, same noise": c("4 B", "49 B"), "rank correlation 4 vs 4, other noise": c("4 A", "4 B"), "rank correlation one jump, other noise": c("jump A", "jump B"), "plan distance 4 vs 49 (steps)": gap("4 B", "49 B"), "plan distance 4 vs 4 (steps)": gap("4 A", "4 B"),
         "ate": {t: [float(np.sqrt(((np.array(j[t]["xy"]) - np.array(j["gt"])) ** 2).sum(-1).mean()) / .25) for j in J] for t in ("4 A", "4 B", "49 B", "jump A", "jump B")}}
    a, b = np.mean(r["rank correlation 4 vs 49, same noise"]), np.mean(r["rank correlation 4 vs 4, other noise"]); s = "4x1" if a >= b else "9x1"; json.dump({**r, "setting": s}, open(OUT / "fidelity.json", "w"), indent=1); (OUT / "setting.txt").write_text(s)
    print("setting", s, {k: round(float(np.mean(v)), 3) for k, v in r.items() if k != "ate"}, {k: round(float(np.mean(v)), 3) for k, v in r["ate"].items()}, flush=True)


def report():
    from .fuse import length
    from .paper_extra import boot
    rng = np.random.default_rng(0); err = lambda p, g: np.sqrt(((p - g) ** 2).sum(-1).mean(-1)); R = {}; B = {}
    for which in ("nwm100", "new500"):
        for ds in ("recon", "scand"):
            z = np.load(RUNS / "v30_test" / f"{which}_{ds}.npz"); gt, u = z["gt"], MAT_SP[ds]; P = {"PolarNWM": list(z["v30"])}
            for tag, s in (("RAE-NWM", (OUT / "setting.txt").read_text()), ("RAE-NWM, one jump", "4x8")):
                Q = [OUT / which / f"{ds}_{s}_s0" / f"{k:03d}.npz" for k in range(len(gt))]
                if not all(f.exists() for f in Q): continue
                Q = [np.load(f) for f in Q]; assert all(q["traj"] == a and q["t"] == b for q, a, b in zip(Q, z["traj"], z["t"])); P[tag] = [np.stack([q["xy"] for q in Q])]
                C = np.cumsum(np.stack([q["cand"] for q in Q]) * 64, 2) * u; L = np.stack([q["loss"] for q in Q]); o = np.argsort(err(C, gt[:, None]), 1)[:, :3]      # same 120 candidates: no model, best possible
                if tag == "RAE-NWM": P["sampler mean"] = [C.mean(1)]; P["three random candidates"] = [C[:, 3 * j:3 * j + 3].mean(1) for j in range(20)]; P["three best candidates"] = [np.take_along_axis(C, o[..., None, None], 1).mean(1)]
            if "RAE-NWM" not in P: continue
            Lg = length(gt); E = {n: np.mean([err(p, gt) for p in v], 0) / u for n, v in P.items()}; S = {n: np.mean([err(p * (Lg / np.maximum(length(p), .02))[:, None, None], gt) for p in v], 0) / u for n, v in P.items()}
            r = R[f"{which} {ds}"] = {"n": len(gt), "ate": {n: float(e.mean()) for n, e in E.items()}, "ate, NWM units": {n: float(e.mean() * u / {"recon": .25, "scand": .38}[ds]) for n, e in E.items()}, "ate, true length": {n: float(e.mean()) for n, e in S.items()}}
            for a, b in (("PolarNWM", "RAE-NWM"), ("PolarNWM", "RAE-NWM, one jump"), ("RAE-NWM", "sampler mean")):
                for t, X in (("", E), (", true length", S)):
                    if b in X: d = X[a] - X[b]; bs = boot(d, z["traj"], rng); k = f"{a} - {b}{t}"; r[k] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]; B.setdefault((which, k), []).append((d.mean(), bs))
    for (which, k), v in B.items():
        if len(v) == 2: R.setdefault(f"{which} mean of 2", {})[k] = [float(np.mean([a for a, _ in v])), *np.percentile(np.mean([b for _, b in v], 0), [2.5, 97.5]).tolist()]
    json.dump(R, open(OUT / "results.json", "w"), indent=1)
    for d, r in R.items(): print(d, *[f"\n   {k}: " + (str({a: round(b, 3) for a, b in v.items()}) if isinstance(v, dict) else str(np.round(v, 3).tolist())) for k, v in r.items()])


def main():
    if sys.argv[1] in ("report", "rule"): return {"report": report, "rule": rule}[sys.argv[1]]()
    if sys.argv[1] == "fidelity": return fidelity(sys.argv[2], int(sys.argv[3]))
    mode, ds = sys.argv[1:3]; which = "new500" if mode == "new500" else "nwm100"; z = np.load(RUNS / "v30_test" / f"{which}_{ds}.npz"); nm = Index(ds).idx["names"]
    items = [(str(nm[int(i)]), int(t)) for i, t in zip(z["traj"], z["t"])]; parse = lambda s: tuple(int(v) for v in s.split("x")); err = lambda p, g: float(np.sqrt(((p - g) ** 2).sum(-1).mean()) / MAT_SP[ds])
    if mode == "pilot": todo = [(parse(s), 0, k) for k in range(int(sys.argv[3])) for s in sys.argv[4:]]
    else: s = sys.argv[3]; todo = [(parse(s), int(sys.argv[4]) if len(sys.argv) > 4 else 0, k) for k in range(len(items))]
    path = lambda c, sd, k: OUT / which / f"{ds}_{c[0]}x{c[1]}_s{sd}" / f"{k:03d}.npz"
    todo = [x for x in todo if not path(*x).exists()]; print(len(todo), "items to run", flush=True)
    if not todo: return
    R = Runner(ds, items); E = {}
    for c, sd, k in todo:
        xy, gt, sec = R.item(k, *c, sd); assert np.abs(gt - z["gt"][k]).max() < 1e-2 * MAT_SP[ds] * 4, ("path mismatch", k, np.abs(gt - z["gt"][k]).max()); f = path(c, sd, k); f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, xy=xy, loss=R.loss, cand=R.cand, sec=sec, traj=z["traj"][k], t=z["t"][k]); tmp.rename(f); E.setdefault(c, []).append(err(xy, z["gt"][k]))
        print(ds, c, k, f"ATE {E[c][-1]:.2f} mean {np.mean(E[c]):.3f} PolarNWM {np.mean([err(p, z['gt'][k]) for p in z['v30'][:, k]]):.2f} {sec:.1f}s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)


if __name__ == "__main__": main()
