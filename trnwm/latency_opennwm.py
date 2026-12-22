"""Per-decision latency of OpenNWM's released planner (stage-2 checkpoint, opennwm-nav15-stage2-joint100k), calling its
OWN WM_Planning_Evaluator.generate_actions on real frames. Only the dataset loaders are skipped: the evaluator object is
built with the same attributes as its __init__ (VAE, CDiT, DDPM, LPIPS cost, plan_config.yaml defaults: 80 candidates,
3 repeats, top-5, 1 CEM round, 8 rollout steps, 250 DDPM steps). No accuracy is computed.

PYTHONPATH=envs/opennwm_pkgs python -m trnwm.latency_opennwm --n 2 --out runs/v9/latency_opennwm.json
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time

NWM = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/OpenNWM/nwm")
CK = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/checkpoints/opennwm")
os.environ.setdefault("NWM_VAE_PATH", (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/checkpoints/sd-vae-ft-ema"))
sys.path.insert(0, NWM)

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
from omegaconf import OmegaConf                       # noqa: E402
from PIL import Image                                 # noqa: E402

import hydra_utils                                    # noqa: E402,F401  (registers the "divide" resolver)
import planning_eval as PE                            # noqa: E402
from hydra_utils import merge_configs                 # noqa: E402
from train_utils import setup_diffusion, setup_model, setup_tokenizer  # noqa: E402

DATA = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/robot_nwm")
ITEMS = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/v4/items")


def gpu():
    return subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def build(dev):
    exp = OmegaConf.load(f"{CK}/configs/opennwm-nav15-stage2.yaml")
    plan = OmegaConf.load(f"{NWM}/conf/plan_config.yaml")
    plan = OmegaConf.create({k: v for k, v in OmegaConf.to_container(plan).items() if k not in ("defaults", "hydra")})
    cfg = merge_configs(exp, plan)                    # as WM_Planning_Evaluator.__init__: experiment config + planning config
    cfg.save_preds = False; cfg.plot = False
    ev = PE.WM_Planning_Evaluator.__new__(PE.WM_Planning_Evaluator)
    ev.config = cfg; ev.device = dev; ev.logger = logging.getLogger("opennwm")
    ev.vae = setup_tokenizer(cfg, dev).eval()
    ev.model = setup_model(cfg, dev)
    ck = torch.load(f"{CK}/opennwm-nav15-stage2-joint100k.pth.tar", map_location="cpu", weights_only=False)
    print("load ema:", ev.model.load_state_dict(ck["ema"], strict=True), flush=True)
    ev.model.eval().to(dev)
    ev.diffusion = setup_diffusion(cfg, for_eval=True, device=dev)
    ev.latent_size = cfg.model.generator.input_size
    ev.num_cond = cfg.eval_context_size
    ev.mode = "cem"
    ev.num_samples, ev.topk, ev.opt_steps, ev.num_repeat_eval = cfg.num_samples, cfg.topk, cfg.opt_steps, cfg.num_repeat_eval
    ev.action_dim = 3
    ev.unnormalize_fn = PE.get_unnormalize(cfg.dataset.mean, cfg.dataset.std)
    ev.cost_fn = cfg.cost_fn
    ev.lpips = PE.lpips.LPIPS(net="alex").to(dev)
    ev.lpips_normalize = PE.get_normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ev.compute_cost_with_recon = cfg.compute_cost_with_recon
    ev.action_stats = {k: torch.tensor(cfg.dataset.action_stats[k]) for k in cfg.dataset.action_stats}
    ev.motion_condition_enabled = bool(cfg.get("motion_condition", {}).get("enabled", False))
    n_par = sum(p.numel() for p in ev.model.parameters()) / 1e6
    return ev, cfg, n_par


def frames(ds, n, t, size, mean, std):
    def im(tt):
        x = np.asarray(Image.open(f"{DATA}/{ds}/{n}/{tt}.jpg").convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
        x = torch.from_numpy(x).permute(2, 0, 1)
        return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]
    obs = torch.stack([im(tt) for tt in range(t - 3, t + 1)])[None]          # (1, 4, 3, H, W)
    goal = im(t + 8)[None, None]                                                # (1, 1, 3, H, W)
    return obs, goal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="recon")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = {"gpu_before": gpu(), "loadavg_before": os.getloadavg()}
    ev, cfg, n_par = build(dev)
    out.update(params_M=n_par, num_samples=cfg.num_samples, num_repeat_eval=cfg.num_repeat_eval, topk=cfg.topk,
               opt_steps=cfg.opt_steps, rollout_steps=cfg.trajectory_eval_len_traj_pred,
               ddpm_steps=cfg.model.diffusion.eval_timestep_respacing, cost=cfg.cost_fn, image_size=cfg.dataset.image_size)
    print({k: v for k, v in out.items() if k not in ("gpu_before",)}, flush=True)
    items = json.load(open(f"{ITEMS}/{a.ds}.json"))["items"][: a.n]
    times = []
    tmp = "/tmp/claude-1002/-mnt-data1-latent-nav/d0d58c6e-1d45-4a8c-ae75-191b08b3b448/scratchpad/opennwm_plan"
    for k, (n, t) in enumerate(items):
        obs, goal = frames(a.ds, n, t, cfg.dataset.image_size, list(cfg.dataset.mean), list(cfg.dataset.std))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            ev.generate_actions(tmp, a.ds, torch.tensor([[k]]), obs, goal, torch.zeros(1, 8, 3), 8)
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        print(f"decision {k}: {times[-1]:.1f} s", flush=True)
    out["seconds_per_decision"] = times
    out["gpu_after"] = gpu()
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
