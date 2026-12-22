"""Per-decision latency of GNM, ViNT and NoMaD (released checkpoints) at batch size 1, as their deployment loop runs them
(external/visualnav-transformer/deployment/src/navigate.py), with ONE goal image (image-goal navigation, no topological
map; navigate.py's default would score a window of up to 9 map nodes). NoMaD: deployment defaults, 8 samples x 10
DDPM steps. Same development frames as trnwm.latency (runs/v4/items/). No accuracy is computed.

PYTHONPATH=envs/vnt_pkgs:external/diffusion_policy:external/visualnav-transformer/train \
  python -m trnwm.latency_policies --out runs/v9/latency_policies.json
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from vint_train.models.gnm.gnm import GNM
from vint_train.models.nomad.nomad import DenseNetwork, NoMaD
from vint_train.models.nomad.nomad_vint import NoMaD_ViNT, replace_bn_with_gn
from vint_train.models.vint.vint import ViNT

from .config import DATA, RUNS

VNT = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/visualnav-transformer")
CK = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/checkpoints/gnm_vint_nomad")
TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def transform_images(pil_imgs, size):
    """As deployment/src/utils.transform_images (center_crop=False): resize, normalize, concatenate on channels."""
    return torch.cat([TF(im.resize(size))[None] for im in pil_imgs], 1)


def load(name):
    cfg = yaml.safe_load(open(f"{VNT}/train/config/{name}.yaml"))
    if name == "gnm":
        m = GNM(cfg["context_size"], cfg["len_traj_pred"], cfg["learn_angle"], cfg["obs_encoding_size"], cfg["goal_encoding_size"])
    elif name == "vint":
        m = ViNT(context_size=cfg["context_size"], len_traj_pred=cfg["len_traj_pred"], learn_angle=cfg["learn_angle"],
                 obs_encoder=cfg["obs_encoder"], obs_encoding_size=cfg["obs_encoding_size"], late_fusion=cfg["late_fusion"],
                 mha_num_attention_heads=cfg["mha_num_attention_heads"], mha_num_attention_layers=cfg["mha_num_attention_layers"],
                 mha_ff_dim_factor=cfg["mha_ff_dim_factor"])
    else:
        enc = replace_bn_with_gn(NoMaD_ViNT(obs_encoding_size=cfg["encoding_size"], context_size=cfg["context_size"],
                                            mha_num_attention_heads=cfg["mha_num_attention_heads"],
                                            mha_num_attention_layers=cfg["mha_num_attention_layers"], mha_ff_dim_factor=cfg["mha_ff_dim_factor"]))
        m = NoMaD(vision_encoder=enc, noise_pred_net=ConditionalUnet1D(input_dim=2, global_cond_dim=cfg["encoding_size"],
                  down_dims=cfg["down_dims"], cond_predict_scale=cfg["cond_predict_scale"]),
                  dist_pred_net=DenseNetwork(embedding_dim=cfg["encoding_size"]))
    ck = torch.load(f"{CK}/{name}.pth", map_location="cpu", weights_only=False)
    if name == "nomad":
        missing = m.load_state_dict(ck, strict=False)
    else:
        sd = ck["model"]
        sd = sd.module.state_dict() if hasattr(sd, "module") else (sd.state_dict() if hasattr(sd, "state_dict") else sd)
        missing = m.load_state_dict(sd, strict=False)
    return m.cuda().eval(), cfg, missing


@torch.no_grad()
def decide(name, m, cfg, ctx_imgs, goal_img, sched, num_samples=8):
    """One deployment step. Returns elapsed (preprocess_s, model_s)."""
    sync = torch.cuda.synchronize
    t0 = time.perf_counter()
    size = tuple(cfg["image_size"])
    obs = transform_images(ctx_imgs, size).cuda()
    goal = transform_images([goal_img], size).cuda()
    sync(); t1 = time.perf_counter()
    if name == "nomad":
        mask = torch.zeros(1).long().cuda()
        cond = m("vision_encoder", obs_img=obs, goal_img=goal, input_goal_mask=mask)
        m("dist_pred_net", obsgoal_cond=cond)
        cond = cond.repeat(num_samples, 1)
        a = torch.randn((num_samples, cfg["len_traj_pred"], 2), device="cuda")
        sched.set_timesteps(cfg["num_diffusion_iters"])
        for k in sched.timesteps[:]:
            eps = m("noise_pred_net", sample=a, timestep=k, global_cond=cond)
            a = sched.step(model_output=eps, timestep=k, sample=a).prev_sample
        a.cpu()
    else:
        dist, wp = m(obs, goal)
        wp.cpu()
    sync(); t2 = time.perf_counter()
    return t1 - t0, t2 - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["recon", "scand"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    out = {"gpu_before": gpu, "loadavg_before": os.getloadavg(), "models": {}}
    for name in ("gnm", "vint", "nomad"):
        m, cfg, missing = load(name)
        sched = DDPMScheduler(num_train_timesteps=cfg.get("num_diffusion_iters", 10), beta_schedule="squaredcos_cap_v2",
                              clip_sample=True, prediction_type="epsilon") if name == "nomad" else None
        params = sum(p.numel() for p in m.parameters()) / 1e6
        res = {"params_M": params, "missing_keys": len(missing.missing_keys), "unexpected_keys": len(missing.unexpected_keys),
               "context_size": cfg["context_size"], "image_size": cfg["image_size"], "datasets": {}}
        for ds in a.ds:
            items = json.load(open(RUNS / "v4" / "items" / f"{ds}.json"))["items"][: a.n + a.warm]
            pre, mod = [], []
            for j, (n, t) in enumerate(items):
                ctx = [Image.open(DATA / ds / n / f"{max(tt, 0)}.jpg").convert("RGB") for tt in range(t - cfg["context_size"], t + 1)]   # early items: repeat frame 0 (timing only)
                goal = Image.open(DATA / ds / n / f"{t + 8}.jpg").convert("RGB")
                p_, m_ = decide(name, m, cfg, ctx, goal, sched)
                if j >= a.warm:
                    pre.append(p_); mod.append(m_)
            tot = np.array(pre) + np.array(mod)
            res["datasets"][ds] = {"n": len(tot), "preprocess_ms": 1000 * float(np.median(pre)), "model_ms": 1000 * float(np.median(mod)),
                                   "total_median_ms": 1000 * float(np.median(tot)), "total_p90_ms": 1000 * float(np.percentile(tot, 90))}
            print(name, ds, {k: round(v, 1) if isinstance(v, float) else v for k, v in res["datasets"][ds].items()},
                  f"params {params:.2f}M missing {res['missing_keys']} unexpected {res['unexpected_keys']}", flush=True)
        out["models"][name] = res
        del m; torch.cuda.empty_cache()
    out["gpu_after"] = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out, "| GPU before:", gpu, flush=True)


if __name__ == "__main__":
    main()
