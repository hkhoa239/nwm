"""Parameters every compared method needs to plan, frozen networks included -> runs/params.json (run with the ~/venvs/nwm python, CPU; no download)."""
import json
import sys
from pathlib import Path

import torch

R = Path(__file__).resolve().parents[1]; C = R / "data" / "checkpoints"


def main():
    from diffusers.models import AutoencoderKL
    from lpips import LPIPS
    from safetensors import safe_open
    from .latency_policies import load
    n = lambda m: sum(p.numel() for p in m.parameters()); o = {}
    for k in ("gnm", "nomad", "vint"): o[k] = n(load(k)[0])
    for k, f in (("nwm_model", "nwm/cdit_xl_100000.pth.tar"), ("raenwm_model", "raenwm/raenwm_b.pth.tar")):
        import argparse
        torch.serialization.add_safe_globals([argparse.Namespace]); d = torch.load(C / f, map_location="cpu", weights_only=True, mmap=True); s = d["ema"]; o[k] = sum(v.numel() for v in s.values() if v.is_floating_point()); o[k + " fixed embeddings"] = {q: list(v.shape) for q, v in s.items() if "pos_embed" in q or "freqs" in q or q.endswith(".W")}
    with safe_open(C / "rae/dinov2-with-registers-base/model.safetensors", "pt") as f: o["dinov2_base"] = sum(torch.Size(f.get_slice(k).get_shape()).numel() for k in f.keys())
    with torch.device("meta"):                                                              # architecture of stabilityai/sd-vae-ft-ema (its published config)
        v = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[128, 256, 512, 512], layers_per_block=2, act_fn="silu", latent_channels=4, norm_num_groups=32, sample_size=256)
    o["sd_vae"] = n(v); o["lpips_alex"] = n(LPIPS(net="alex", pretrained=False, pnet_rand=True, verbose=False)); print(json.dumps(o, indent=1)); json.dump(o, open(R / "runs" / "params.json", "w"), indent=1)


if __name__ == "__main__": main()
