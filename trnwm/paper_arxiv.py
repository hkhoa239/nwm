"""Generate every number and table of the arXiv draft (docs/arxiv/) from result files and checkpoints; nothing is typed by hand.

Writes docs/arxiv/generated/: numbers.tex (one \\N... macro per number in the prose), tab_*.tex and provenance.json (source
of every macro and table). Values published by other papers are transcribed in the PUB_* blocks below with their source
table (checked against the PDFs in papers/ on 2026-12-22); an author must re-check them before submission.

Units and baselines (user decisions 2026-12-22): Table 1 copies MatNWM's Table 2 (arXiv 2611.36153) and cites MatNWM.
All ATE values are therefore in MatNWM's step units (distance / spacing: RECON 0.25, SACSoN 0.255, SCAND 0.36,
TartanDrive 0.72, GO Stanford 0.12 m). Our result files store the legacy ATE in NWM's units (SCAND 0.38 m); LEG converts
them (factor 0.38 / 0.36 on SCAND, 1 elsewhere). The dev sampler harness already reports in these units. The dev table
shows SACSoN with the sampler's default speed.

Main method since 2026-12-24: v30 (trnwm/final_v30.py, proposal/test500_v30.md), evaluated once on a fresh 500-item draw. Sources:
  runs/v30_test/paper.json     test rows and paired contrasts (trnwm.paper_extra; the v30 rows equal runs/v30_test/new500.json)
  runs/v30/dev_select.json     how to use the world-model score, development sets A and B
  runs/v30_test/qual_stats.json  how representative the qualitative figures are (trnwm.fig_qualitative_v30 stats)

Since 2026-12-25 the test rows of RECON, SACSoN and SCAND come from RAE-NWM's split (models retrained, proposal/rae_split_v31.md):
  rae_root/runs/v31/paper.json      rows and contrasts (trnwm.paper_v31; equal to results.json and ablation.json)
  rae_root/runs/v31/ablation.json   cue ablation, results by turning and speed (trnwm.ablate_v31)
The development analyses, GO Stanford, closed loop, use the earlier models (runs/).

CPU only:  cd trnwm && CUDA_VISIBLE_DEVICES= ~/venvs/trnwm/bin/python -m trnwm.paper_arxiv
"""
import os
import json
import re
from pathlib import Path

import numpy as np
import torch

from .config import CACHE, CKPT, RUNS
from .eval_simple import boot_draws
from .wmdev import _cluster_boot, pair_acc

OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/docs/arxiv/generated"))
V31 = RUNS.parent / "rae_root" / "runs" / "v31"; VSRC = "rae_root/runs/v31/paper.json"; ASRC = "rae_root/runs/v31/ablation.json"
DSP = ("recon", "sacson", "scand")                                 # datasets reported in the paper, column order (TartanDrive left out by the authors, 2026-12-24)
NM = {"recon": "Recon", "scand": "Scand", "sacson": "Sacson", "tartan": "Tartan", "go_stanford": "Go"}
SP_NWM = {"recon": 0.25, "sacson": 0.255, "scand": 0.38, "tartan": 0.72, "go_stanford": 0.12}   # legacy ATE units
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36, "tartan": 0.72, "go_stanford": 0.12}   # MatNWM / RAE-NWM units
LEG = {ds: SP_NWM[ds] / SP_MAT[ds] for ds in SP_NWM}             # legacy ATE -> MatNWM units
DEV = {"recon": 1.0, "sacson": 1.0, "scand": 1.0}                  # dev harness is already in MatNWM units
PEND = "\\pending{}"
MACROS, PROV = {}, {}

# ----------------------------------------------------------------------------- published values (transcribed)
# Open-loop planning ATE, 2 s horizon, as reported by each paper on its own test items (not re-run, unpaired with ours).
# TartanDrive: ReL-NWM Tab. 1 (arXiv 2511.11011v2, re-read 2026-12-24) lists GNM 6.65, NoMaD 6.32, NWM 5.63, LS-NWM 5.35, ReL-NWM 5.57;
# its GNM, NoMaD and NWM values equal NWM Tab. 7. OpenNWM is left out of Table 1 (user decision 2026-12-24).
# Params: world-model size as stated by each paper (M); None = not stated / not a world model.
PUB_BENCH = [
    ("GNM~\\cite{gnm}", None, {"recon": 1.87, "sacson": 3.71, "scand": 2.12, "tartan": 6.65}, "NWM Tab. 7"),
    ("NoMaD~\\cite{nomad}", None, {"recon": 1.95, "sacson": 3.73, "scand": 2.24, "tartan": 6.32}, "NWM Tab. 7"),
    ("NWM + NoMaD, 32 samples~\\cite{nwm}", 1000, {"recon": 1.79, "sacson": 3.68, "scand": 2.19, "tartan": 6.25},
     "NWM Tab. 7, row NWM + NoMaD (x32)"),
    ("NWM~\\cite{nwm}", 1000, {"recon": 1.13, "sacson": 4.12, "scand": 1.28, "tartan": 5.63},
     "NWM Tab. 7, row NWM (only); 1B: NWM Sec. 4 ('CDiT-XL of 1B parameters')"),
    ("DINO-Reg~\\cite{raenwm}", None, {"recon": 1.46, "sacson": 3.14, "scand": 1.44}, "RAE-NWM Tab. 2"),
    ("RAE-NWM~\\cite{raenwm}", 350, {"recon": 1.36, "sacson": 2.91, "scand": 1.14},
     "RAE-NWM Tab. 2; 350M: RAE-NWM conclusion ('350M vs. 1B parameters')"),
    ("LS-NWM (from~\\cite{relnwm})", None, {"recon": 1.51, "sacson": 4.54, "tartan": 5.35}, "ReL-NWM Tab. 1, row LS-NWM"),
    ("ReL-NWM~\\cite{relnwm}", None, {"recon": 1.09, "sacson": 3.59, "tartan": 5.57}, "ReL-NWM Tab. 1"),
]
# MatNWM (arXiv 2611.36153v1) Table 2, copied: ATE in its step units, mean of three evaluation seeds on its 500 items per
# dataset. Columns RECON, SACSoN, SACSoN-cal. (CEM speed fitted on training splits), SCAND; None = not reported.
# Params: active parameters, MatNWM Sec. 3.2 / Tab. 3 (M1 207.4M, M4 and Monolithic 315.7M). The Standalone M0/M1 rows
# (its nesting ablation) are not copied.
PUB_MATNWM = [
    ("Same-recipe DINO-Reg", None, (2.23, 3.09, None, 1.22)),
    ("Monolithic, 49 NFE", 315.7, (1.36, 2.84, 2.15, 1.04)),
    ("MatNWM M4, 49 NFE", 315.7, (1.36, 2.83, 2.21, 1.03)),
    ("MatNWM M1, 49 NFE", 207.4, (1.37, 2.84, 2.23, 1.03)),
    ("Monolithic, 4 NFE", 315.7, (1.30, 2.76, 2.09, 1.03)),
    ("MatNWM M4, 4 NFE", 315.7, (1.27, 2.77, 2.10, 1.01)),
    ("MatNWM M1, 4 NFE", 207.4, (1.27, 2.75, 2.13, 1.01)),
    ("Monolithic, 2 draws, 2$\\times$2 NFE", 315.7, (1.25, 2.59, 2.06, 1.05)),
    ("MatNWM M4, 2 draws, 2$\\times$2 NFE", 315.7, (1.24, 2.64, 2.08, 0.99)),
    ("MatNWM M1, 2 draws, 2$\\times$2 NFE", 207.4, (1.24, 2.63, 2.09, 1.00)),
]
PUB_MATNWM_NOWM = [
    ("CEM prior mean", (1.64, 3.78, 2.24, 0.83)),
    ("Straight line (training speed)", (1.59, 2.24, 2.24, 0.83)),
    ("Random shooting", (1.77, 4.07, 2.80, 1.08)),
    ("Oracle$^\\dagger$", (0.61, 1.08, 0.69, 0.27)),
]
# InJePA (arXiv 2610.23896v2) Table 2, Clean150 closed loop: SR (%) and ReachSPL (fraction), 3-seed mean +- SD.
PUB_CLEAN150 = [
    ("NoMaD~\\cite{nomad}", "real robots", 28.22, 1.39, 0.1895, 0.0159),
    ("RAE-NWM~\\cite{raenwm}", "MP3D", 13.33, 2.00, 0.0534, 0.0070),
    ("LWM-VJEPA~\\cite{lwm}", "MP3D", 42.44, 0.77, 0.3798, 0.0242),
    ("LWM-CroCo~\\cite{lwm}", "MP3D", 70.22, 1.02, 0.6780, 0.0075),
    ("InJePA-VJEPA~\\cite{injepa}", "MP3D", 65.33, 2.67, 0.6147, 0.0203),
]
PUB_SRC_CLEAN150 = "InJePA arXiv 2610.23896v2 Tab. 2 (re-read from the PDF text on 2026-12-22)"


def mac(name, value, src, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = value if isinstance(value, str) else fmt.format(value)
    PROV["\\N" + name] = src


def mac_ci(stem, v, src, fmt="{:+.2f}"):
    mac(stem, v[0], src, fmt); mac(stem + "Lo", v[1], src, fmt); mac(stem + "Hi", v[2], src, fmt)


def write(name, text, src):
    (OUT / name).write_text(text)
    PROV[name] = src


def load(p):
    p = RUNS / p
    return (json.load(open(p)), str(p)) if p.exists() else (None, f"PENDING: {p}")


def f2(v):
    return PEND if v is None else f"{v:.2f}"


def pooled_diff(res, a, b, dsets, n=5000):
    pts, draws = [], []
    for ds in dsets:
        d = (np.asarray(res[ds][a], float) - np.asarray(res[ds][b], float)) * LEG[ds]
        pts.append(d.mean()); draws.append(boot_draws(d, res[ds]["traj"], n))
    dr = np.mean(draws, 0)
    return float(np.mean(pts)), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))


# ----------------------------------------------------------------------------- parameters
def params():
    n = {}
    for k, p in (("res", RUNS / "v17" / "W3" / "residual.pt"), ("prior", RUNS / "v3" / "prior_speed" / "prior.pt"),
                 ("resSmall", RUNS / "v16" / "V2" / "residual.pt")):
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        n[k] = sum(v.numel() for kk, v in sd.items() if kk != "anchors" and v.dtype.is_floating_point)
    from transformers import Dinov2Model
    n["dino"] = sum(p.numel() for p in Dinov2Model.from_pretrained(str(CKPT / "dinov2-small")).parameters())
    from moge.model.v2 import MoGeModel
    n["moge"] = sum(p.numel() for p in MoGeModel.from_pretrained(str(CKPT / "moge-2-vits-normal" / "model.pt")).parameters())
    pca = np.load(CACHE / "pca.npz")
    n["pca"] = int(pca["mean"].size + pca["comp"].size)
    src = "checkpoints: runs/v17/W3, runs/v3/prior_speed, runs/v16/V2, data/checkpoints/{dinov2-small,moge-2-vits-normal}, cache/pca.npz"
    for k, p in (("spdPrior", "v24/speednet/speednet_f-1.pt"), ("spdCur", "v26/all_f-1.pt"), ("goal", "v30/goal_f-1.pt")):
        n[k] = sum(v.numel() for v in torch.load(RUNS / p, map_location="cpu", weights_only=False)["model"].values() if v.dtype.is_floating_point)
    pr = torch.load(RUNS / "v24/prior_new_s0/prior.pt", map_location="cpu", weights_only=False)["model"]
    assert n["prior"] == sum(v.numel() for k, v in pr.items() if k != "anchors" and v.dtype.is_floating_point)
    for a, b in (("v17/W3/residual.pt", n["res"]), ("v24/prior_new_s0/prior.pt", n["prior"]), ("v24/speednet/speednet_f-1.pt", n["spdPrior"]), ("v26/all_f-1.pt", n["spdCur"]), ("v30/goal_f-1.pt", n["goal"])):   # retrained models: same sizes
        assert b == sum(v.numel() for k, v in torch.load(V31.parent / a, map_location="cpu", weights_only=False)["model"].items() if k != "anchors" and v.dtype.is_floating_point), a
    n["train"] = tr = n["res"] + n["prior"] + n["spdPrior"] + n["spdCur"] + n["goal"]
    src += "; runs/v24/{prior_new_s0,speednet}, runs/v26/all_f-1, runs/v30/goal_f-1"
    mac("ParamSpeed", (n["spdPrior"] + n["spdCur"]) / 2e6, src, "{:.1f}"); mac("ParamGoal", n["goal"] / 1e6, src, "{:.1f}")
    mac("ParamRes", n["res"] / 1e6, src, "{:.1f}"); mac("ParamResSmall", n["resSmall"] / 1e6, src, "{:.1f}")
    mac("ParamPrior", n["prior"] / 1e6, src, "{:.1f}"); mac("ParamTrain", tr / 1e6, src, "{:.1f}")
    mac("ParamDino", n["dino"] / 1e6, src, "{:.1f}"); mac("ParamMoge", n["moge"] / 1e6, src, "{:.1f}")
    mac("ParamFrozen", (n["dino"] + n["moge"] + n["pca"]) / 1e6, src, "{:.1f}")
    # total = every network needed to plan, frozen ones included (trnwm.count_params -> runs/params.json; MatNWM: its active parameters + the DINOv2-B encoder it uses)
    q = json.load(open(RUNS / "params.json")); ps = "runs/params.json (counted from the released checkpoints)"; n["frozen"] = n["dino"] + n["moge"]; n["total"] = tr + n["frozen"]; nwm = q["nwm_model"] + q["sd_vae"] + q["lpips_alex"]
    n["pub"] = {"GNM~\\cite{gnm}": q["gnm"], "NoMaD~\\cite{nomad}": q["nomad"], "NWM~\\cite{nwm}": nwm, "NWM + NoMaD, 32 samples~\\cite{nwm}": nwm + q["nomad"], "RAE-NWM~\\cite{raenwm}": q["raenwm_model"] + q["dinov2_base"]}; n["matenc"] = q["dinov2_base"]
    mac("ParamTotal", n["total"] / 1e6, src, "{:.1f}"); mac("ParamDinoB", q["dinov2_base"] / 1e6, ps, "{:.1f}"); mac("ParamVae", q["sd_vae"] / 1e6, ps, "{:.1f}"); mac("ParamLpips", q["lpips_alex"] / 1e6, ps, "{:.1f}")
    mac("ratioNwm", nwm / n["total"], ps + " / our total", "{:.0f}"); mac("ratioRae", n["pub"]["RAE-NWM~\\cite{raenwm}"] / n["total"], ps + " / our total", "{:.1f}")
    for nm, m in (("MatLo", 207.4e6), ("MatHi", 315.7e6)): mac("ratio" + nm, (m + n["matenc"]) / n["total"], "MatNWM Sec. 3.2 active parameters + DINOv2-B / our total", "{:.1f}")
    for nm, k in (("Gnm", "gnm"), ("Nomad", "nomad")): mac("ratio" + nm, n["total"] / q[k], "our total / " + ps, "{:.1f}")
    return n


# ----------------------------------------------------------------------------- Tables 1 and 2: open-loop planning (test draw)
C5 = (*DSP, "go_stanford")
TSRC = "runs/v30_test/paper.json"


def tab_main(n):
    R = json.load(open(V31 / "paper.json")); R["pooled"] = R.pop("pooled3"); A = {ds: R[ds]["ate"] for ds in (*DSP, "pooled")}; PN = {**NM, "pooled": "Pool"}; AB = json.load(open(V31 / "ablation.json")); Q = AB["cues"]; C4 = (*DSP, "pooled")
    for a, b in (("no world model", "no world model"), ("average", "no distance step"), ("pick 32", "best of 32"), ("line", "straight line")):          # one set of intervals: those of the registered ablation
        for j, ds in enumerate(C4): d, (lo, hi) = Q[b]["diff"][j], Q[b]["ci"][j]; assert abs(-d - R[ds]["full - " + a][0]) < 6e-4; R[ds]["full - " + a] = [-d + 0., -hi + 0., -lo + 0.]
    for ds in C4:
        for key, nm in (("full", "ours"), ("average", "avg"), ("pick 32", "pick"), ("top 3", "topThree"), ("prior top", "top"), ("prior mean", "pmean"), ("no world model", "nowm"), ("line", "line"), ("oracle 64", "oracle"),
                        ("average, true length", "truelen"), ("universal", "uni"), ("universal, no world model", "uniNowm")): mac(nm + PN[ds], A[ds][key], f"{VSRC} {ds}.ate.{key} (MatNWM units)")
        for a, b, nm in (("full", "no world model", "dNowm"), ("full", "pick 32", "dPick"), ("full", "top 3", "dTopThree"), ("average", "pick 32", "dAvgPick"), ("average", "prior mean", "dAvgPmean"), ("full", "average", "dDist"), ("full", "line", "dLine"),
                         ("universal", "full", "dUniTuned"), ("universal", "pick 32", "dUniPick"), ("universal", "universal, no world model", "dUniNowm")): mac_ci(nm + PN[ds], R[ds][f"{a} - {b}"], f"{VSRC} / {ASRC} {ds}.{a} - {b}, recording bootstrap", "{:+.3f}")
    for ds in DSP: mac(f"seedSd{NM[ds]}", float(np.std(R["per_seed"][ds]["full"], ddof=1)), f"{VSRC} per_seed.{ds}.full, sample SD over 3 path-prior training seeds", "{:.3f}")
    P = A["pooled"]; pc = lambda a, b: 100 * (1 - a / b)
    for nm, b in (("gainPick", "pick 32"), ("gainNowm", "no world model"), ("gainLine", "line"), ("gainDist", "average")): mac(nm, pc(P["full"], P[b]), VSRC + " pooled", "{:.0f}")
    mac("gainUniPick", pc(P["universal"], P["pick 32"]), VSRC + " pooled", "{:.0f}")
    num = lambda v: "--" if v is None else f"{v:.2f}"
    row = lambda lab, pm, vals: f"{lab} & {pm} & " + " & ".join(vals) + " \\\\"
    D100 = json.load(open(RUNS / "v30_test" / "nwm100.json"))
    for ds in ("recon", "scand"): mac("dev" + NM[ds], D100[ds]["v30"]["ate"], f"runs/v30_test/nwm100.json {ds}.v30.ate (NWM units, development items, models trained on NWM's split)")
    pub = [(lab, pm, v) for lab, pm, v, _ in PUB_BENCH if "scand" in v]
    for ds in DSP: mac("rae" + NM[ds], dict((l, v) for l, _, v in pub)["RAE-NWM~\\cite{raenwm}"][ds], "RAE-NWM Tab. 2")
    ours = lambda k, b=False: [(f"\\textbf{{{v}}}" if b else v) for v in (num(A[d][k]) for d in ("recon", "sacson", "sacson", "scand"))]
    M = lambda t: f"\\multicolumn{{6}}{{l}}{{{t}}} \\\\"
    L = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lrcccc}", "\\toprule",
         "Planner & Params (M) & RECON & SACSoN & SACSoN-cal. & SCAND \\\\", "\\midrule", M("\\emph{Reported by MatNWM~\\cite{matnwm}, its 500 items per dataset}")]
    for lab, pm, v in PUB_MATNWM: L.append(row(lab, f"{(pm or 315.7) + n['matenc'] / 1e6:.1f}", [num(x) for x in v]))                     # its DINO-Reg is the 315.7M architecture (Sec. J)
    L.append(M("\\quad\\emph{no world model}"))
    for lab, v in PUB_MATNWM_NOWM: L.append(row(lab, "--", [num(x) for x in v]))
    L += ["\\midrule", M("\\emph{Ours, our 500 items per dataset}"), row("\\textbf{\\method}", f"{n['total'] / 1e6:.1f}", ours("full", True)),
          M("\\quad\\emph{no world model}"), row("\\method{} without the world model", f"{(n['total'] - n['res']) / 1e6:.1f}", ours("no world model")),
          row("Path prior, most probable path", f"{(n['prior'] + n['spdPrior'] + n['frozen']) / 1e6:.1f}", ours("prior top")), row("Straight line (training speed)", "--", ours("line")),
          row("Oracle of the 64 prior paths$^\\ddagger$", "--", ours("oracle 64")), "\\bottomrule", "\\end{tabular}", "\\caption{Replaced in main.tex.}", "\\label{tab:main}", "\\end{table}"]
    write("tab_main.tex", "\n".join(L) + "\n", f"PUB_MATNWM (MatNWM Tab. 2, Sec. 3.2); {VSRC}")
    L = ["\\begin{table}[!tbp]", "\\centering", "\\footnotesize", "\\begin{tabular}{lrccc}", "\\toprule", "Planner & Params (M) & RECON & SACSoN & SCAND \\\\", "\\midrule"]
    L += [row(lab, f"{n['pub'][lab] / 1e6:.1f}" if lab in n["pub"] else "--", [num(v.get(d)) for d in DSP]) for lab, pm, v in pub] + ["\\midrule", row("\\textbf{\\method} (ours)", f"{n['total'] / 1e6:.1f}", [f"\\textbf{{{A[d]['full']:.2f}}}" for d in DSP]),
          "\\bottomrule", "\\end{tabular}", "\\caption{Replaced in main.tex.}", "\\label{tab:pub}", "\\end{table}"]
    write("tab_pub.tex", "\n".join(L) + "\n", f"PUB_BENCH (NWM Tab. 7, RAE-NWM Tab. 2); {VSRC}")
    rows = [("Pick the best of 32 paths", "pick 32"), ("Mean of the 3 best of 64 paths", "top 3"), ("Weighted average of all paths (\\cref{eq:average})", "average"), ("\\quad \\textbf{+ distance step (\\method)}", "full"), ("\\method, one configuration for all datasets", "universal"), None,
            ("Prior's average path (no world model)", "prior mean"), ("\\method{} without the world model", "no world model"), ("Straight line (training speed)", "line"), ("Weighted average with the true length", "average, true length")]

    def tab(rows, T, head="Planner"):
        L = ["\\begin{tabular}{lcccc}", "\\toprule", head + " & RECON & SACSoN & SCAND & mean \\\\", "\\midrule"]
        for r in rows: L.append("\\midrule" if r is None else f"{r[0]} & " + " & ".join(num(T[c][r[1]]) for c in C4) + " \\\\")
        return "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    write("tab_abl.tex", tab(rows, A), VSRC)
    # what each cue contributes
    f3 = lambda x: f"{x:.3f}"; ci = lambda q: f"${q['diff'][3]:+.3f}$ {{\\scriptsize $[{q['ci'][3][0]:+.3f},{q['ci'][3][1]:+.3f}]$}}"; full = Q["full"]
    CR = [("\\quad plan length $v_\\ell$", "without plan length, reselected", "Len"), ("\\quad goal network $v_g$", "without goal network, reselected", "Goalnet"), ("\\quad current speed $v_c$", "without current speed, reselected", "Curr"), ("\\quad world-model score $s(v)$", "without world-model score, reselected", "Wms")]
    L = ["\\begin{tabular}{lccccc}", "\\toprule", " & RECON & SACSoN & SCAND & mean & change of the mean \\\\", "\\midrule", "\\textbf{\\method} & " + " & ".join(map(f3, full["ate"])) + " & -- \\\\", "\\midrule", "\\multicolumn{6}{l}{\\emph{Without one distance cue}} \\\\"]
    line = lambda lab, k: f"{lab} & " + " & ".join(map(f3, Q[k]["ate"])) + f" & {ci(Q[k])} \\\\"
    for lab, k, nm in CR: L.append(line(lab, k)); mac("cue" + nm + "Pool", Q[k]["ate"][3], f"{ASRC} {k}", "{:.3f}"); [mac_ci(f"dCue{nm}{PN[d]}", [Q[k]["diff"][j], *Q[k]["ci"][j]], f"{ASRC} {k}", "{:+.3f}") for j, d in enumerate(C4)]
    L += ["\\midrule", line("Without the distance step", "no distance step"), line("Without the world model", "no world model"), line("World-model score as the only cue", "only world-model score")]
    write("tab_cues.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", ASRC); mac("onlyWmsPool", Q["only world-model score"]["ate"][3], ASRC); mac("oursPoolThree", full["ate"][3], ASRC, "{:.3f}")
    G = AB["groups"]; L = ["\\begin{tabular}{lrccccc}", "\\toprule", " & N & \\method & no world model & no distance step & best of 32 & straight line \\\\", "\\midrule"]
    for g, lab, nm in [("straight <5", "Straight ($<5^\\circ$)", "Str"), ("gentle 5-20", "Gentle turn ($5$--$20^\\circ$)", "Gen"), ("sharp >20", "Sharp turn ($>20^\\circ$)", "Sharp"), ("slow <0.6", "Slow ($<0.6$)", "Slow"), ("normal 0.6-1.2", "Normal ($0.6$--$1.2$)", "Norm"), ("fast >1.2", "Fast ($>1.2$)", "Fast")]:
        if nm == "Slow": L.append("\\midrule")
        q = G[g]; e, d = q["ate"], q["minus full"]; star = lambda k: f"{e[k]:.2f}" + ("$^*$" if d[k][1] > 0 or d[k][2] < 0 else ""); L.append(f"{lab} & {sum(q['n']):,d} & {e['full']:.2f} & " + " & ".join(star(k) for k in ("no world model", "no distance step", "best of 32", "straight line")) + " \\\\")
        mac(f"grp{nm}N", sum(q["n"]), f"{ASRC} groups.{g}", "{:,d}"); mac(f"grp{nm}Ours", e["full"], f"{ASRC} groups.{g}"); mac(f"grp{nm}Nowm", e["no world model"], f"{ASRC} groups.{g}"); mac(f"grp{nm}Nodist", e["no distance step"], f"{ASRC} groups.{g}")
        mac_ci(f"dGrp{nm}Nowm", [-d["no world model"][0], -d["no world model"][2], -d["no world model"][1]], f"{ASRC} groups.{g}, full - no world model", "{:+.3f}"); mac_ci(f"dGrp{nm}Dist", [-d["no distance step"][0], -d["no distance step"][2], -d["no distance step"][1]], f"{ASRC} groups.{g}, full - no distance step", "{:+.3f}")
    write("tab_groups.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", ASRC); q = G["sharp >20"]; mac("grpSharpGain", pc(q["ate"]["full"], q["ate"]["no world model"]), ASRC, "{:.0f}"); mac("grpSharpRecon", q["n"][0], ASRC, "{:d}"); mac("grpStrScand", G["straight <5"]["n"][2], ASRC, "{:d}")
    from .final_v30 import DEFAULT
    f = lambda x: f"{x:g}"; L = ["\\begin{tabular}{lcccc}", "\\toprule", " & current speed $\\alpha_c$ & goal network $\\alpha_g$ & plan length $\\alpha_\\ell$ & world model $\\alpha_s$ \\\\", "\\midrule"]
    for lab, (a, c, d, g) in [({"recon": "RECON", "sacson": "SACSoN", "scand": "SCAND"}[k], R["weights"][k]) for k in DSP] + [("Single configuration (default)", DEFAULT)]:
        L.append(f"{lab} & {f(a)} & {f(g)} & {f(d)} & {f(c)} \\\\")
    write("tab_weights.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", VSRC + " weights; trnwm/final_v30.py DEFAULT")
    mline = dict(zip(("recon", "sacson", "scal", "scand"), PUB_MATNWM_NOWM[1][1])); C3 = ("recon", "sacson", "scand")
    mac("popDiffMax", max(abs(A[d]["line"] - mline[d]) for d in C3), "max |our straight line - MatNWM Tab. 2 straight line| over RECON/SACSoN/SCAND")
    wm = [v for lab, _, v in PUB_MATNWM if "DINO-Reg" not in lab]
    for i, nm in enumerate(("Recon", "Sacson", "SacsonCal", "Scand")): mac("matBest" + nm, min(v[i] for v in wm if v[i] is not None), "MatNWM Tab. 2, min over its world-model rows")
    mac("matParamLo", 207.4, "MatNWM Sec. 3.2 (active parameters of M1)", "{:.0f}"); mac("matParamHi", 315.7, "MatNWM Sec. 3.2 (active parameters of M4)", "{:.0f}")
    g = json.load(open(RUNS / "v30" / "check_fold0.json")); gs = "runs/v30/check_fold0.json (held-out training recordings), mean of the reported datasets"
    for t, nm in (("all", "All"), ("slow", "Slow")):
        for k, m in (("goal", "goalErr"), ("nogoal", "nogoalErr")): mac(m + nm, float(np.mean([g[f"{ds} {k}"][t] for ds in DSP])), gs, "{:.3f}")


# ----------------------------------------------------------------------------- Table 3: world-model design (dev)
def tab_wm(n):
    V16 = RUNS / "v16"
    names = ["T", "V0", "V1", "V2", "W1", "W2", "W3"]
    ev = {k: (dict(np.load(V16 / "eval" / f"{k}.npz")), json.load(open(V16 / "eval" / f"{k}.json"))) for k in names}
    zs = {ds: dict(np.load(V16 / "devcache" / f"{ds}.npz")) for ds in DSP}
    cols = ("recon", "sacson", "scand")

    def s1(k, key="all"):
        return float(np.mean([ev[k][1][f"{ds}/S1"][key] for ds in zs]))

    def p0b(k):
        return float(np.mean([_cluster_boot(*pair_acc(ev[k][0][f"{ds}/rank_uni"][:, :7], z["dist_goal"]), z["traj"])[0] for ds, z in zs.items()]))

    def ate(a, c):
        return float(a[f"{c}/ate"].mean()) * DEV[c]

    ceil = float(np.mean([_cluster_boot(*pair_acc(z["sims_R0"], z["dist_goal"]), z["traj"])[0] for z in zs.values()]))
    mac("ceilAlong", ceil, "runs/v16/devcache sims_R0 (true future features), along-track pair accuracy pooled")
    a_t = ev["T"][0]
    for tag, nm in (("base", "Base"), ("sky", "Sky")):
        v = [float(a_t[f"{ds}/cov0c_{tag}"].mean()) for ds in zs]
        mac(f"cov{nm}Lo", 100 * min(v), "runs/v16/eval/T.npz cov0c_" + tag, "{:.0f}")
        mac(f"cov{nm}Hi", 100 * max(v), "runs/v16/eval/T.npz cov0c_" + tag, "{:.0f}")
    mac("copyErr", s1("T", "copy_all"), "runs/v16/eval/T.json */S1 copy_all, mean over the reported datasets", "{:.3f}")
    lab = {"T": ("Exact transport only", "0"), "V0": ("+ learned residual, hard", n["resSmall"]),
           "V1": ("+ soft residual (\\cref{eq:residual})", n["resSmall"]), "V2": ("+ sky at infinity", n["resSmall"]),
           "W1": ("+ pose-ranking loss", n["resSmall"]), "W2": ("+ 3$\\times$ capacity", n["res"]),
           "W3": ("\\textbf{+ both (ours)}", n["res"])}
    pm_row = [float(np.mean(a_t[f"{c}/prior_mean"])) * DEV[c] for c in cols]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{lrcccccc}", "\\toprule",
         " & & Prediction & Along-track & \\multicolumn{4}{c}{Planning ATE $\\downarrow$ (sampling planner)} \\\\ \\cmidrule(lr){5-8}",
         "World model & Params & error $\\downarrow$ & ranking $\\uparrow$ & RECON & SACSoN & SCAND & pooled \\\\", "\\midrule",
         f"Copy current features & 0 & {s1('T', 'copy_all'):.3f} & -- & -- & -- & -- & -- \\\\",
         "No world model (sampler mean) & 0 & -- & -- & " + " & ".join(f"{v:.2f}" for v in pm_row) + f" & {np.mean(pm_row):.2f} \\\\",
         "\\midrule"]
    for k in names:
        a = ev[k][0]
        row = [ate(a, c) for c in cols]
        pm = lab[k][1]
        pm = "0" if pm == "0" else f"{pm / 1e6:.1f}M"
        L.append(f"{lab[k][0]} & {pm} & {s1(k):.3f} & {p0b(k):.2f} & " + " & ".join(f"{v:.2f}" for v in row) + f" & {np.mean(row):.2f} \\\\")
        kn = {"T": "T", "V0": "Hard", "V1": "Soft", "V2": "Sky", "W1": "Rank", "W2": "Cap", "W3": "Ours"}[k]
        mac(f"devAte{kn}", float(np.mean(row)), f"runs/v16/eval/{k}.npz mean over recon, sacson (default speed), scand of */ate (MatNWM units)")
        mac(f"predErr{kn}", s1(k), f"runs/v16/eval/{k}.json */S1 all, mean over the reported datasets", "{:.3f}")
        mac(f"alongAcc{kn}", p0b(k), f"runs/v16/eval/{k}.npz rank_uni + devcache dist_goal, pooled pair accuracy")
    mac("devPriorMean", float(np.mean(pm_row)), "runs/v16/eval/T.npz prior_mean pooled (MatNWM units)")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{What must be learned}, on the development split. Each row adds one change to the row above; "
          "the last row combines the ranking loss and the larger model. Prediction error: cosine distance between predicted and "
          "true future features, 2--16 steps ahead. Along-track ranking: accuracy of ranking a nearer real frame above a farther "
          "one along the path (chance 0.5; true future features: \\NceilAlong). Planning: ATE (step units) with the world model "
          "as the only scorer of a sampling planner (\\cref{sec:protocol}).}",
          "\\label{tab:wm}", "\\end{table}"]
    write("tab_wm.tex", "\n".join(L) + "\n", "runs/v16/eval/{T,V0,V1,V2,W1,W2,W3}.{npz,json}; runs/v16/devcache; SCAND MatNWM units")
    for k, ref, nm in (("V1", "V0", "SoftHard"), ("W3", "V2", "OursSky")):
        a, b = ev[k][0], ev[ref][0]
        pts, draws = [], []
        for c in cols:
            d = (a[f"{c}/ate"].mean(0) - b[f"{c}/ate"].mean(0)) * DEV[c]
            p, dr = _cluster_boot(d, np.ones_like(d), a[f"{c}/traj"]); pts.append(p); draws.append(dr)
        dr = np.mean(draws, 0)
        mac_ci(f"dev{nm}", (float(np.mean(pts)), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))),
               f"runs/v16/eval/{k}.npz - {ref}.npz pooled over recon/sacson/scand (MatNWM units), trajectory-cluster bootstrap")
    mac("devSoftSacson", float(ev["V1"][0]["sacson/ate"].mean() - ev["V0"][0]["sacson/ate"].mean()), "runs/v16/eval V1 - V0 sacson/ate")
    mac("devPriorMeanScand", pm_row[2], "runs/v16/eval/T.npz scand/prior_mean MatNWM units")
    mac("devOursScand", ate(ev["W3"][0], "scand"), "runs/v16/eval/W3.npz scand/ate MatNWM units")
    rise = max(ev["W3"][1][f"{ds}/S1"]["all"] / ev["W2"][1][f"{ds}/S1"]["all"] - 1 for ds in zs)
    mac("rankErrRise", 100 * rise, "runs/v16/eval W3 vs W2 */S1 all, largest relative rise", "{:.0f}")


# ----------------------------------------------------------------------------- Tables 3-4: candidate-set size, what the WM judges (dev)
def tab_select():
    S = json.load(open(RUNS / "v30" / "dev_select.json"))
    for q in S.values(): q.update({"pooled": q["pooled3"], "switch along": q["switch3 along"], "switch cross": q["switch3 cross"], "switched fraction": q["switched fraction3"], "prior mass rank 33-64": q["prior mass rank 33-64 3"]})
    A = S["A"]; src = "runs/v30/dev_select.json"
    rows = [("Path prior: most probable path", "prior top"), ("Path prior: average path", "prior mean"), None, ("World model picks the best of 8", "S-8"), ("\\quad best of 16", "S-16"), ("\\quad best of 32", "S-32"),
            ("\\quad best of 64", "S-64"), None, ("World model weighs all 64, $\\beta=20$", "average 20"), ("\\quad \\textbf{$\\beta=80$ (ours)}", "average 80")]
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Use of the 64 prior paths & RECON & SACSoN & SCAND & mean \\\\", "\\midrule"]
    for r in rows: L.append("\\midrule" if r is None else f"{r[0]} & " + " & ".join(f"{A[d]['ate'][r[1]]:.2f}" for d in (*DSP, "pooled")) + " \\\\")
    write("tab_k.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", src)
    for k, nm in (("prior top", "devTop"), ("prior mean", "devPmean"), ("S-32", "devPick"), ("S-64", "devPickAll"), ("average 80", "devAvg"), ("average 20", "devAvgTwenty")): mac(nm, A["pooled"]["ate"][k], f"{src} A.pooled.{k}")
    mac_ci("devAvgPickA", A["pooled"]["average 80 - S-32"], src + " A", "{:+.3f}"); mac_ci("devAvgPickB", S["B"]["pooled"]["average 80 - S-32"], src + " B", "{:+.3f}")
    mac("switchA", 100 * A["switched fraction"], src, "{:.0f}"); mac("massTailA", 100 * A["prior mass rank 33-64"], src, "{:.0f}")
    d = json.load(open(RUNS / "v21" / "diag.json")); sets = ("v19", "v20")
    pa = lambda s, fam, mag: float(np.mean([np.mean([d[s]["per_ds"][ds]["Q2_pair_acc"][f"{fam}{sg}{mag}"] for sg in "-+"]) for ds in DSP]))
    c = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    L = ["\\begin{tabular}{lcc}", "\\toprule", " & Dev set A & Dev set B \\\\", "\\midrule", "\\multicolumn{3}{l}{\\emph{Pair accuracy: true vs.\\ perturbed end pose}} \\\\",
         *[f"\\quad {lab} & " + " & ".join(f"{pa(s, f, m):.2f}" for s in sets) + " \\\\" for lab, f, m in (("along track, $\\pm$0.5\\,m", "along", "0.5"), ("across track, $\\pm$0.5\\,m", "cross", "0.5"), ("heading, $\\pm$10$^\\circ$", "yaw", "10"))],
         "\\midrule", "\\multicolumn{3}{l}{\\emph{Best of 64 vs.\\ best of 32, where the pick changes (m)}} \\\\",
         *[f"\\quad $\\Delta$ {n}-track error & " + " & ".join(c(S[s][f"switch {n}"]) for s in "AB") + " \\\\" for n in ("along", "cross")], "\\bottomrule", "\\end{tabular}"]
    write("tab_diag.tex", "\n".join(L) + "\n", "runs/v21/diag.json (pair accuracy of W3); " + src + " (switches, current path prior)")
    for s, nm in (("v19", "A"), ("v20", "B")):
        for f, m, t in (("along", "0.5", "Along"), ("cross", "0.5", "Cross"), ("yaw", "10", "Yaw")): mac(f"pa{t}{nm}", pa(s, f, m), "runs/v21/diag.json Q2_pair_acc, mean of the reported datasets")


# ----------------------------------------------------------------------------- closed loop (Habitat Clean150), numbers in the text only
def score_shape():
    q = json.load(open(RUNS / "v30" / "score_shape3.json")); s = "runs/v30/score_shape3.json (trnwm.fig_motivation_v30 collect)"
    mac("shapeN", sum(q["items"].values()), s + " items", "{:,d}")
    for k, nm in (("cross", "Cross"), ("along", "Along")): mac(f"shape{nm}One", 100 * q[k]["mean"][-1], f"{s} {k}.mean at {q['offset_m'][-1]:g} m", "{:.0f}")


def go_calib():
    """GO Stanford with the distance step calibrated on that robot (proposal/go_calib.md), one run on a separate draw"""
    q = json.load(open(RUNS / "go_calib" / "test.json")); s = "runs/go_calib/test.json"; a = q["ate"]
    for k, m in (("line (paper)", "goLine"), ("line (calibration median)", "goLineCal"), ("uncalibrated", "goUncal"), ("calibrated, no world model", "goCalNowm"), ("calibrated", "goCal")):
        mac(m, a[k], f"{s} ate.{k}"); d = q.get(f"calibrated - {k}")
        if d: mac_ci("d" + m[0].upper() + m[1:], d, f"{s} calibrated - {k}, recording bootstrap", "{:+.2f}")
    q2 = json.load(open(RUNS / "go_calib" / "table2.json")); s2 = "runs/go_calib/table2.json"
    for k, m in (("pick 32", "goPick"), ("average", "goAvg"), ("current speed only", "goCur"), ("average, true length", "goTruelen")):
        mac(m, q2["ate"][k], f"{s2} ate.{k}"); mac_ci("d" + m[0].upper() + m[1:], q2[f"full - {k}"], f"{s2} full - {k}, recording bootstrap", "{:+.2f}")
    rows = [("Pick the best of 32 paths", q2["ate"]["pick 32"], q2["full - pick 32"]), ("Weighted average, no distance step", q2["ate"]["average"], q2["full - average"]), ("\\method{} without the world model", a["calibrated, no world model"], q["calibrated - calibrated, no world model"]),
            ("Straight line, mean speed", a["line (paper)"], q["calibrated - line (paper)"]), ("Straight line, median calibration speed", a["line (calibration median)"], q["calibrated - line (calibration median)"]), ("\\method, not calibrated", a["uncalibrated"], q["calibrated - uncalibrated"])]
    L = ["\\begin{tabular}{lcc}", "\\toprule", "Planner & ATE & \\method{} $-$ planner \\\\", "\\midrule", f"\\textbf{{\\method, calibrated}} & {a['calibrated']:.2f} & -- \\\\"] + [f"{l} & {v:.2f} & ${d[0]:+.2f}$ {{\\scriptsize $[{d[1]:+.2f},{d[2]:+.2f}]$}} \\\\" for l, v, d in rows]
    write("tab_go.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", f"{s}; {s2} (models trained on NWM's split)")
    mac("goRec", q["recordings"], s + " recordings", "{:d}"); mac("goScale", float(np.load(RUNS / "go_calib/fit/scale.npy")), "runs/go_calib/fit/scale.npy", "{:.2f}"); mac("goVariants", len(json.load(open(RUNS / "go_calib/select.json"))), "runs/go_calib/select.json", "{:d}")
    for st, nm in (("fit", "goFit"), ("dev", "goDev")):
        I = json.load(open(RUNS / "go_calib" / st / "items/go_stanford.json"))["items"]; mac(nm + "N", len(I), f"runs/go_calib/{st}/items", "{:,d}"); mac(nm + "Sess", len({n.rsplit("_", 2)[0] for n, _ in I}), f"runs/go_calib/{st}/items sessions", "{:d}")


def universal():
    """one configuration on NWM's 100 items (development items, models trained on NWM's split)"""
    h = "runs/universal/nwm100.json"; H = json.load(open(RUNS / "universal" / "nwm100.json"))
    for ds in ("recon", "scand"): mac("uniDev" + NM[ds], H[ds]["ate"]["universal"], f"{h} {ds}.ate.universal (NWM units)")
    mac("nwmScand", {r[0]: r[2]["scand"] for r in PUB_BENCH if "scand" in r[2]}["NWM~\\cite{nwm}"], "NWM Tab. 7")


def tab_data():
    """what the test items contain, and what is trained on"""
    L = ["\\begin{tabular}{lrrrrcc}", "\\toprule", " & \\multicolumn{2}{c}{Recordings used} & \\multicolumn{2}{c}{Test items} & Speed & Turning \\\\ \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", "Dataset & train & test & N & recordings & (m/s) & (\\%) \\\\", "\\midrule"]
    for ds, nm in (("recon", "RECON"), ("sacson", "SACSoN"), ("scand", "SCAND"), ("go_stanford", "GO Stanford")):
        go = ds == "go_stanford"; z = np.load(RUNS / "go_calib/test/fig.npz" if go else V31 / f"test_{ds}.npz"); g = z["gt"]; sp = float(np.linalg.norm(np.diff(g, axis=1, prepend=0 * g[:, :1]), axis=-1).mean() * 4); turn = float(100 * (np.degrees(np.abs(np.arctan2(g[:, -1, 1], g[:, -1, 0]))) > 15).mean()); rec = len(np.unique(z["traj"]))
        s = f"{'runs/go_calib' if go else 'rae_root/runs/v31'} test items {ds}"; mac("dataSpeed" + NM[ds], sp, s); mac("dataTurn" + NM[ds], turn, s, "{:.0f}"); mac("dataRec" + NM[ds], rec, s, "{:d}"); tr = te = "--"
        if not go: c = np.bincount(np.load(V31.parents[1] / "cache" / ds / "index.npz", allow_pickle=False)["split"], minlength=2); tr, te = f"{c[0]:,d}", f"{c[1]:,d}"; mac("recTrain" + NM[ds], tr, "rae_root/cache index split"); mac("recTest" + NM[ds], te, "rae_root/cache index split")
        L.append(f"{nm} & {tr} & {te} & {len(g)} & {rec} & {sp:.2f} & {turn:.0f} \\\\")
    write("tab_data.tex", "\n".join(L + ["\\bottomrule", "\\end{tabular}"]) + "\n", "rae_root/runs/v31/test_<ds>.npz, rae_root/cache/<ds>/index.npz; runs/go_calib/test/fig.npz")
    I = json.load(open(V31 / "split.json"))
    for ds in DSP:
        for st in ("train", "test"):
            for k in ("listed", "available"): mac("split" + NM[ds] + st.title() + k.title(), I[f"{ds} {st}"][k], "rae_root/runs/v31/split.json", "{:,d}")


def closed_loop():
    C = RUNS / "hab_clean150"
    res = json.load(open(C / "results.json"))
    sr = {a: res[a]["sr_per_seed"][0] for a in ("S-32", "PRIOR")}; spl = {a: res[a]["spl_per_seed"][0] for a in ("S-32", "PRIOR")}
    mac("cleanSrOurs", sr["S-32"], "runs/hab_clean150/results.json S-32 sr_per_seed[0]")
    mac("cleanSrPrior", sr["PRIOR"], "runs/hab_clean150/results.json PRIOR sr_per_seed[0]")
    mac_ci("cleanDiff", [100 * x for x in res["S32_minus_PRIOR_success"]], "runs/hab_clean150/results.json S32_minus_PRIOR_success (x100)")
    e0 = json.load(open(C / "episodes_S-32_s0.json")); e1 = json.load(open(C / "episodes_S-32_s1.json"))
    common = [k for k in e1 if k in e0]
    mac("detN", len(common), "runs/hab_clean150/episodes_S-32_s{0,1}.json common tasks", "{:d}")
    mac("detSame", sum(e0[k]["actions"] == e1[k]["actions"] for k in common), "identical action strings, seeds 0 and 1", "{:d}")
    cal = json.load(open(RUNS / "hab_pilot" / "calib.json"))
    mac("depthScale", cal["depth_scale"], "runs/hab_pilot/calib.json depth_scale", "{:.3f}")
    pub = {r[0]: r for r in PUB_CLEAN150}
    mac("nomadSr", pub["NoMaD~\\cite{nomad}"][2], PUB_SRC_CLEAN150); mac("raeSr", pub["RAE-NWM~\\cite{raenwm}"][2], PUB_SRC_CLEAN150)
    mac("lwmSr", pub["LWM-CroCo~\\cite{lwm}"][2], PUB_SRC_CLEAN150); mac("injepaSr", pub["InJePA-VJEPA~\\cite{injepa}"][2], PUB_SRC_CLEAN150)


def misc():
    for ds in DSP:
        it = json.load(open(V31 / "items_test" / f"{ds}.json"))
        mac(f"nWindows{NM[ds]}", it["n_windows"], f"rae_root/runs/v31/items_test/{ds}.json n_windows", "{:,d}")
    rd = lambda q: {re.sub(r"^(scand_bags_|random_mdps_|Bags_)", "", l.strip()) for l in open(q) if l.strip()}; ex = RUNS.parent / "external"
    for ds in DSP: mac("overlap" + NM[ds], len(rd(ex / "nwm" / "data_splits" / ds / "train" / "traj_names.txt") & rd(ex / "raenwm" / "data_splits" / ds / "test" / "traj_names.txt")), "recordings in NWM's training list and RAE-NWM's test list", "{:d}")
    sh = json.load(open(OUT.parent / "figures" / "qual_provenance.json"))["plans"]; pc = [v["ate_step_units"]["pick"] < v["ate_step_units"]["ours"] for v in sh.values()]
    mac("shownPick", sum(pc), "figures/qual_provenance.json plans: items shown where pick < ours", "{:d}"); mac("shownN", len(pc), "figures/qual_provenance.json plans: items shown", "{:d}")
    q = {**json.load(open(V31 / "qual_stats.json")), "go_stanford": json.load(open(RUNS / "v30_test" / "qual_stats.json"))["go_stanford"]}; qs = "rae_root/runs/v31/qual_stats.json; GO Stanford: runs/v30_test/qual_stats.json"
    for m, k, sc, fm in (("closer", "closer_than_pick32", 100, "{:.0f}"), ("viewErr", "error_prediction", 1, "{:.2f}"), ("viewCopy", "error_copy", 1, "{:.2f}")):
        v = [sc * q[ds][k] for ds in DSP]; mac(m + "Lo", min(v), f"{qs} {k}, min over the training datasets", fm); mac(m + "Hi", max(v), f"{qs} {k}, max over the training datasets", fm); mac(m + "Go", sc * q["go_stanford"][k], f"{qs} go_stanford.{k}", fm)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = params()
    tab_main(n)
    tab_wm(n)
    tab_select()
    score_shape()
    go_calib()
    universal()
    tab_data()
    closed_loop()
    misc()
    lines = ["% GENERATED by python -m trnwm.paper_arxiv -- do not edit. Provenance: provenance.json"]
    lines += ["\\xspaceaddexceptions{]\\}\\%$}"]
    lines += [f"\\newcommand{{\\N{k}}}{{{v}\\xspace}}" for k, v in sorted(MACROS.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    json.dump(PROV, open(OUT / "provenance.json", "w"), indent=1, sort_keys=True)
    print(f"[paper_arxiv] {len(MACROS)} macros, {sum(1 for v in MACROS.values() if v == PEND)} pending; tables: "
          + ", ".join(sorted(k for k in PROV if k.endswith('.tex'))))


if __name__ == "__main__":
    main()
