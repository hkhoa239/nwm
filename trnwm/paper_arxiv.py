"""Generate every number and table of the arXiv draft (docs/arxiv/) from result files and checkpoints; nothing is typed by hand.

Writes docs/arxiv/generated/: numbers.tex (one \\N... macro per number in the prose), tab_*.tex and provenance.json (source
of every macro and table). Values published by other papers are transcribed in the PUB_* blocks below with their source
table (checked against the PDFs in papers/ on 2026-12-22); an author must re-check them before submission.

Units and baselines (user decisions 2026-12-22): Table 1 copies MatNWM's Table 2 (arXiv 2611.36153) and cites MatNWM.
All ATE values are therefore in MatNWM's step units (distance / spacing: RECON 0.25, SACSoN 0.255, SCAND 0.36,
TartanDrive 0.72, GO Stanford 0.12 m). Our result files store the legacy ATE in NWM's units (SCAND 0.38 m); LEG converts
them (factor 0.38 / 0.36 on SCAND, 1 elsewhere). The dev sampler harness already reports in these units. The dev table
shows SACSoN with the sampler's default speed.

Essential experiments that do not exist yet are emitted as \\pending (red in the PDF). Expected files:
  E1 runs/iccv_test/test.json        test draw (500 items x 5 datasets): {ds: {"S-32"|"PRIOR"|"RAND-32"|"ORACLE-32": {"ate": legacy mean}}}
  E3 runs/arxiv_seeds/seeds.json     training seeds: {ds: {"S-32": [ate seed 0, seed 1, seed 2]}} on the test draw
  E4 runs/arxiv_latency/latency.json {"S-32": {"median_ms": float, "gpu": str}}
  E5 runs/hab_clean150_w6/results.json  Habitat-trained world model on Clean150: {"S-32": {"sr_per_seed": [..], "spl_per_seed": [..]}}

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
DS4 = ("recon", "sacson", "scand", "tartan")                       # column order of every table
NM = {"recon": "Recon", "scand": "Scand", "sacson": "Sacson", "tartan": "Tartan", "go_stanford": "Go"}
SP_NWM = {"recon": 0.25, "sacson": 0.255, "scand": 0.38, "tartan": 0.72, "go_stanford": 0.12}   # legacy ATE units
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36, "tartan": 0.72, "go_stanford": 0.12}   # MatNWM / RAE-NWM units
LEG = {ds: SP_NWM[ds] / SP_MAT[ds] for ds in SP_NWM}             # legacy ATE -> MatNWM units
DEV = {"recon": 1.0, "sacson": 1.0, "scand": 1.0}                  # dev harness is already in MatNWM units
PEND = "\\pending{}"
MACROS, PROV = {}, {}

# ----------------------------------------------------------------------------- published values (transcribed)
# Open-loop planning ATE, 2 s horizon, as reported by each paper on its own test items (not re-run, unpaired with ours).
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
    ("ReL-NWM~\\cite{relnwm}", None, {"recon": 1.09, "sacson": 3.59, "tartan": 5.57}, "ReL-NWM Tab. 1"),
    ("OpenNWM~\\cite{opennwm}", 280, {"recon": 1.12, "scand": 0.98}, "OpenNWM Tab. 2 (ATE and Params column)"),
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
    tr = n["res"] + n["prior"]
    mac("ParamRes", n["res"] / 1e6, src, "{:.1f}"); mac("ParamResSmall", n["resSmall"] / 1e6, src, "{:.1f}")
    mac("ParamPrior", n["prior"] / 1e6, src, "{:.1f}"); mac("ParamTrain", tr / 1e6, src, "{:.1f}")
    mac("ParamDino", n["dino"] / 1e6, src, "{:.1f}"); mac("ParamMoge", n["moge"] / 1e6, src, "{:.1f}")
    mac("ParamFrozen", (n["dino"] + n["moge"] + n["pca"]) / 1e6, src, "{:.1f}")
    for nm, m in (("Nwm", 1000), ("Rae", 350), ("Open", 280)):
        mac(f"ratio{nm}", m * 1e6 / tr, f"published world-model size {m}M (see PUB_BENCH) / (W3 + prior checkpoints)", "{:.0f}")
    return n


# ----------------------------------------------------------------------------- Table 1: open-loop planning
def tab_main(n):
    ev = json.load(open(RUNS / "v4" / "eval_matnwm.json"))
    v18 = json.load(open(RUNS / "v18" / "swap.json"))
    tst, tsrc = load("iccv_test/test.json")
    seeds, ssrc = load("arxiv_seeds/seeds.json")
    line = {ds: float(np.array(ev[ds]["per_item"]["E0_straight_train_speed"])[:, 0].mean()) * LEG[ds] for ds in (*DS4, "go_stanford")}
    full = {ds: float(v18[ds]["summary"]["W3"]["ate"]) * LEG[ds] for ds in (*DS4, "go_stanford")}
    get = lambda J, key, ds: None if J is None else float(J[ds][key]["ate"]) * LEG[ds]
    for ds in (*DS4, "go_stanford"):
        mac(f"line{NM[ds]}", line[ds], "runs/v4/eval_matnwm.json per_item E0_straight_train_speed[:,0] x LEG (MatNWM units)")
        mac(f"full{NM[ds]}", full[ds], "runs/v18/swap.json summary.W3.ate x LEG (MatNWM units; pre-registered in proposal/wm_swap_v18.md)")
        for key, nm in (("S-32", "sTest"), ("PRIOR", "priorTest"), ("RAND-32", "randTest"), ("ORACLE-32", "oracleTest")):
            v = get(tst, key, ds)
            mac(f"{nm}{NM[ds]}", PEND if v is None else v, tsrc + f" {ds}.{key}.ate x LEG")
    for ds in DS4:
        sd = None if seeds is None else float(np.std(seeds[ds]["S-32"], ddof=1)) * LEG[ds]
        mac(f"seedSd{NM[ds]}", PEND if sd is None else sd, ssrc + f" {ds}.S-32 (sample SD over training seeds) x LEG")
    tr = f"{(n['res'] + n['prior']) / 1e6:.1f}"
    pr = f"{n['prior'] / 1e6:.1f}"
    C3 = ("recon", "sacson", "scand")
    num = lambda v: "--" if v is None else f"{v:.2f}"
    row = lambda lab, pm, vals: f"{lab} & {pm} & " + " & ".join(vals) + " \\\\"
    # our planners take their speed from the training data and do not use CEM: one SACSoN value fills both columns
    ours = lambda vals: [f2(vals["recon"]), f2(vals["sacson"]), f2(vals["sacson"]), f2(vals["scand"])]
    L = ["\\begin{table}[!tbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{lrcccc}", "\\toprule",
         "Planner & Params (M) & RECON & SACSoN & SACSoN-cal. & SCAND \\\\", "\\midrule",
         "\\multicolumn{6}{l}{\\emph{Published, other test items}} \\\\"]
    for lab, pm, v, _ in PUB_BENCH:
        if not any(d in v for d in C3):
            continue
        L.append(row(lab, "--" if pm is None else pm, [num(v.get("recon")), num(v.get("sacson")), "--", num(v.get("scand"))]))
    L += ["\\midrule", "\\multicolumn{6}{l}{\\emph{MatNWM~\\cite{matnwm}, its 500 items per dataset}} \\\\"]
    for lab, pm, v in PUB_MATNWM:
        L.append(row(lab, "--" if pm is None else f"{pm:.1f}", [num(x) for x in v]))
    L.append("\\multicolumn{6}{l}{\\quad\\emph{no world model}} \\\\")
    for lab, v in PUB_MATNWM_NOWM:
        L.append(row(lab, "--", [num(x) for x in v]))
    L += ["\\midrule", "\\multicolumn{6}{l}{\\emph{Ours, our 500 items per dataset}} \\\\",
          row("\\method{} (lattice planner)", tr, ours(full)),
          row("\\textbf{\\method{} (S-32)}", tr, ours({d: get(tst, "S-32", d) for d in C3})),
          "\\multicolumn{6}{l}{\\quad\\emph{no world model}} \\\\",
          row("Path prior, most probable path", pr, ours({d: get(tst, "PRIOR", d) for d in C3})),
          row("Random of the 32 proposals", pr, ours({d: get(tst, "RAND-32", d) for d in C3})),
          row("Straight line (training speed)", "--", ours(line)),
          row("Oracle of the 32 proposals$^\\ddagger$", "--", ours({d: get(tst, "ORACLE-32", d) for d in C3})),
          "\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{Open-loop planning accuracy} (ATE $\\downarrow$) of 2\\,s plans in dataset step-size units "
          "(1 unit $=$ 0.25\\,m on RECON, 0.255\\,m on SACSoN, 0.36\\,m on SCAND). MatNWM rows are copied from its paper (mean "
          "of three evaluation seeds on its 500 items per dataset); our 500 items per dataset are drawn with the same rule. "
          "Top: results reported by the cited papers on other test items. SACSoN-cal.: MatNWM's CEM speed fitted on the "
          "training splits; our planners always take their speed from the training data, so one value fills both SACSoN "
          "columns. Params: learned world-model parameters (MatNWM: active parameters); ours include the path prior and "
          "exclude the frozen encoders. $^\\dagger$Mean of the three of 120 candidates closest to the recorded path. "
          "$^\\ddagger$The proposal closest to the recorded path.}",
          "\\label{tab:main}", "\\end{table}"]
    write("tab_main.tex", "\n".join(L) + "\n",
          "PUB_BENCH (NWM Tab. 7, RAE-NWM Tab. 2, ReL-NWM Tab. 1, OpenNWM Tab. 2); PUB_MATNWM (MatNWM Tab. 2, Sec. 3.2); "
          f"runs/v4/eval_matnwm.json; runs/v18/swap.json; {tsrc} (all ours x LEG)")
    mline = dict(zip(("recon", "sacson", "scal", "scand"), PUB_MATNWM_NOWM[1][1]))
    mac("popDiffMax", max(abs(line[d] - mline[d]) for d in C3), "max |our straight line - MatNWM Tab. 2 straight line| over RECON/SACSoN/SCAND")
    wm = [v for lab, _, v in PUB_MATNWM if "DINO-Reg" not in lab]
    mac("matBestRecon", min(v[0] for v in wm), "MatNWM Tab. 2, min over its world-model rows")
    mac("matBestSacson", min(v[1] for v in wm), "MatNWM Tab. 2, min over its world-model rows")
    mac("matBestSacsonCal", min(v[2] for v in wm if v[2] is not None), "MatNWM Tab. 2, min over its world-model rows (SACSoN-cal.)")
    mac("matBestScand", min(v[3] for v in wm), "MatNWM Tab. 2, min over its world-model rows")
    mac("matLineRecon", mline["recon"], "MatNWM Tab. 2 straight line"); mac("matLineSacson", mline["sacson"], "MatNWM Tab. 2 straight line")
    mac("matLineScand", mline["scand"], "MatNWM Tab. 2 straight line")
    mac("matParamLo", 207.4, "MatNWM Sec. 3.2 (active parameters of M1)", "{:.0f}")
    mac("matParamHi", 315.7, "MatNWM Sec. 3.2 (active parameters of M4)", "{:.0f}")
    trn = n["res"] + n["prior"]
    mac("ratioMatLo", 207.4e6 / trn, "MatNWM M1 active params / (W3 + prior checkpoints)", "{:.0f}")
    mac("ratioMatHi", 315.7e6 / trn, "MatNWM M4 active params / (W3 + prior checkpoints)", "{:.0f}")


# ----------------------------------------------------------------------------- Table 2: world-model design (dev)
def tab_wm(n):
    V16 = RUNS / "v16"
    names = ["T", "V0", "V1", "V2", "W1", "W2", "W3"]
    ev = {k: (dict(np.load(V16 / "eval" / f"{k}.npz")), json.load(open(V16 / "eval" / f"{k}.json"))) for k in names}
    zs = {ds: dict(np.load(V16 / "devcache" / f"{ds}.npz")) for ds in ("recon", "scand", "sacson", "tartan")}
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
    mac("copyErr", s1("T", "copy_all"), "runs/v16/eval/T.json */S1 copy_all, mean over 4 datasets", "{:.3f}")
    lab = {"T": ("Exact transport only", "0"), "V0": ("+ learned residual, hard", n["resSmall"]),
           "V1": ("+ soft residual (\\cref{eq:residual})", n["resSmall"]), "V2": ("+ sky at infinity", n["resSmall"]),
           "W1": ("+ pose-ranking loss", n["resSmall"]), "W2": ("+ 3$\\times$ capacity", n["res"]),
           "W3": ("\\textbf{+ both (\\method)}", n["res"])}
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
        mac(f"predErr{kn}", s1(k), f"runs/v16/eval/{k}.json */S1 all, mean over 4 datasets", "{:.3f}")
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
    res = json.load(open(RUNS / "v19" / "dev.json"))
    dec = json.load(open(RUNS / "v19" / "dev_decision.json"))
    rows = [("Prior only (top path)", "PRIOR"), ("S-8", "S-8"), ("S-16", "S-16"), ("\\textbf{S-32}", "S-32"), ("S-64", "S-64"),
            ("Lattice + our WM", "FULL")]
    mname = {"PRIOR": "kPrior", "S-8": "kSeight", "S-16": "kSsixteen", "S-32": "kSthirtytwo", "S-64": "kSsixtyfour", "FULL": "kFull"}
    L = ["\\begin{tabular}{lccccc}", "\\toprule", "Planner & RECON & SACSoN & SCAND & Tartan & pooled \\\\", "\\midrule"]
    for lab, k in rows:
        m = [float(np.mean(res[ds][k])) * LEG[ds] for ds in DS4]
        L.append(f"{lab} & " + " & ".join(f"{v:.2f}" for v in m) + f" & {np.mean(m):.2f} \\\\")
        mac(mname[k], float(np.mean(m)), "runs/v19/dev.json, mean of per-dataset means (legacy x LEG = MatNWM units)")
    L += ["\\bottomrule", "\\end{tabular}"]
    write("tab_k.tex", "\n".join(L) + "\n", "runs/v19/dev.json; runs/v19/dev_decision.json")
    mac("kStar", dec["K_star"], "runs/v19/dev_decision.json K_star", "{:d}")
    mac_ci("nonInf", dec["pooled"], "runs/v19/dev_decision.json pooled (S-32 - lattice, last 150 items)", "{:+.3f}")
    r20 = json.load(open(RUNS / "v20" / "dev.json")); r22 = json.load(open(RUNS / "v22" / "dev.json"))
    mac_ci("fullDiffB", pooled_diff(r20, "S-32", "FULL", DS4), "runs/v20/dev.json S-32 - FULL pooled, cluster bootstrap", "{:+.3f}")
    mac_ci("fullDiffC", pooled_diff(r22, "S-32", "FULL", DS4), "runs/v22/dev.json S-32 - FULL pooled, cluster bootstrap", "{:+.3f}")
    mac_ci("priorDiff", pooled_diff(res, "S-32", "PRIOR", DS4), "runs/v19/dev.json S-32 - PRIOR pooled, cluster bootstrap", "{:+.3f}")

    d = json.load(open(RUNS / "v21" / "diag.json"))
    sets = ("v19", "v20")

    def pa(s, fam, mag):
        return float(np.mean([np.mean([d[s]["per_ds"][ds]["Q2_pair_acc"][f"{fam}-{mag}"], d[s]["per_ds"][ds]["Q2_pair_acc"][f"{fam}+{mag}"]])
                              for ds in DS4]))
    c = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    L = ["\\begin{tabular}{lcc}", "\\toprule", " & Dev set A & Dev set B \\\\", "\\midrule",
         "\\multicolumn{3}{l}{\\emph{Pair accuracy: true vs.\\ perturbed end pose}} \\\\",
         "\\quad along track, $\\pm$0.5\\,m & " + " & ".join(f"{pa(s, 'along', '0.5'):.2f}" for s in sets) + " \\\\",
         "\\quad across track, $\\pm$0.5\\,m & " + " & ".join(f"{pa(s, 'cross', '0.5'):.2f}" for s in sets) + " \\\\",
         "\\quad heading, $\\pm$10$^\\circ$ & " + " & ".join(f"{pa(s, 'yaw', '10'):.2f}" for s in sets) + " \\\\",
         "\\midrule",
         "\\multicolumn{3}{l}{\\emph{S-64 vs.\\ S-32 where the pick changes (m)}} \\\\",
         "\\quad $\\Delta$ along-track error & " + " & ".join(c(d[s]["pooled"]["dalong_sw"]) for s in sets) + " \\\\",
         "\\quad $\\Delta$ cross-track error & " + " & ".join(c(d[s]["pooled"]["dcross_sw"]) for s in sets) + " \\\\",
         "\\bottomrule", "\\end{tabular}"]
    write("tab_diag.tex", "\n".join(L) + "\n", "runs/v21/diag.json (pre-registered in proposal/diag_v21.md)")
    for s, nm in (("v19", "A"), ("v20", "B")):
        mac(f"paAlong{nm}", pa(s, "along", "0.5"), "runs/v21/diag.json Q2_pair_acc along +-0.5 m, mean of 4 datasets")
        mac(f"paCross{nm}", pa(s, "cross", "0.5"), "runs/v21/diag.json Q2_pair_acc cross +-0.5 m, mean of 4 datasets")
        mac(f"paYaw{nm}", pa(s, "yaw", "10"), "runs/v21/diag.json Q2_pair_acc yaw +-10 deg, mean of 4 datasets")
        mac(f"switch{nm}", 100 * np.mean([d[s]["per_ds"][ds]["frac_switched"] for ds in DS4]),
            "runs/v21/diag.json frac_switched, mean of 4 datasets", "{:.0f}")
    mac("massTailA", 100 * np.mean([d["v19"]["per_ds"][ds]["prior_mass_rank33_64"] for ds in DS4]),
        "runs/v21/diag.json v19 prior_mass_rank33_64, mean of 4 datasets", "{:.0f}")
    mac("geoKsixtyfourRecon", d["v19"]["per_ds"]["recon"]["S_ate_by_scorer"]["s_geo"]["64"], "runs/v21/diag.json v19 recon s_geo 64")
    v22 = json.load(open(RUNS / "v22" / "dev_decision.json"))
    mac_ci("bandMinusS", v22["vs_S32_second_half"]["pooled"], "runs/v22/dev_decision.json vs_S32_second_half pooled", "{:+.3f}")
    v23 = json.load(open(RUNS / "v23" / "decision.json"))
    mac_ci("alongLossDiff", v23["W4"]["S32_diff"]["pooled"], "runs/v23/decision.json W4 S32_diff pooled (W4 - W3)", "{:+.3f}")
    mac_ci("nbrLossDiff", v23["W5"]["S32_diff"]["pooled"], "runs/v23/decision.json W5 S32_diff pooled (W5 - W3)", "{:+.3f}")


# ----------------------------------------------------------------------------- Table 5: closed loop (Habitat Clean150)
def tab_hab():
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
    w6, wsrc = load("hab_clean150_w6/results.json")
    w6sr = None if w6 is None else float(np.mean(w6["S-32"]["sr_per_seed"]))
    w6spl = None if w6 is None else float(np.mean(w6["S-32"]["spl_per_seed"]))
    mac("cleanSrSim", PEND if w6sr is None else w6sr, wsrc + " S-32 sr_per_seed mean")
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{llcc}", "\\toprule",
         "Method & World model trained on & SR (\\%) $\\uparrow$ & SPL $\\uparrow$ \\\\", "\\midrule"]
    for lab, data, m, s, p, ps in PUB_CLEAN150:
        L.append(f"{lab} & {data} & {m:.2f} $\\pm$ {s:.2f} & {100 * p:.2f} $\\pm$ {100 * ps:.2f} \\\\")
    L += ["\\midrule",
          f"Path prior only & -- & {sr['PRIOR']:.2f} & {spl['PRIOR']:.2f} \\\\",
          f"\\method{{}} & real robots & {sr['S-32']:.2f} & {spl['S-32']:.2f} \\\\",
          f"\\method{{}} & real robots + MP3D & {f2(w6sr)} & {f2(w6spl)} \\\\",
          "\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{Closed-loop image-goal navigation} on Clean150 (150 tasks in 11 unseen Matterport3D "
          "buildings). Published results from InJePA~\\cite{injepa} (mean $\\pm$ SD over 3 seeds; SPL $\\times$100). Our agent "
          "is deterministic, so one run is shown.}",
          "\\label{tab:hab}", "\\end{table}"]
    write("tab_hab.tex", "\n".join(L) + "\n", f"runs/hab_clean150/results.json; {PUB_SRC_CLEAN150}; {wsrc}")


def misc():
    # paired test-item contrast that already exists: lattice planner + our world model minus the straight line
    v18 = json.load(open(RUNS / "v18" / "swap.json")); ev = json.load(open(RUNS / "v4" / "eval_matnwm.json"))
    for ds in (*DS4, "go_stanford"):
        assert v18[ds]["items_sha256"] == ev[ds]["items_sha256"], ds
        d = (np.asarray(v18[ds]["per_item_legacy_ate"]["W3"], float) - np.array(ev[ds]["per_item"]["E0_straight_train_speed"])[:, 0]) * LEG[ds]
        b = boot_draws(d, np.asarray(v18[ds]["traj"]), 10000)
        mac_ci(f"fullMinusLine{NM[ds]}", (float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))),
               "runs/v18/swap.json per_item_legacy_ate.W3 - runs/v4/eval_matnwm.json E0_straight_train_speed[:,0], trajectory-cluster bootstrap")
    for ds in DS4:
        it = json.load(open(RUNS / "v4" / "items_matnwm500" / f"{ds}.json"))
        mac(f"nWindows{NM[ds]}", it["n_windows"], f"runs/v4/items_matnwm500/{ds}.json n_windows", "{:,d}")
    lat, lsrc = load("arxiv_latency/latency.json")
    mac("latency", PEND if lat is None else lat["S-32"]["median_ms"], lsrc + " S-32.median_ms", "{:.0f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = params()
    tab_main(n)
    tab_wm(n)
    tab_select()
    tab_hab()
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
