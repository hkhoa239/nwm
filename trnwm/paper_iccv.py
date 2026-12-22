"""Generate every number and table of the ICCV draft (docs/iccv/) from result files and checkpoints; nothing is typed by hand.

Writes docs/iccv/generated/: numbers.tex (one \\N... macro per number used in the prose), tab_*.tex and provenance.json
(source file and key of every macro and table). Values published by other papers are transcribed in the PUB_* block
below together with their source table; an author must re-check them against the PDFs.

Results that do not exist yet are emitted as \\pending (red in the PDF):
  runs/iccv_test/test.json  -- the pre-registered test of S-32 and PRIOR on the frozen seed-0 MatNWM draw.
  Expected format: {ds: {"S-32": {"ate": legacy mean, "ate_m": metric mean}, "PRIOR": {...}}} for
  ds in recon, scand, sacson, tartan, go_stanford.

CPU only:  cd trnwm && CUDA_VISIBLE_DEVICES= ~/venvs/trnwm/bin/python -m trnwm.paper_iccv
"""
import os
import json
import re
from pathlib import Path

import numpy as np
import torch

from .config import CACHE, CKPT, RUNS
from .eval_simple import boot_draws
from .report_matnwm import MATNWM
from .wmdev import _cluster_boot, pair_acc

OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/docs/iccv/generated"))
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}          # MatNWM's waypoint spacing (its step units)
DS4 = ("recon", "scand", "sacson", "tartan")
NM = {"recon": "Recon", "scand": "Scand", "sacson": "Sacson", "tartan": "Tartan", "go_stanford": "Go"}
PEND = "\\pending{}"
MACROS, PROV = {}, {}

# ----------------------------------------------------------------------------- published values (transcribed)
# InJePA (arXiv 2610.23896v2) Table 2, "Closed loop navigation performance" on Clean150 (unseen MP3D scenes):
# SR (%) and ReachSPL (fraction), three-seed mean +- sample SD. Training data per InJePA Sec. 4.1.3.
PUB_CLEAN150 = [
    ("NoMaD~\\cite{nomad}", "real robots", 28.22, 1.39, 0.1895, 0.0159),
    ("RAE-NWM~\\cite{raenwm}", "MP3D", 13.33, 2.00, 0.0534, 0.0070),
    ("LWM-VJEPA~\\cite{lwm}", "MP3D", 42.44, 0.77, 0.3798, 0.0242),
    ("LWM-CroCo~\\cite{lwm}", "MP3D", 70.22, 1.02, 0.6780, 0.0075),
    ("InJePA-VJEPA~\\cite{injepa}", "MP3D", 65.33, 2.67, 0.6147, 0.0203),
]
PUB_SRC_CLEAN150 = "InJePA arXiv 2610.23896v2 Tab. 2 (re-read from the PDF text on 2026-12-22)"
# MatNWM (arXiv 2611.36153) Tab. 3: active parameters of its CDiT world model (M1 207.4M, M4/Monolithic 315.7M).
PUB_MATNWM_PARAMS = {"MatNWM: M1, 2 draws (2x2 NFE)": 207.4, "MatNWM: M4, 2 draws (2x2 NFE)": 315.7,
                     "MatNWM: Monolithic, 2 draws (2x2 NFE)": 315.7}


def mac(name, value, src, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = value if isinstance(value, str) else fmt.format(value)
    PROV["\\N" + name] = src


def write(name, text, src):
    (OUT / name).write_text(text)
    PROV[name] = src


def pooled_diff(res, a, b, dsets, n=5000):
    """Pooled (mean of per-dataset means) paired difference a - b with a trajectory-cluster bootstrap per dataset."""
    pts, draws = [], []
    for ds in dsets:
        d = np.asarray(res[ds][a], float) - np.asarray(res[ds][b], float)
        pts.append(d.mean()); draws.append(boot_draws(d, res[ds]["traj"], n))
    dr = np.mean(draws, 0)
    return float(np.mean(pts)), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))


def mac_ci(stem, v, src, fmt="{:+.2f}"):
    mac(stem, v[0], src, fmt); mac(stem + "Lo", v[1], src, fmt); mac(stem + "Hi", v[2], src, fmt)


# ----------------------------------------------------------------------------- parameters
def params():
    n = {}
    for k, p in (("res", RUNS / "v17" / "W3" / "residual.pt"), ("prior", RUNS / "v3" / "prior_speed" / "prior.pt"),
                 ("resSmall", RUNS / "v16" / "V2" / "residual.pt"), ("resOld", RUNS / "v2" / "residual" / "residual.pt")):
        sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
        n[k] = sum(v.numel() for kk, v in sd.items() if kk != "anchors" and v.dtype.is_floating_point)
    from transformers import Dinov2Model
    n["dino"] = sum(p.numel() for p in Dinov2Model.from_pretrained(str(CKPT / "dinov2-small")).parameters())
    from moge.model.v2 import MoGeModel
    mg = MoGeModel.from_pretrained(str(CKPT / "moge-2-vits-normal" / "model.pt"))
    n["moge"] = sum(p.numel() for p in mg.parameters())
    n["mogeNormal"] = sum(p.numel() for p in mg.normal_head.parameters())
    pca = np.load(CACHE / "pca.npz")
    n["pca"] = int(pca["mean"].size + pca["comp"].size)
    src = "checkpoints: runs/v17/W3, runs/v3/prior_speed, runs/v16/V2, data/checkpoints/{dinov2-small,moge-2-vits-normal}, cache/pca.npz"
    mac("ParamRes", n["res"] / 1e6, src, "{:.1f}"); mac("ParamResSmall", n["resSmall"] / 1e6, src, "{:.1f}")
    mac("ParamPrior", n["prior"] / 1e6, src, "{:.1f}")
    mac("ParamResOld", n["resOld"] / 1e6, "checkpoint runs/v2/residual/residual.pt (previous world model)", "{:.1f}")
    mac("ParamTrain", (n["res"] + n["prior"]) / 1e6, src, "{:.1f}")
    mac("ParamDino", n["dino"] / 1e6, src, "{:.1f}"); mac("ParamMoge", n["moge"] / 1e6, src, "{:.1f}")
    frozen = n["dino"] + n["moge"] + n["pca"]
    mac("ParamFrozen", frozen / 1e6, src, "{:.1f}")
    mac("ParamTotal", (frozen + n["res"] + n["prior"]) / 1e6, src, "{:.1f}")
    mac("ParamMogeNormal", n["mogeNormal"] / 1e6, src, "{:.1f}")
    mac("matParamLo", 207.4, "MatNWM Tab. 3", "{:.1f}"); mac("matParamHi", 315.7, "MatNWM Tab. 3", "{:.1f}")
    mac("ratioWmLo", 207.4e6 / n["res"], "MatNWM Tab. 3 / W3 checkpoint", "{:.0f}")
    mac("ratioWmHi", 315.7e6 / n["res"], "MatNWM Tab. 3 / W3 checkpoint", "{:.0f}")
    mac("ratioTrainLo", 207.4e6 / (n["res"] + n["prior"]), "MatNWM Tab. 3 / (W3 + prior checkpoints); Fig. 1b", "{:.0f}")
    mac("ratioTrainHi", 315.7e6 / (n["res"] + n["prior"]), "MatNWM Tab. 3 / (W3 + prior checkpoints); Fig. 1b", "{:.0f}")
    return n


# ----------------------------------------------------------------------------- Table 1: open-loop test protocol
def tab_test(n):
    ev = json.load(open(RUNS / "v4" / "eval_matnwm.json"))
    v18 = json.load(open(RUNS / "v18" / "swap.json"))
    tf = RUNS / "iccv_test" / "test.json"
    tst = json.load(open(tf)) if tf.exists() else None
    line_ours = {}
    for ds in ("recon", "sacson", "scand"):
        line_ours[ds] = float(np.array(ev[ds]["per_item"]["E0_straight_train_speed"])[:, 2].mean() / SP_MAT[ds])
    for ds in ("tartan", "go_stanford"):
        line_ours[ds] = float(np.array(ev[ds]["per_item"]["E0_straight_train_speed"])[:, 0].mean())
    full = {ds: (v18[ds]["summary"]["W3"]["ate_m"] / SP_MAT[ds] if ds in SP_MAT else v18[ds]["summary"]["W3"]["ate"])
            for ds in v18}
    for ds, v in full.items():
        mac(f"full{NM[ds]}", v, "runs/v18/swap.json summary.W3 (MatNWM units for recon/sacson/scand: ate_m / spacing; else legacy ate)")
        mac(f"line{NM[ds]}", line_ours[ds], "runs/v4/eval_matnwm.json per_item E0_straight_train_speed")
        d = v18[ds]["W3_minus_old_legacy_ate_cluster"]
        mac_ci(f"fullMinusOld{NM[ds]}", d, "runs/v18/swap.json W3_minus_old_legacy_ate_cluster (legacy units)")
    line = MATNWM["MatNWM: straight line, train-fit speed (no model)"]
    mac("popDiffMax", max(abs(line_ours[d] - line[{"recon": 0, "sacson": 1, "scand": 3}[d]]) for d in SP_MAT),
        "our straight line vs MatNWM Tab. 2 straight line")

    def ours(key):
        if tst is None:
            return {ds: None for ds in ("recon", "sacson", "scand", "tartan", "go_stanford")}
        return {ds: (tst[ds][key]["ate_m"] / SP_MAT[ds] if ds in SP_MAT else tst[ds][key]["ate"]) for ds in tst}
    s32, pri = ours("S-32"), ours("PRIOR")
    for ds in ("recon", "sacson", "scand", "tartan", "go_stanford"):
        mac(f"sTest{NM[ds]}", PEND if s32[ds] is None else s32[ds], str(tf) if tst else "PENDING: runs/iccv_test/test.json")
    f = lambda v: PEND if v is None else f"{v:.2f}"
    tr = f"{(n['res'] + n['prior']) / 1e6:.1f}M"
    rows = [("Straight line, train speed~\\cite{matnwm}", "0", f"{line[0]:.2f}", f"{line[1]:.2f}", f"{line[3]:.2f}", "--", "--"),
            ("Straight line, train speed (our draw)", "0", f(line_ours["recon"]), f(line_ours["sacson"]), f(line_ours["scand"]),
             f(line_ours["tartan"]), f(line_ours["go_stanford"]))]
    for k, lab in (("MatNWM: M1, 2 draws (2x2 NFE)", "MatNWM M1, 2$\\times$2 NFE"), ("MatNWM: M4, 2 draws (2x2 NFE)", "MatNWM M4, 2$\\times$2 NFE"),
                   ("MatNWM: Monolithic, 2 draws (2x2 NFE)", "MatNWM Mono., 2$\\times$2 NFE")):
        v = MATNWM[k]
        rows.append((lab + "~\\cite{matnwm}", f"{PUB_MATNWM_PARAMS[k]:.1f}M", f"{v[0]:.2f}", f"{v[1]:.2f} ({v[2]:.2f})", f"{v[3]:.2f}", "--", "--"))
    rows += [("\\midrule Ours: prior only (top-1 path)", f"{n['prior'] / 1e6:.1f}M", f(pri["recon"]), f(pri["sacson"]), f(pri["scand"]),
              f(pri["tartan"]), f(pri["go_stanford"])),
             ("Ours: lattice planner + our WM", tr, f(full["recon"]), f(full["sacson"]), f(full["scand"]), f(full["tartan"]), f(full["go_stanford"])),
             ("\\textbf{\\method{} (S-32)}", tr, f(s32["recon"]), f(s32["sacson"]), f(s32["scand"]), f(s32["tartan"]), f(s32["go_stanford"]))]
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{lrccccc}", "\\toprule",
         "Planner & Params & RECON & SACSoN (cal.) & SCAND & TartanDrive & GO Stanford$^\\ast$ \\\\", "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{Open-loop planning on MatNWM's protocol} (ATE, lower is better; 500 items per dataset, goal 8 steps ahead, "
          "mean of 3 evaluation seeds). RECON, SACSoN and SCAND are in MatNWM's step units (0.25/0.255/0.36\\,m); TartanDrive and GO Stanford "
          "in NWM's step units. MatNWM rows are published values on its own item draw, which is not released; ours use a draw made by the "
          "same rule and frozen before any model was run, so the comparison is indirect (the two straight lines agree within \\NpopDiffMax). "
          "SACSoN: MatNWM's speed-calibrated value in brackets; our planners always use training-data speeds. Params: trainable parameters "
          "(ours: world model and path prior; frozen DINOv2-S and MoGe-2 add \\NParamFrozen M) and, for MatNWM, the active parameters of its "
          "world model as reported in its Tab.~3. $^\\ast$GO Stanford is a robot not seen in training. One training seed.}",
          "\\label{tab:test}", "\\end{table*}"]
    write("tab_test.tex", "\n".join(L) + "\n", "runs/v4/eval_matnwm.json; runs/v18/swap.json; MatNWM Tab. 2-3 (report_matnwm.MATNWM); "
          + ("runs/iccv_test/test.json" if tst else "S-32 and PRIOR rows PENDING"))


# ----------------------------------------------------------------------------- Table 2: world-model design (dev)
def tab_wm(n):
    V16 = RUNS / "v16"
    names = ["T", "V0", "V1", "V2", "W1", "W2", "W3"]
    ev = {k: (dict(np.load(V16 / "eval" / f"{k}.npz")), json.load(open(V16 / "eval" / f"{k}.json"))) for k in names}
    zs = {ds: dict(np.load(V16 / "devcache" / f"{ds}.npz")) for ds in DS4}
    cols = ("recon", "sacson_cal", "scand")

    def s1(k, key="all"):
        return float(np.mean([ev[k][1][f"{ds}/S1"][key] for ds in DS4]))

    def p0b(k):
        return float(np.mean([_cluster_boot(*pair_acc(ev[k][0][f"{ds}/rank_uni"][:, :7], z["dist_goal"]), z["traj"])[0] for ds, z in zs.items()]))
    ceil = float(np.mean([_cluster_boot(*pair_acc(z["sims_R0"], z["dist_goal"]), z["traj"])[0] for z in zs.values()]))
    mac("ceilAlong", ceil, "runs/v16/devcache sims_R0 (true future features), along-track pair accuracy pooled")
    a_t = ev["T"][0]
    for tag, nm in (("base", "Base"), ("sky", "Sky")):
        v = [float(a_t[f"{ds}/cov0c_{tag}"].mean()) for ds in DS4]
        mac(f"cov{nm}Lo", 100 * min(v), "runs/v16/eval/T.npz cov0c_" + tag, "{:.0f}")
        mac(f"cov{nm}Hi", 100 * max(v), "runs/v16/eval/T.npz cov0c_" + tag, "{:.0f}")
    mac("copyErr", s1("T", "copy_all"), "runs/v16/eval/T.json */S1 copy_all, mean over 4 datasets", "{:.3f}")
    lab = {"T": ("Exact transport only", "0"), "V0": ("+ residual, hard", n["resSmall"]), "V1": ("+ soft residual (Eq.~\\ref{eq:residual})", n["resSmall"]),
           "V2": ("+ sky at infinity", n["resSmall"]), "W1": ("+ pose-ranking loss", n["resSmall"]), "W2": ("+ capacity (no ranking loss)", n["res"]),
           "W3": ("\\textbf{+ capacity and ranking loss (\\method)}", n["res"])}
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{lrcccccc}", "\\toprule",
         " & & Prediction & Along-track & \\multicolumn{4}{c}{Planning ATE on dev items $\\downarrow$} \\\\ \\cmidrule(lr){5-8}",
         "World model & Params & error $\\downarrow$ & ranking $\\uparrow$ & RECON & SACSoN (cal.) & SCAND & pooled \\\\", "\\midrule",
         f"Copy the current features & 0 & {s1('T', 'copy_all'):.3f} & -- & -- & -- & -- & -- \\\\",
         "Sampler's prior mean, no world model & 0 & -- & -- & " + " & ".join(f"{np.mean(a_t[f'{c}/prior_mean']):.2f}" for c in cols)
         + f" & {np.mean([np.mean(a_t[f'{c}/prior_mean']) for c in cols]):.2f} \\\\", "\\midrule"]
    pooled = {}
    for k in names:
        a = ev[k][0]
        pooled[k] = float(np.mean([a[f"{c}/ate"].mean() for c in cols]))
        pm = lab[k][1]
        pm = "0" if pm == "0" else f"{pm / 1e6:.1f}M"
        L.append(f"{lab[k][0]} & {pm} & {s1(k):.3f} & {p0b(k):.2f} & " + " & ".join(f"{a[f'{c}/ate'].mean():.2f}" for c in cols) + f" & {pooled[k]:.2f} \\\\")
        kn = {"T": "T", "V0": "Hard", "V1": "Soft", "V2": "Sky", "W1": "Rank", "W2": "Cap", "W3": "Ours"}[k]
        mac(f"devAte{kn}", pooled[k], f"runs/v16/eval/{k}.npz mean over recon, sacson_cal, scand of */ate")
        mac(f"predErr{kn}", s1(k), f"runs/v16/eval/{k}.json */S1 all, mean over 4 datasets", "{:.3f}")
        mac(f"alongAcc{kn}", p0b(k), f"runs/v16/eval/{k}.npz rank_uni + devcache dist_goal, pooled pair accuracy")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{World-model design} on held-out training trajectories (dev; never test data). Rows add one change at a time "
          "to the row above, except that the ranking loss and the capacity increase are each applied to the sky model, and the last row "
          "combines both. Prediction error: cosine distance of "
          "the predicted to the true future features (non-robot cells, 2--16 steps ahead, mean of four datasets). Along-track ranking: how often the "
          "prediction at the true pose ranks a nearer real frame above a farther one along the path (chance 0.5; true features reach "
          "\\NceilAlong). Planning ATE: the world model as the only scorer in a re-implementation of MatNWM's planner (120 sampled "
          "candidates), MatNWM step units, mean of 3 evaluation seeds; SACSoN speed-calibrated.}",
          "\\label{tab:wm}", "\\end{table*}"]
    write("tab_wm.tex", "\n".join(L) + "\n", "runs/v16/eval/{T,V0,V1,V2,W1,W2,W3}.{npz,json}; runs/v16/devcache")
    # contrasts reported in the text (pre-registered rules: proposal/wm_prediction_plan.md, wm_prediction_plan_v17.md)
    for k, ref, nm in (("V1", "V0", "SoftHard"), ("W3", "V2", "OursSky")):
        a, b = ev[k][0], ev[ref][0]
        pts, draws = [], []
        for c in cols:
            ds = "sacson" if c == "sacson_cal" else c
            d = a[f"{c}/ate"].mean(0) - b[f"{c}/ate"].mean(0)
            p, dr = _cluster_boot(d, np.ones_like(d), a[f"{ds}/traj"]); pts.append(p); draws.append(dr)
        dr = np.mean(draws, 0)
        mac_ci(f"dev{nm}", (float(np.mean(pts)), float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))),
               f"runs/v16/eval/{k}.npz - {ref}.npz pooled over recon/scand/sacson_cal, trajectory-cluster bootstrap")
    d_sac = ev["V1"][0]["sacson_cal/ate"].mean() - ev["V0"][0]["sacson_cal/ate"].mean()
    mac("devSoftSacson", d_sac, "runs/v16/eval V1 - V0 sacson_cal/ate")
    mac("devPriorMeanScand", float(np.mean(a_t["scand/prior_mean"])), "runs/v16/eval/T.npz scand/prior_mean")
    mac("devOursScand", float(ev["W3"][0]["scand/ate"].mean()), "runs/v16/eval/W3.npz scand/ate")
    rise = max(ev["W3"][1][f"{ds}/S1"]["all"] / ev["W2"][1][f"{ds}/S1"]["all"] - 1 for ds in DS4)
    mac("rankErrRise", 100 * rise, "runs/v16/eval W3 vs W2 */S1 all, largest relative rise", "{:.0f}")


# ----------------------------------------------------------------------------- Table 3: candidate-set size (dev)
def tab_k():
    res = json.load(open(RUNS / "v19" / "dev.json"))
    dec = json.load(open(RUNS / "v19" / "dev_decision.json"))
    rows = [("Prior, top path", "PRIOR"), ("S-8", "S-8"), ("S-16", "S-16"), ("\\textbf{S-32 (ours)}", "S-32"), ("S-64", "S-64"),
            ("Lattice + our WM", "FULL")]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lccccc}", "\\toprule",
         "Planner & RECON & SCAND & SACSoN & Tartan & pooled \\\\", "\\midrule"]
    mname = {"PRIOR": "kPrior", "S-8": "kSeight", "S-16": "kSsixteen", "S-32": "kSthirtytwo", "S-64": "kSsixtyfour", "FULL": "kFull"}
    for lab, k in rows:
        m = [float(np.mean(res[ds][k])) for ds in DS4]
        L.append(f"{lab} & " + " & ".join(f"{v:.2f}" for v in m) + f" & {np.mean(m):.2f} \\\\")
        mac(mname[k], float(np.mean(m)), "runs/v19/dev.json, mean of per-dataset means (legacy units)")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{How many candidates should the world model judge?} Dev ATE (NWM step units, lower is better) when the world model "
          "picks among the prior's $K$ most probable paths (S-$K$), 300 dev items per dataset. $K$ was selected on the first half of the "
          "items. The path prior was trained on all training trajectories, including these, so absolute values are optimistic for every row.}",
          "\\label{tab:k}", "\\end{table}"]
    write("tab_k.tex", "\n".join(L) + "\n", "runs/v19/dev.json; runs/v19/dev_decision.json")
    mac("kStar", dec["K_star"], "runs/v19/dev_decision.json K_star", "{:d}")
    mac_ci("nonInfV", dec["pooled"], "runs/v19/dev_decision.json pooled (S-32 - FULL, last 150 items)", "{:+.3f}")
    # replication on fresh dev draws
    r20 = json.load(open(RUNS / "v20" / "dev.json")); r22 = json.load(open(RUNS / "v22" / "dev.json"))
    mac_ci("fullDiffVtw", pooled_diff(r20, "S-32", "FULL", DS4), "runs/v20/dev.json S-32 - FULL pooled, cluster bootstrap", "{:+.3f}")
    mac_ci("fullDiffVtt", pooled_diff(r22, "S-32", "FULL", DS4), "runs/v22/dev.json S-32 - FULL pooled, cluster bootstrap", "{:+.3f}")
    mac_ci("priorDiffVn", pooled_diff(res, "S-32", "PRIOR", DS4), "runs/v19/dev.json S-32 - PRIOR pooled, cluster bootstrap", "{:+.3f}")
    mac_ci("priorDiffVtt", pooled_diff(r22, "S-32", "PRIOR", DS4), "runs/v22/dev.json S-32 - PRIOR pooled, cluster bootstrap", "{:+.3f}")
    mac("nScandVtt", len(r22["scand"]["S-32"]), "runs/v22/dev.json scand item count", "{:d}")
    mac("nTartanVtt", len(r22["tartan"]["S-32"]), "runs/v22/dev.json tartan item count", "{:d}")


# ----------------------------------------------------------------------------- Table 4: direction vs distance (dev)
def tab_diag():
    d = json.load(open(RUNS / "v21" / "diag.json"))
    sets = ("v19", "v20")

    def pa(s, fam, mag):
        return float(np.mean([np.mean([d[s]["per_ds"][ds]["Q2_pair_acc"][f"{fam}-{mag}"], d[s]["per_ds"][ds]["Q2_pair_acc"][f"{fam}+{mag}"]])
                              for ds in DS4]))
    c = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{1.5pt}", "\\begin{tabular}{lcc}", "\\toprule",
         " & Dev draw A & Dev draw B \\\\", "\\midrule",
         "\\multicolumn{3}{l}{\\emph{Pair accuracy of the world-model score (true vs.\\ perturbed end pose)}} \\\\",
         "\\quad along track, $\\pm$0.5\\,m & " + " & ".join(f"{pa(s, 'along', '0.5'):.2f}" for s in sets) + " \\\\",
         "\\quad across track, $\\pm$0.5\\,m & " + " & ".join(f"{pa(s, 'cross', '0.5'):.2f}" for s in sets) + " \\\\",
         "\\quad heading, $\\pm$10$^\\circ$ & " + " & ".join(f"{pa(s, 'yaw', '10'):.2f}" for s in sets) + " \\\\",
         "\\quad across $-$ along & " + " & ".join(c(d[s]["pooled"]["pa_cross_minus_along_0.5"]) for s in sets) + " \\\\",
         "\\midrule",
         "\\multicolumn{3}{l}{\\emph{S-64 vs.\\ S-32 on items where the pick changes}} \\\\",
         "\\quad share of items & " + " & ".join(f"{100 * np.mean([d[s]['per_ds'][ds]['frac_switched'] for ds in DS4]):.0f}\\%" for s in sets) + " \\\\",
         "\\quad $\\Delta|$along-track error$|$ (m) & " + " & ".join(c(d[s]["pooled"]["dalong_sw"]) for s in sets) + " \\\\",
         "\\quad $\\Delta|$cross-track error$|$ (m) & " + " & ".join(c(d[s]["pooled"]["dcross_sw"]) for s in sets) + " \\\\",
         "\\midrule",
         "\\multicolumn{3}{l}{\\emph{S-64 $-$ S-32 ATE with other scores}} \\\\",
         "\\quad our world model & " + " & ".join(c(d[s]["pooled"]["gap_s"]) for s in sets) + " \\\\",
         "\\quad co-visible cells only & " + " & ".join(c(d[s]["pooled"]["gap_cov"]) for s in sets) + " \\\\",
         "\\quad transport only, no residual & " + " & ".join(c(d[s]["pooled"]["gap_geo"]) for s in sets) + " \\\\",
         "\\midrule",
         "\\multicolumn{3}{l}{\\emph{S-32 $-$ prior's top-1 path, absolute end error (m)}} \\\\",
         "\\quad along track & " + " & ".join(c(d[s]["pooled"]["q3_along"]) for s in sets) + " \\\\",
         "\\quad across track & " + " & ".join(c(d[s]["pooled"]["q3_cross"]) for s in sets) + " \\\\",
         "\\bottomrule", "\\end{tabular}",
         "\\caption{\\textbf{The world model judges direction better than distance.} Pooled over four datasets with 95\\% trajectory-cluster "
         "bootstrap intervals; draw A is the dev set of Table~\\ref{tab:k}, draw B a fresh replication set. Pre-registered diagnostic.}",
         "\\label{tab:diag}", "\\end{table}"]
    write("tab_diag.tex", "\n".join(L) + "\n", "runs/v21/diag.json (pre-registered in proposal/diag_v21.md)")
    for s, nm in (("v19", "A"), ("v20", "B")):
        mac(f"paAlong{nm}", pa(s, "along", "0.5"), "runs/v21/diag.json Q2_pair_acc along +-0.5 m, mean of 4 datasets")
        mac(f"paCross{nm}", pa(s, "cross", "0.5"), "runs/v21/diag.json Q2_pair_acc cross +-0.5 m, mean of 4 datasets")
        mac(f"paYaw{nm}", pa(s, "yaw", "10"), "runs/v21/diag.json Q2_pair_acc yaw +-10 deg, mean of 4 datasets")
        mac_ci(f"amc{nm}", d[s]["pooled"]["along_minus_cross_sw"], "runs/v21/diag.json pooled along_minus_cross_sw (m)")
        mac(f"switch{nm}", 100 * np.mean([d[s]["per_ds"][ds]["frac_switched"] for ds in DS4]),
            "runs/v21/diag.json frac_switched, mean of 4 datasets", "{:.0f}")
        mac(f"massTail{nm}", 100 * np.mean([d[s]["per_ds"][ds]["prior_mass_rank33_64"] for ds in DS4]),
            "runs/v21/diag.json prior_mass_rank33_64, mean of 4 datasets", "{:.0f}")
        mac(f"geoKsixtyfourRecon{nm}", d[s]["per_ds"]["recon"]["S_ate_by_scorer"]["s_geo"]["64"], "runs/v21/diag.json recon S_ate_by_scorer s_geo 64")
    mac("repDiff", d["reproduction_max_abs_diff"], "runs/v21/diag.json reproduction_max_abs_diff", "{:.1e}")


# ----------------------------------------------------------------------------- Table 5: closed loop (Habitat)
def tab_hab():
    H, C = RUNS / "hab_pilot", RUNS / "hab_clean150"
    tasks = json.load(open(H / "dev_tasks.json"))["tasks"]
    keys = [str(t["task_index"]) for t in tasks]; grp = np.array([t["scene_id"] for t in tasks])
    mac("pilotN", len(keys), "runs/hab_pilot/dev_tasks.json", "{:d}")
    mac("pilotScenes", len(set(grp)), "runs/hab_pilot/dev_tasks.json scene_id", "{:d}")
    pil = {}
    for a in ("RANDOM", "E1", "PRIOR", "S-32"):
        R = json.load(open(H / f"episodes_{a}.json"))
        col = lambda f: np.array([float(R[k][f]) for k in keys])
        sr, spl = col("success"), col("spl")
        b = boot_draws(sr, grp)
        pil[a] = (100 * sr.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5), 100 * spl.mean(), col("collisions").mean())
        nm = {"RANDOM": "Random", "E1": "Eone", "PRIOR": "Prior", "S-32": "Ours"}[a]
        mac(f"pilotSr{nm}", pil[a][0], f"runs/hab_pilot/episodes_{a}.json success", "{:.1f}")
        mac(f"pilotColl{nm}", pil[a][4], f"runs/hab_pilot/episodes_{a}.json collisions", "{:.0f}")
    mac("pilotGeo", float(np.mean([t["initial_geodesic_distance_m"] for t in tasks])), "runs/hab_pilot/dev_tasks.json initial_geodesic_distance_m")
    cal = json.load(open(H / "calib.json"))
    mac("depthScale", cal["depth_scale"], "runs/hab_pilot/calib.json depth_scale", "{:.3f}")
    res = json.load(open(C / "results.json"))
    sr = {a: res[a]["sr_per_seed"][0] for a in ("S-32", "PRIOR")}; spl = {a: res[a]["spl_per_seed"][0] for a in ("S-32", "PRIOR")}
    mac("cleanSrOurs", sr["S-32"], "runs/hab_clean150/results.json S-32 sr_per_seed[0]")
    mac("cleanSrPrior", sr["PRIOR"], "runs/hab_clean150/results.json PRIOR sr_per_seed[0]")
    mac("cleanSplOurs", spl["S-32"], "runs/hab_clean150/results.json S-32 spl_per_seed[0]")
    mac_ci("cleanDiff", [100 * x for x in res["S32_minus_PRIOR_success"]], "runs/hab_clean150/results.json S32_minus_PRIOR_success (x100)")
    e0 = json.load(open(C / "episodes_S-32_s0.json")); e1 = json.load(open(C / "episodes_S-32_s1.json"))
    common = [k for k in e1 if k in e0]
    mac("detN", len(common), "runs/hab_clean150/episodes_S-32_s{0,1}.json common tasks", "{:d}")
    mac("detSame", sum(e0[k]["actions"] == e1[k]["actions"] for k in common), "identical action strings, seeds 0 and 1", "{:d}")
    pub = {r[0]: r for r in PUB_CLEAN150}
    mac("nomadSr", pub["NoMaD~\\cite{nomad}"][2], PUB_SRC_CLEAN150); mac("raeSr", pub["RAE-NWM~\\cite{raenwm}"][2], PUB_SRC_CLEAN150)
    mac("lwmSr", pub["LWM-CroCo~\\cite{lwm}"][2], PUB_SRC_CLEAN150); mac("injepaSr", pub["InJePA-VJEPA~\\cite{injepa}"][2], PUB_SRC_CLEAN150)
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llcc}", "\\toprule",
         "Method & Trained on & SR (\\%) $\\uparrow$ & SPL $\\uparrow$ \\\\", "\\midrule",
         "\\multicolumn{4}{l}{\\emph{(a) Clean150: 150 tasks in 11 unseen MP3D buildings}} \\\\"]
    for lab, data, m, s, p, ps in PUB_CLEAN150:
        L.append(f"{lab} & {data} & {m:.2f} $\\pm$ {s:.2f} & {100 * p:.2f} $\\pm$ {100 * ps:.2f} \\\\")
    L += [f"Ours: prior only & real robots & {sr['PRIOR']:.2f} & {spl['PRIOR']:.2f} \\\\",
          f"\\textbf{{\\method{{}} (S-32)}} & real robots & {sr['S-32']:.2f} & {spl['S-32']:.2f} \\\\", "\\midrule",
          f"\\multicolumn{{4}}{{l}}{{\\emph{{(b) Dev pilot: {len(keys)} tasks in {len(set(grp))} other buildings, 95\\% CI}}}} \\\\"]
    for a, lab in (("RANDOM", "Random actions"), ("E1", "Keypoint goal pose only"), ("PRIOR", "Ours: prior only"), ("S-32", "\\textbf{\\method{} (S-32)}")):
        v = pil[a]
        L.append(f"{lab} & real robots & {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}] & {v[3]:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{\\textbf{Closed-loop image-goal navigation in Habitat}, 200 steps of 0.25\\,m or 15$^\\circ$, success within 1\\,m "
          "(geodesic). (a)~Published rows are InJePA's runs~\\cite{injepa} (mean $\\pm$ SD over 3 seeds; SPL is its ReachSPL $\\times$100); "
          "we did not re-run them. Ours: one evaluation seed; the agent is deterministic (\\NdetSame{} of \\NdetN{} episodes of a second seed "
          "repeat the first action for action). Neither of our models saw simulator data. (b)~Our pre-registered pilot on dev buildings; "
          "interval: bootstrap over buildings.}",
          "\\label{tab:hab}", "\\end{table}"]
    write("tab_hab.tex", "\n".join(L) + "\n", f"runs/hab_pilot/episodes_*.json; runs/hab_clean150/results.json; {PUB_SRC_CLEAN150}")


def followups():
    """Pre-registered follow-ups that failed (reported in the text): P2 distance band (v22), distance-focused training (v23)."""
    v22 = json.load(open(RUNS / "v22" / "dev_decision.json"))
    mac_ci("bandMinusS", v22["vs_S32_second_half"]["pooled"], "runs/v22/dev_decision.json vs_S32_second_half pooled (P2a-16 - S-32)", "{:+.3f}")
    v23 = json.load(open(RUNS / "v23" / "decision.json"))
    mac_ci("alongLossDiff", v23["W4"]["S32_diff"]["pooled"], "runs/v23/decision.json W4 S32_diff pooled (W4 - W3)", "{:+.3f}")
    mac_ci("nbrLossDiff", v23["W5"]["S32_diff"]["pooled"], "runs/v23/decision.json W5 S32_diff pooled (W5 - W3)", "{:+.3f}")
    # best published MatNWM world-model value per column (no-model, oracle and same-recipe DINO-Reg rows excluded)
    wm = [v for k, v in MATNWM.items() if not any(s in k for s in ("no model", "oracle", "random", "DINO-Reg"))]
    mac("matBestRecon", min(v[0] for v in wm), "MatNWM Tab. 2, min over its world-model rows")
    mac("matBestSacsonCal", min(v[2] for v in wm if v[2] is not None), "MatNWM Tab. 2, min over its world-model rows (speed-calibrated)")
    mac("matBestScand", min(v[3] for v in wm), "MatNWM Tab. 2, min over its world-model rows")
    mac("matLineScand", MATNWM["MatNWM: straight line, train-fit speed (no model)"][3], "MatNWM Tab. 2 straight line, SCAND")
    mac("matLatLo", 0.91, "MatNWM Tab. 3 latency, M1 1 NFE (s)"); mac("matLatHi", 53.2, "MatNWM Tab. 3 latency, M4 49 NFE (s)", "{:.1f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    followups()
    n = params()
    tab_test(n)
    tab_wm(n)
    tab_k()
    tab_diag()
    tab_hab()
    lines = ["% GENERATED by python -m trnwm.paper_iccv -- do not edit. Provenance: provenance.json"]
    lines += ["\\xspaceaddexceptions{]\\}\\%$}"]           # no space before these after a number
    lines += [f"\\newcommand{{\\N{k}}}{{{v}\\xspace}}" for k, v in sorted(MACROS.items())]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    json.dump(PROV, open(OUT / "provenance.json", "w"), indent=1, sort_keys=True)
    print(f"[paper_iccv] {len(MACROS)} macros, {sum(1 for v in MACROS.values() if v == PEND)} pending; tables: "
          + ", ".join(sorted(k for k in PROV if k.endswith('.tex'))))


if __name__ == "__main__":
    main()
