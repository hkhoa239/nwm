"""Generate every number and table of the IJCAI draft (docs/ijcai/) from the result files, never by hand.

Writes docs/ijcai/generated/: numbers.tex (one \\newcommand per number used in the prose), tab_*.tex, provenance.json
(source file and key of every macro and table). MatNWM values are transcribed from MatNWM (arXiv 2611.36153) Tab. 2 and
Tab. 3 and were checked against the PDF text on 2026-12-12.

python -m trnwm.paper_tables
"""
import os
import json
import re
from pathlib import Path

import numpy as np
import torch

from .config import RUNS
from .eval_items import Index
from .matnwm_tables import cluster_boot
from .report_matnwm import MATNWM

OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/docs/ijcai/generated"))
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}
OWN_SP = {"tartan": 0.72, "go_stanford": 0.12}
DS4 = ("recon", "scand", "sacson", "tartan")
SHORT = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDr.", "go_stanford": "GO Stanf."}
MACROS, PROV = {}, {}


def mac(name, value, src, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = fmt.format(value) if not isinstance(value, str) else value
    PROV["\\N" + name] = src


def boot(d, n=10000):
    d = np.asarray(d, float); rng = np.random.default_rng(0); m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ci(v, nd=2, star=True):
    s = f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]"
    return s + ("$^\\ast$" if star and (v[1] > 0 or v[2] < 0) else "")


def write(name, text, src):
    (OUT / name).write_text(text); PROV[name] = src


def params():
    n = {}
    for k, p in (("residual", RUNS / "v2" / "residual" / "residual.pt"), ("prior", RUNS / "v3" / "prior_speed" / "prior.pt"),
                 ("varhead", RUNS / "v11" / "varhead.pt")):
        sd = torch.load(p, map_location="cpu")["model"]
        n[k] = sum(v.numel() for kk, v in sd.items() if kk != "anchors" and v.dtype.is_floating_point)
    mac("ParamResidual", n["residual"] / 1e6, "checkpoint runs/v2/residual/residual.pt")
    mac("ParamPrior", n["prior"] / 1e6, "checkpoint runs/v3/prior_speed/prior.pt (excluding the anchor buffer)")
    mac("ParamVarHead", n["varhead"] / 1e3, "checkpoint runs/v11/varhead.pt", "{:.0f}")
    mac("ParamArgmax", (n["residual"] + n["prior"]) / 1e6, "residual + prior checkpoints")
    mac("ParamMain", (n["residual"] + n["prior"] + n["varhead"]) / 1e6, "residual + prior + variance head checkpoints")
    mac("matParamLo", 207.4, "MatNWM Tab. 3 (M1 params, M)", "{:.1f}"); mac("matParamHi", 315.7, "MatNWM Tab. 3 (Monolithic/M4 params, M)", "{:.1f}")
    mac("paramRatioLo", 207.4e6 / (n["residual"] + n["prior"]), "MatNWM Tab. 3 / our checkpoints", "{:.0f}")
    mac("paramRatioHi", 315.7e6 / (n["residual"] + n["prior"]), "MatNWM Tab. 3 / our checkpoints", "{:.0f}")
    return n


# ----------------------------------------------------------------------------- Table 1: test protocol
def main_table(n):
    ev = json.load(open(RUNS / "v4" / "eval_matnwm.json")); src = "runs/v4/eval_matnwm.json per_item[...][:,2] (metric ATE) / MatNWM spacing"
    ours = {}
    for ds in ("recon", "sacson", "scand"):
        pi = ev[ds]["per_item"]
        ours[ds] = {k: float(np.array(pi[k])[:, 2].mean() / SP_MAT[ds]) for k in ("B_v3_selected", "E0_straight_train_speed")}
        nm = {"recon": "Recon", "sacson": "Sacson", "scand": "Scand"}[ds]
        mac(f"v{nm}", ours[ds]["B_v3_selected"], src); mac(f"line{nm}", ours[ds]["E0_straight_train_speed"], src)
        mac(f"ratio{nm}", ours[ds]["B_v3_selected"] / ours[ds]["E0_straight_train_speed"], src)
    for ds, nm in (("tartan", "Tartan"), ("go_stanford", "Go")):
        pi = ev[ds]["per_item"]
        mac(f"v{nm}", float(np.array(pi["B_v3_selected"])[:, 0].mean()), "runs/v4/eval_matnwm.json legacy ATE (NWM spacing)")
        mac(f"line{nm}", float(np.array(pi["E0_straight_train_speed"])[:, 0].mean()), "runs/v4/eval_matnwm.json legacy ATE (NWM spacing)")
    M4 = MATNWM["MatNWM: M4, 2 draws (2x2 NFE)"]; line = MATNWM["MatNWM: straight line, train-fit speed (no model)"]
    mac("matRatioRecon", M4[0] / line[0], "MatNWM Tab. 2: M4 2x2 / straight line")
    mac("matRatioSacsonCal", M4[2] / line[2], "MatNWM Tab. 2: M4 2x2 (SACSoN-cal.) / straight line")
    mac("matRatioScand", M4[3] / line[3], "MatNWM Tab. 2: M4 2x2 / straight line")
    mac("popDiffMax", max(abs(ours[d]["E0_straight_train_speed"] - line[{"recon": 0, "sacson": 1, "scand": 3}[d]]) for d in ours),
        "our straight line vs MatNWM Tab. 2 straight line")
    r2 = json.load(open(RUNS / "v9" / "r2.json"))["r2"]
    cb = r2["scand"]["vs_line"]["cluster_pooled"]
    mac("scandClusterLo", cb[1], "runs/v9/r2.json r2.scand.vs_line.cluster_pooled (NWM spacing)", "{:+.2f}")
    mac("scandClusterHi", cb[2], "runs/v9/r2.json r2.scand.vs_line.cluster_pooled (NWM spacing)", "{:+.2f}")
    mac("scandTraj", cb[3], "runs/v9/r2.json cluster count", "{:d}")
    rows = [("Straight line, train-fit speed~\\cite{matnwm}", "0", line[0], f"{line[1]:.2f}", line[3]),
            ("Straight line, train-fit speed (our draw)", "0", ours["recon"]["E0_straight_train_speed"], f"{ours['sacson']['E0_straight_train_speed']:.2f}", ours["scand"]["E0_straight_train_speed"])]
    for k, lab, p in (("MatNWM: M1, 2 draws (2x2 NFE)", "MatNWM M1, 2$\\times$2 NFE~\\cite{matnwm}", "207.4M"),
                      ("MatNWM: M4, 2 draws (2x2 NFE)", "MatNWM M4, 2$\\times$2 NFE~\\cite{matnwm}", "315.7M"),
                      ("MatNWM: Monolithic, 2 draws (2x2 NFE)", "MatNWM Monolithic, 2$\\times$2~\\cite{matnwm}", "315.7M")):
        v = MATNWM[k]; rows.append((lab, p, v[0], f"{v[1]:.2f} ({v[2]:.2f})", v[3]))
    rows.append(("TR-NWM, argmax planner (ours)", f"{(n['residual'] + n['prior']) / 1e6:.2f}M", ours["recon"]["B_v3_selected"],
                 f"{ours['sacson']['B_v3_selected']:.2f}", ours["scand"]["B_v3_selected"]))
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrccc}", "\\toprule",
         "Planner & Params & RECON & SACSoN (cal.) & SCAND \\\\", "\\midrule"]
    for lab, p, a, b, c in rows:
        L.append(f"{lab} & {p} & {a:.2f} & {b} & {c:.2f} \\\\")
    S = RUNS / "v14" / "matnwm500"
    br = {d: float(np.load(S / f"eval_{d}.npz", allow_pickle=True)["m_BR"][:, 2].mean() / SP_MAT[d]) for d in ("recon", "sacson", "scand")}
    for d, nm in (("recon", "Recon"), ("sacson", "Sacson"), ("scand", "Scand")):
        mac(f"br{nm}", br[d], f"runs/v14/matnwm500/eval_{d}.npz m_BR[:,2] / MatNWM spacing (not pre-registered)")
    L += [f"\\textbf{{TR-NWM, Bayes-risk planner (ours)}}$^\\dagger$ & {(n['residual'] + n['prior'] + n['varhead']) / 1e6:.2f}M & {br['recon']:.2f} & {br['sacson']:.2f} & {br['scand']:.2f} \\\\",
          "\\bottomrule", "\\end{tabular}",
          "\\caption{Open-loop planning ATE (lower is better) under MatNWM's protocol (500 items per dataset, goal 8 steps ahead, mean "
          "of 3 evaluation seeds), in MatNWM's step units (0.25/0.255/0.36\\,m). MatNWM rows are published values on its own, "
          "unreleased item draw; ours use a draw made by the same rule, so the comparison is indirect (the straight lines agree within "
          "\\NpopDiffMax). SACSoN: MatNWM's speed-calibrated value in brackets; our planners always use training-data speeds. "
          "$^\\dagger$Not pre-registered on these items; its pre-registered test on a fresh draw is Table~\\ref{tab:e10}. One training seed.}",
          "\\label{tab:main}", "\\end{table*}"]
    write("tab_main.tex", "\n".join(L) + "\n", "runs/v4/eval_matnwm.json; MatNWM Tab. 2-3 (trnwm/report_matnwm.py MATNWM, checked against the PDF)")


# ----------------------------------------------------------------------------- Table 2: Bayes-risk on validation
def val_table():
    r = json.load(open(RUNS / "v13" / "opt23.json")); f = r["fitted"]
    M = lambda d, k: np.array(r["per_dataset"][d]["metrics"][k]["ate_legacy"])
    mac("valT", f["T"], "runs/v13/opt23.json fitted.T", "{:.0f}")
    L = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lcccc}", "\\toprule",
         " & " + " & ".join(SHORT[d] for d in DS4) + " \\\\",
         "$n$ & " + " & ".join(str(r["per_dataset"][d]["n_eval"]) for d in DS4) + " \\\\", "\\midrule"]
    for k, lab in (("v3", "Argmax planner"), ("opt3_noWM", "Bayes-risk, prior only"), ("opt3", "\\textbf{Bayes-risk, prior $\\times$ TRL}")):
        L.append(f"{lab} & " + " & ".join(f"{M(d, k).mean():.2f}" for d in DS4) + " \\\\")
    L.append("\\midrule")
    for a, b, lab, key in (("opt3", "v3", "Bayes-risk $-$ argmax", "DeltaMain"), ("opt3", "opt3_noWM", "TRL contribution", "DeltaWM"),
                           ("opt3_shuf", "opt3_noWM", "shuffled goals $-$ prior only", "DeltaShuf")):
        cells = []
        for d in DS4:
            v = boot(M(d, a) - M(d, b)); cells.append(ci(v))
            nm = {"recon": "Recon", "scand": "Scand", "sacson": "Sacson", "tartan": "Tartan"}[d]
            mac(f"{key}{nm}", v[0], f"runs/v13/opt23.json per-item ATE, {a} - {b}", "{:+.3f}")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Validation only (never-used 10- and 12-step items from held-out training-trajectory windows). All planners "
          "choose among the same 64 candidates. Legacy ATE, step units; differences with 95\\% item-bootstrap intervals, "
          "$^\\ast$: interval excludes 0. Temperature $T=\\NvalT$ fitted by a proper scoring rule on separate items.}",
          "\\label{tab:val}", "\\end{table*}"]
    write("tab_val.tex", "\n".join(L) + "\n", "runs/v13/opt23.json")
    for d, nm in (("recon", "Recon"), ("tartan", "Tartan"), ("sacson", "Sacson"), ("scand", "Scand")):
        mac(f"priorMBR{nm}", M(d, "opt3_noWM").mean(), "runs/v13/opt23.json opt3_noWM")
        mac(f"argmax{nm}", M(d, "v3").mean(), "runs/v13/opt23.json v3")
        mac(f"main{nm}", M(d, "opt3").mean(), "runs/v13/opt23.json opt3")
        v = boot(M(d, "opt3") - M(d, "opt3_v3post"))
        mac(f"DeltaVthreePost{nm}", v[0], "runs/v13/opt23.json opt3 - opt3_v3post", "{:+.2f}")
    mac("optTwoTartan", boot(M("tartan", "opt2") - M("tartan", "v3"))[0], "runs/v13/opt23.json opt2 - v3", "{:+.2f}")


# ----------------------------------------------------------------------------- Table 3: what the world model knows
def axes_table():
    r = json.load(open(RUNS / "v12" / "trl2_val.json"))
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{3}{c}{Spearman($\\hat\\sigma$, $|e|$)} & \\multicolumn{3}{c}{log variance reduction} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", " & along & lateral & heading & along & lateral & heading \\\\", "\\midrule"]
    for d in DS4:
        c = r["per_dataset"][d]["calibration"]
        L.append(f"{SHORT[d]} & " + " & ".join(f"{c[a]['spearman_std_err']:+.2f}" for a in ("along", "lateral", "yaw")) + " & "
                 + " & ".join(f"{c[a]['log_info_gain']:.2f}" for a in ("along", "lateral", "yaw")) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{What the world model knows, per item and axis of the end pose (validation, never-used 8-step items). Left: "
          "rank correlation between the posterior's predicted standard deviation and its actual error. Right: mean log ratio of "
          "prior to posterior variance (information added by the world model).}", "\\label{tab:axes}", "\\end{table}"]
    write("tab_axes.tex", "\n".join(L) + "\n", "runs/v12/trl2_val.json per_dataset[*].calibration")
    cov = [r["per_dataset"][d]["calibration"][a]["cov90_inflated"] for d in DS4 for a in ("along", "lateral", "yaw")]
    mac("covNinetyMin", min(cov), "runs/v12/trl2_val.json cov90_inflated (min)"); mac("covNinetyMax", max(cov), "runs/v12/trl2_val.json cov90_inflated (max)")


# ----------------------------------------------------------------------------- Experiment 1: world model in MatNWM's harness
def harness_numbers():
    j = json.load(open(RUNS / "v10" / "exp1" / "exp1.json"))
    for col, nm in (("recon", "Recon"), ("sacson", "Sacson"), ("sacson_cal", "SacsonCal"), ("scand", "Scand")):
        mac(f"harness{nm}", j["primary"][col]["ours"], f"runs/v10/exp1/exp1.json primary.{col}.ours")
        mac(f"harnessBest{nm}", j["primary"][col]["matnwm_best"], f"runs/v10/exp1/exp1.json primary.{col}.matnwm_best")
    z = np.load(RUNS / "v10" / "exp1" / "eval.npz")
    from .harness_matnwm import SP
    for ds, nm in (("recon", "Recon"), ("scand", "Scand")):
        c = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz")); ix = Index(ds)
        gt = np.stack([ix.local_path(int(c["traj"][k]), int(c["t"][k]), 8)[0] for k in range(len(c["t"]))]) / SP[ds]
        e2 = z[f"{ds}/plans/E2"].mean(0)
        plen = lambda p: np.linalg.norm(np.diff(np.concatenate([np.zeros((len(p), 1, 2)), p], 1), axis=1), axis=2).sum(1)
        mac(f"lenCorr{nm}", float(np.corrcoef(plen(e2), plen(gt))[0, 1]), "runs/v10/exp1/eval.npz E2 plans vs ground truth (exploratory)", "{:+.2f}")
        mac(f"latCorr{nm}", float(np.corrcoef(e2[:, -1, 1], gt[:, -1, 1])[0, 1]), "runs/v10/exp1/eval.npz E2 plans vs ground truth (exploratory)", "{:+.2f}")


# ----------------------------------------------------------------------------- Table 4: long horizon (Experiment 2)
def horizon_table():
    e = json.load(open(RUNS / "v10" / "exp2" / "eval_long.json")); j = json.load(open(RUNS / "v10" / "exp2" / "exp2.json"))
    DS5 = ("recon", "scand", "sacson", "tartan", "go_stanford")
    L = ["\\begin{table}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lccccc}", "\\toprule",
         "$H$ & " + " & ".join(SHORT[d] for d in DS5) + " \\\\", "\\midrule"]
    for H in (8, 16, 32):
        cells = []
        for d in DS5:
            a = e[d][f"H{H}"]["contrasts"]["R_render-N_norender"]["ate"]
            cells.append(f"{a[0]:+.2f}" + ("$^\\ast$" if (a[1] > 0 or a[2] < 0) else ""))
        L.append(f"{H} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{World-model contribution at longer horizons (pre-registered; a fresh item draw with no frame overlap with an "
          "earlier exploratory draw; 500 items per dataset). Entries: ATE of the planner with the rendering critic minus the "
          "identical critic without rendering (negative = the world model helps); $^\\ast$: 95\\% item-bootstrap interval excludes 0.}",
          "\\label{tab:horizon}", "\\end{table}"]
    write("tab_horizon.tex", "\n".join(L) + "\n", "runs/v10/exp2/eval_long.json contrasts R_render-N_norender")
    for d, nm in (("recon", "Recon"), ("scand", "Scand")):
        a = j[d]["H2a"]
        mac(f"longH{nm}", a["item"][0], f"runs/v10/exp2/exp2.json {d}.H2a.item", "{:+.2f}")
        mac(f"longHHolm{nm}", a["holm_p"], f"runs/v10/exp2/exp2.json {d}.H2a.holm_p", "{:.3f}")
    c = j["H2c_H32"]
    mac("covisDiff", c["top_minus_bottom"], "runs/v10/exp2/exp2.json H2c_H32", "{:+.2f}")
    mac("covisLo", c["cluster_ci"][0], "runs/v10/exp2/exp2.json H2c_H32", "{:+.2f}"); mac("covisHi", c["cluster_ci"][1], "runs/v10/exp2/exp2.json H2c_H32", "{:+.2f}")


# ----------------------------------------------------------------------------- Table 5: ablations (seed 0, test items)
def ablation_table():
    j = json.load(open(RUNS / "v9" / "r2.json"))["ablations"]
    DS5 = ("recon", "scand", "sacson", "tartan", "go_stanford")
    rows = [("A1_no_prior", "no path prior"), ("A2_beta0", "$\\beta{=}0$ (proposal only)"), ("A3_prior_top", "prior top path"),
            ("A5_prior_no_speed", "no speed input"), ("A6_no_expert2", "no world model"),
            ("A7_e2_transport_only", "no residual"), ("A8_no_expert1", "no Expert 1"), ("A10_collision_on", "collision on")]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2pt}", "\\begin{tabular}{lccccc}", "\\toprule",
         "Removed & " + " & ".join({"recon": "REC", "scand": "SCA", "sacson": "SAC", "tartan": "TD", "go_stanford": "GO"}[d] for d in DS5) + " \\\\", "\\midrule"]
    for k, lab in rows:
        cells = []
        for d in DS5:
            c = j[k].get(d)
            if not c:
                cells.append("--"); continue
            sig = c["holm_p"] < 0.05 and (c["cluster"][1] > 0 or c["cluster"][2] < 0)
            cells.append(f"{c['item'][0]:+.2f}" + ("$^\\ast$" if sig else ""))
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Ablations of the argmax planner on the test items (MatNWM protocol, legacy step units; one training seed). "
          "REC/SCA/SAC/TD/GO: RECON, SCAND, SACSoN, TartanDrive, GO Stanford. Entries: ATE change when the component is removed (positive = the component helps); $^\\ast$: Holm $p<0.05$ and "
          "trajectory-cluster interval excludes 0. No hyperparameter is re-tuned.}", "\\label{tab:abl}", "\\end{table}"]
    write("tab_abl.tex", "\n".join(L) + "\n", "runs/v9/r2.json ablations (training seed 0)")


# ----------------------------------------------------------------------------- latency
def latency_numbers():
    lt = json.load(open(RUNS / "v9" / "latency_idle.json"))
    tot = {d: v["stages"]["per_decision_sequential_excl_io"]["median_ms"] for d, v in lt["datasets"].items()}
    mac("latMin", min(tot.values()), "runs/v9/latency_idle.json per-decision median (ms)", "{:.0f}")
    mac("latMax", max(tot.values()), "runs/v9/latency_idle.json per-decision median (ms)", "{:.0f}")
    st = lt["datasets"]["sacson"]["stages"]
    mac("latMoge", st["moge_depth"]["median_ms"], "runs/v9/latency_idle.json sacson moge_depth", "{:.0f}")
    mac("latPlanner", st["planner"]["median_ms"], "runs/v9/latency_idle.json sacson planner", "{:.0f}")
    for steps, nm in ((5, "Four"), (50, "FortyNine")):
        avg = [float(m.group(1)) for m in re.finditer(r"items, ([0-9.]+) s/item", open(RUNS / "v9" / f"latency_raenwm_recon_s{steps}.log").read())]
        per = np.diff([0.0] + [a * (k + 1) for k, a in enumerate(avg)])[1:]
        mac(f"rae{nm}", float(np.median(per)), f"runs/v9/latency_raenwm_recon_s{steps}.log (warm-up excluded)", "{:.1f}" if steps == 5 else "{:.0f}")


def speed_bias_numbers():
    s = json.load(open(RUNS / "v3" / "speed_shift.json"))
    for d, nm in (("scand", "Scand"), ("tartan", "Tartan")):
        mac(f"speedTest{nm}", s[d]["speed_test_traj"][0], f"runs/v3/speed_shift.json {d}.speed_test_traj", "{:.3f}")
        mac(f"speedItems{nm}", s[d]["speed_nwm_items"][0], f"runs/v3/speed_shift.json {d}.speed_nwm_items", "{:.3f}")
    mac("ctrlOwn", json.load(open(RUNS / "v3" / "eval_speedprior.json"))["results"]["scand"]["summary"]["v3_selected"]["ate"],
        "runs/v3/eval_speedprior.json results.scand.summary.v3_selected.ate")
    mac("ctrlHand", json.load(open(RUNS / "v3" / "matched_prior.json"))["speedprior"]["scand"]["summary"]["own_speed_prior"]["ate"],
        "runs/v3/matched_prior.json speedprior.scand.summary.own_speed_prior.ate (NWM's hand-set planner speed)")


def e10_table():
    from .matnwm_tables import cluster_boot as cb_
    E = RUNS / "v14" / "e10"; DS5 = ("recon", "scand", "sacson", "tartan", "go_stanford")
    Z = {d: dict(np.load(E / f"eval_{d}.npz", allow_pickle=True)) for d in DS5}
    j = json.load(open(E / "e10.json"))
    A = lambda d, k: Z[d]["m_" + k][:, 0]
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{1.6pt}", "\\begin{tabular}{lccccc}", "\\toprule",
         " & " + " & ".join({"recon": "REC", "scand": "SCA", "sacson": "SAC", "tartan": "TD", "go_stanford": "GO"}[d] for d in DS5) + " \\\\",
         "$n$ & " + " & ".join(str(len(Z[d]["traj"])) for d in DS5) + " \\\\", "\\midrule",
         "Argmax & " + " & ".join(f"{A(d, 'v3').mean():.2f}" for d in DS5) + " \\\\",
         "Bayes-risk & " + " & ".join(f"{A(d, 'BR').mean():.2f}" for d in DS5) + " \\\\", "\\midrule"]
    for a, b, lab, key in (("BR", "v3", "BR $-$ argmax", "eTenMain"), ("BR", "BR_prior", "world model", "eTenWM"), ("BR_prior", "v3", "decision rule", "eTenRule"),
                           ("BR_shuf", "BR_prior", "shuffled goal", "eTenShuf")):
        cells = []
        for d in DS5:
            dd = A(d, a) - A(d, b); c = cb_(dd, Z[d]["traj"])
            cells.append(f"{c[0]:+.2f}" + ("$^\\ast$" if (c[1] > 0 or c[2] < 0) else ""))
            nm = {"recon": "Recon", "scand": "Scand", "sacson": "Sacson", "tartan": "Tartan", "go_stanford": "Go"}[d]
            mac(f"{key}{nm}", c[0], f"runs/v14/e10/eval_{d}.npz m_{a} - m_{b}", "{:+.2f}")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Pre-registered test of the Bayes-risk planner (BR) on a fresh item draw with no frame overlap with any earlier list "
          "(goal 8 steps ahead, 3 evaluation seeds; $T$ fitted on validation only). Legacy ATE. Contrasts: BR $-$ argmax; world model = BR "
          "$-$ BR with the prior-only posterior; decision rule = prior-only BR $-$ argmax; shuffled goal $-$ prior-only (control). "
          "$^\\ast$: trajectory-cluster 95\\% interval excludes 0. TD: the only 351 remaining TartanDrive windows (slower than its test "
          "population). GO: unseen robot.}", "\\label{tab:e10}", "\\end{table}"]
    write("tab_e10.tex", "\n".join(L) + "\n", "runs/v14/e10/eval_*.npz (pre-registered E10)")
    mac("eTenBetter", len(j["better"]), "runs/v14/e10/e10.json better", "{:d}")
    td = json.load(open(E / "items" / "tartan.json"))
    mac("eTenTartanSpeed", td["descriptive_mean_8step_speed_m_per_step"], "runs/v14/e10/items/tartan.json", "{:.2f}")
    mac("eTenTartanN", len(td["items"]), "runs/v14/e10/items/tartan.json", "{:d}")
    S = RUNS / "v14" / "matnwm500"
    for d, nm in (("recon", "Recon"), ("scand", "Scand"), ("sacson", "Sacson"), ("tartan", "Tartan"), ("go_stanford", "Go")):
        z = dict(np.load(S / f"eval_{d}.npz", allow_pickle=True))
        mac(f"supMain{nm}", float((z["m_BR"][:, 0] - z["m_v3"][:, 0]).mean()), f"runs/v14/matnwm500/eval_{d}.npz BR - v3 (not pre-registered)", "{:+.2f}")
        mac(f"supWM{nm}", float((z["m_BR"][:, 0] - z["m_BR_prior"][:, 0]).mean()), f"runs/v14/matnwm500/eval_{d}.npz BR - BR_prior", "{:+.2f}")


# ----------------------------------------------------------------------------- numbers quoted in figure captions
def figure_numbers():
    """Caption numbers of the motivation and transport/residual figures (docs/ijcai/figures/), from their provenance files."""
    F = OUT.parent / "figures"
    mo = json.load(open(F / "assets_motivation" / "provenance.json"))["a"]
    src = "docs/ijcai/figures/assets_motivation/provenance.json (trnwm.fig_motivation)"
    for k, nm in (("+2", "Two"), ("+4", "Four"), ("+8", "Eight")):
        mac(f"figCovItem{nm}", 100 * mo["coverage"][k], src + " a.coverage", "{:.0f}")
    for d, nm in (("sacson", "Sacson"), ("scand", "Scand"), ("recon", "Recon")):
        for k, kn in (("+2", "Two"), ("+8", "Eight")):
            mac(f"figCov{kn}{nm}", 100 * mo["population_mean_coverage"][d][k], src + " a.population_mean_coverage", "{:.0f}")
    dr = json.load(open(RUNS / "v2" / "diag_residual.json"))
    r = dr[[k for k in dr if k.endswith("/residual/residual.pt")][0]]
    red = [100 * (1 - r[d]["unc_res"] / r[d]["unc_copy"]) for d in ("recon", "scand", "sacson", "tartan")]
    src = "runs/v2/diag_residual.json (main residual; held-out test trajectories): 1 - unc_res / unc_copy"
    mac("figResRedLo", min(red), src, "{:.0f}"); mac("figResRedHi", max(red), src, "{:.0f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = params(); main_table(n); val_table(); axes_table(); harness_numbers(); horizon_table(); ablation_table()
    latency_numbers(); speed_bias_numbers(); e10_table(); figure_numbers()
    (OUT / "numbers.tex").write_text("% generated by python -m trnwm.paper_tables -- do not edit\n"
                                     + "\n".join(f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in sorted(MACROS.items())) + "\n")
    json.dump(PROV, open(OUT / "provenance.json", "w"), indent=1)
    print(f"wrote {len(MACROS)} number macros and {sum(1 for k in PROV if k.endswith('.tex'))} tables to {OUT}")


if __name__ == "__main__":
    main()
