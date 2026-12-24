"""CSV/JSON -> manuscript/generated/{tab_*.tex, fig_*.tex, macros.tex}  (paper == artifact)."""
import os as _os
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")

import csv
import json
import os

import config as C

R = C.RESULTS
OUT = C.GEN_DIR
DNAME = {"synth_gauss": "Synth-Gauss", "synth_t4": "Synth-$t_4$", "electricity": "Electricity",
         "etth1": "ETTh1"}
MNAME = {"HAWQ-MSE": "HAWQ-MSE", "Fisher-NLL": "Fisher-NLL", "TQS-PTQ": "TQS-PTQ$^\\dagger$",
         "CovPres": "CovPres", "KL-Pres": "KL-Pres", "JERA": "\\textbf{JERA}", "JERA-T": "JERA-T",
         "JERA-raw": "JERA-raw"}


def rd(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def w(name, text):
    os.makedirs(OUT, exist_ok=True)
    if name.startswith("tab_") and "table*" in text:   # shrink (never enlarge) wide tables to the text width
        text = text.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}")
        text = text.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text)


def f(x, nd=2, sign=False):
    if x in (None, ""):
        return "--"
    x = float(x)
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if not sign else s.replace("-", "$-$").replace("+", "$+$")


def ci(r, k, lo, hi, nd=2):
    return f"{f(r[k], nd, True)} [{f(r[lo], nd, True)}, {f(r[hi], nd, True)}]"


def fp(p, m=6):
    """Holm-adjusted p-value for display; the bootstrap floor (1/BOOT_REPS, times m after Holm) is shown as <=."""
    p = float(p)
    floor = m / C.BOOT_REPS
    return f"\\ensuremath{{\\le}}{floor:.3f}" if p <= floor + 1e-12 else f"{p:.3f}"


def fpr(p, m=6):
    """Like fp but always carries its relation (= or <=), for in-text use as `$p$\\Macro`."""
    v = fp(p, m)
    return v.replace("\\ensuremath{\\le}", "\\ensuremath{{}\\le{}}") if "le}" in v else f"\\ensuremath{{{{}}={{}}}}{v}"


def budget_tag(bb):
    bb = float(bb)
    return str(int(bb)) if bb == int(bb) else str(bb)


def macro_name(s):
    out = []
    for ch in s:
        if ch.isalpha():
            out.append(ch)
        elif ch.isdigit():
            out.append("ABCDEFGHIJ"[int(ch)])
    return "".join(out)


# ---------------------------------------------------------------- tables
def tab_datasets():
    rows = rd("datasets.csv")
    nv = {r["dataset"]: r for r in rd("naive.csv")}
    pr = {r["dataset"]: r for r in rd("premise.csv") if r["config"] == "FP32"}
    summ = json.load(open(os.path.join(R, "summary.json")))
    body = []
    for r in rows:
        d = r["dataset"]
        n = nv.get(d, {})
        ref = "-- & -- & -- & -- & --"
        if n:
            ref = (f"{f(pr[d]['mase'],2)} / {f(n['mase_snaive'],2)} / {f(n['mase_persist'],2)} & "
                   f"{1e2*summ[d + '_fp_brier']:.2f} / {1e2*float(n['brier_clim']):.2f} / {1e2*float(n['brier_persist']):.2f} & "
                   f"{1e2*float(n['brier_main_fp32']):.2f} / {1e2*float(n['brier_main_persist']):.2f} & "
                   f"{float(n['base_rate_main_train']):.3f} / {float(n['base_rate_main_sel']):.3f} / {float(n['base_rate_main_test']):.3f}")
        body.append(f"{DNAME[d]} & {r['N']} & {r['d']} & {r['n_train']} & {r['n_cal']}/{r['n_sel']} & "
                    f"{r['n_test']} & {f(r['mean_corr'])} & {r['agg_channels']} & {ref} \\\\")
    w("tab_datasets.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Datasets. $N$ channels, joint dimension "
      "$d=NH$, forecast origins per split (validation = calibration/selection halves), mean pairwise "
      "correlation of the scaled training series, channels in the aggregate. Reference forecasters on the test split: "
      "MASE of recalibrated FP32 / seasonal-naive (24\\,h) / persistence; 31-event Brier ($10^{-2}$) of FP32 / "
      "training climatology / persistence; Brier ($10^{-2}$) of FP32 / persistence on the main event alone; base rate of the main event (aggregate above its 95\\% quantile, $h=1$) "
      "on train / selection / test.}\\label{tab:datasets}\n"
      "\\footnotesize\n\\begin{tabular}{@{}lrrrrrrrcccc@{}}\n\\toprule\n & & & \\multicolumn{3}{c}{origins} & & & "
      "MASE & Brier (31 ev.) & Brier (main) & base rate\\\\\n\\cmidrule(lr){4-6}\nDataset & $N$ & $d$ & train & cal/sel & test & "
      "$\\bar\\rho$ & agg. & FP32/s-naive/pers. & FP32/clim./pers. & FP32/pers. & train/sel/test\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_premise():
    rows = rd("premise.csv")
    body = []
    cur = None
    for r in rows:
        if (r["config"].endswith("@3") and not r["config"].startswith("HAWQ")) or r["config"] in ("U6", "U8"):
            continue
        if r["dataset"] != cur:
            if cur is not None:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{DNAME[r['dataset']]}}}}}\\\\")
            cur = r["dataset"]
        cfg = r["config"].replace("@", " @").replace("U", "INT") if r["config"].startswith("U") else r["config"].replace("@", " @")
        synth = r["dataset"].startswith("synth")
        tail = (f"{ci(r,'dabserr_x1e3','dabserr_lo','dabserr_hi',2)} & {f(r.get('dep_dabserr_x1e3'), 2, True)}"
                if (synth and r["config"] != "FP32") else "-- & --")
        if r["config"] == "FP32":
            body.append(f"{cfg} & {f(r['mase'],3)} & {f(r['cov'],3)} & -- & -- & -- & -- \\\\")
            continue
        body.append(f"{cfg} & {f(r['dmase_pct'],2,True)} & {f(r['cov'],3)} & "
                    f"{ci(r,'dbrier_x1e4','dbrier_lo','dbrier_hi',1)} & "
                    f"{ci(r,'dep_x1e4','dep_lo','dep_hi',1)} & {tail} \\\\")
    w("tab_premise.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Premise test (held-out test split, mean over "
      "\\NSeeds\\ seeds). $\\Delta$MASE in \\% of FP32 (FP32 row: absolute MASE); Cov: mean 80\\% interval coverage after "
      "recalibration. $\\Delta$Brier recal.: event-Brier increase over recalibrated FP32 in units of $10^{-4}$, "
      "both models recalibrated per channel, with 95\\% hierarchical (seed $\\times$ block) bootstrap CI. Dep.-only: FP32 marginals and recalibration "
      "combined with the quantised model's copula, i.e.\\ the part of the error that per-channel recalibration cannot "
      "reach (Proposition~\\ref{prop:copula}). $\\Delta|p-p^\\ast|$: change of the mean absolute event-probability error "
      "against the true process ($10^{-3}$, synthetic only) with CI, and the same for the dependence-only hybrid (dep.).}\\label{tab:premise}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nConfig & $\\Delta$MASE & Cov & "
      "$\\Delta$Brier recal.\\ [CI] & Dep.-only [CI] & $\\Delta|p-p^\\ast|$ [CI] & dep.\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_alloc(bb, label, primary=True):
    rows = [r for r in rd("allocators.csv") if float(r["budget"]) == float(bb)]
    st = {(s["dataset"], s["baseline"]): s for s in rd("stats.csv") if float(s["budget"]) == float(bb)}
    body, cur = [], None
    order = [f"U{int(float(bb))}", "HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres", "JERA"]
    for d in C.DATASETS:
        rs = {r["method"]: r for r in rows if r["dataset"] == d}
        if not rs:
            continue
        if cur is not None:
            body.append("\\midrule")
        cur = d
        body.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{DNAME[d]}}} (budget {float(rs['JERA']['budget_kbytes']):.0f} KiB)}}\\\\")
        best = min(float(rs[m]["dbrier_x1e4"]) for m in order if m in rs)
        for m in order:
            if m not in rs:
                continue
            r = rs[m]
            name = MNAME.get(m, m.replace("U", "INT"))
            v = ci(r, "dbrier_x1e4", "dbrier_lo", "dbrier_hi", 1)
            if float(r["dbrier_x1e4"]) == best:
                v = "\\textbf{" + f(r["dbrier_x1e4"], 1, True) + "}" + v[len(f(r["dbrier_x1e4"], 1, True)):]
            s = st.get((d, m))
            p = "--" if s is None else (fp(s['p_holm']) + ("" if float(s['diff_x1e4']) < 0 else "$^{\\circ}$"))
            body.append(f"{name} & {float(r['kbytes']):.0f} & \\texttt{{{r['alloc_seed0']}}} & {v} & "
                        f"{f(r['dep_x1e4'],1,True)} & {f(r['es'],3)} & {p} \\\\")
    cap = (f"Allocators at an equal byte budget of {budget_tag(bb)} bits/weight (test split, mean over \\NSeeds\\ seeds, all "
           "models recalibrated per channel on the same calibration data). Bits: allocation of seed 0 "
           "(\\texttt{inp}, 4 block layers, \\texttt{head\\_mu}, \\texttt{head\\_F}, \\texttt{head\\_D}). $\\Delta$Brier: 31-event "
           "Brier change vs.\\ recalibrated FP32 ($10^{-4}$, 95\\% hierarchical bootstrap CI); Dep.: its dependence-only part "
           "(FP32 marginals with the row's copula); ES: energy score (lower is better; variogram scores and exceedance rates are in "
           "the artifact); $p$: Holm-adjusted paired hierarchical-bootstrap "
           "$p$-value of JERA vs.\\ the row ($^{\\circ}$: the row is better than JERA). $^\\dagger$our re-implementation.")
    w(f"tab_alloc_{budget_tag(bb).replace('.', '')}.tex",
      "\\begin{table*}[t]\n\\centering\n\\caption{" + cap + "}\\label{" + label + "}\n\\scriptsize\n"
      "\\begin{tabular}{@{}llcrrrr@{}}\n\\toprule\nMethod & KiB & Bits & $\\Delta$Brier [CI] & Dep. & ES & "
      "$p$\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_ablation():
    rows = rd("allocators.csv")
    ab = rd("ablation.csv")
    body = []
    for d in C.DATASETS:
        for bb in C.BUDGET_BITS:
            rs = {r["method"]: r for r in rows if r["dataset"] == d and float(r["budget"]) == float(bb)}
            if not rs:
                continue
            a = {r["config"]: r for r in ab if r["dataset"] == d and float(r["budget"]) == float(bb)}
            tag = budget_tag(bb)
            jc = a.get(f"JERA@{tag}", {})
            body.append(f"{DNAME[d]} & {tag} & {f(rs['JERA']['dbrier_x1e4'],1,True)} & {f(rs['JERA-T']['dbrier_x1e4'],1,True)} & "
                        f"{f(rs['JERA-raw']['dbrier_x1e4'],1,True)} & {f(rs['KL-Pres']['dbrier_x1e4'],1,True)} & "
                        f"{f(jc.get('copula_x1e4'),1,True)} & {f(a.get('FP32',{}).get('copula_x1e4'),1,True)} \\\\")
    w("tab_ablation.tex", "\\begin{table}[t]\n\\centering\n\\caption{Ablations and the static-copula control "
      "($\\Delta$Brier vs.\\ recalibrated FP32, $10^{-4}$, test). JERA-T: label-free teacher target; JERA-raw: no "
      "recalibration inside the probe. Static copula: per-channel recalibration plus a Gaussian copula re-estimated on "
      "calibration data, applied to JERA and to FP32 itself.}\\label{tab:ablation}\n\\footnotesize\n"
      "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n & & & & & & \\multicolumn{2}{c}{static copula}\\\\\n"
      "\\cmidrule(l){7-8}\nDataset & bits & JERA & JERA-T & JERA-raw & KL-Pres & JERA & FP32\\\\\n\\midrule\n"
      + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tab_stats_all():
    st = rd("stats.csv")
    body = []
    for d in C.DATASETS:
        for bb in C.BUDGET_BITS:
            ss = [s for s in st if s["dataset"] == d and float(s["budget"]) == float(bb)]
            if not ss:
                continue
            cells = []
            for b in [f"U{int(float(bb))}", "HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres"]:
                s = [x for x in ss if x["baseline"] == b][0]
                star = "$^\\ast$" if float(s["p_holm"]) < 0.05 else ""
                cells.append(f"{f(s['diff_x1e4'],1,True)}{star} ({s['seeds_jera_better']}/{s['n_seeds']})")
            body.append(f"{DNAME[d]} & {budget_tag(bb)} & " + " & ".join(cells) + " \\\\")
    w("tab_stats.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Paired comparisons of JERA against each "
      "allocator at every budget: mean Brier difference JERA$-$baseline ($10^{-4}$; negative favours JERA), "
      "$^\\ast$ Holm-adjusted $p<0.05$ (six comparisons per dataset and budget, hierarchical bootstrap over seeds "
      "and blocks of test origins), and the number of seeds in which JERA is better.}\\label{tab:stats}\n\\footnotesize\n"
      "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nDataset & bits & uniform & HAWQ-MSE & Fisher-NLL & TQS-PTQ & CovPres & "
      "KL-Pres\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # secondary, post-hoc: the same comparisons on the error against the true event probabilities
    st = rd("stats_truth.csv")
    body = []
    for d in C.DATASETS:
        for bb in C.BUDGET_BITS:
            ss = [s for s in st if s["dataset"] == d and float(s["budget"]) == float(bb)]
            if not ss:
                continue
            cells = []
            for b in [f"U{int(float(bb))}", "HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres"]:
                s = [x for x in ss if x["baseline"] == b][0]
                star = "$^\\ast$" if float(s["p_holm"]) < 0.05 else ""
                cells.append(f"{f(s['diff_x1e3'],2,True)}{star} ({s['seeds_jera_better']}/{C.N_SEEDS if hasattr(C,'N_SEEDS') else len(C.SEEDS)})")
            body.append(f"{DNAME[d]} & {budget_tag(bb)} & " + " & ".join(cells) + " \\\\")
    if body:
        w("tab_stats_truth.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Secondary, post-hoc analysis (not a "
          "frozen gate): the comparisons of Table~\\ref{tab:stats} on synthetic data, scored by the mean absolute error "
          "against the true event probabilities, $|\\hat p-p^*|$ ($10^{-3}$; JERA$-$baseline, negative favours JERA). "
          "$^\\ast$ Holm-adjusted $p<0.05$; in parentheses the number of seeds in which JERA is better.}"
          "\\label{tab:statstruth}\n\\footnotesize\n"
          "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nDataset & bits & uniform & HAWQ-MSE & Fisher-NLL & TQS-PTQ & "
          "CovPres & KL-Pres\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_extras():
    """Exploratory controls not covered by the frozen gates."""
    ext, iso = rd("extras.csv"), rd("isotonic.csv")
    if not ext:
        return
    dss = [d for d in C.DATASETS if any(r["dataset"] == d for r in ext)]
    names = {"U3": "INT3", "HAWQ-MSE@3": "HAWQ-MSE", "HAWQ-NLL@3": "HAWQ-NLL$^\\ddagger$", "TQS-MCKP@3": "TQS-MCKP$^\\ddagger$",
             "HAWQ-MSE+G@3": "HAWQ-MSE+G$^\\ddagger$", "CovPres@3": "CovPres", "JERA@3": "\\textbf{JERA}",
             "JERA-clip@3": "JERA-clip$^\\ddagger$"}
    body = []
    for cfg in names:
        cells = []
        for d in dss:
            r = [x for x in ext if x["dataset"] == d and x["config"] == cfg]
            cells.append(ci(r[0], "dbrier_x1e4", "lo", "hi", 1) if r else "--")
        kib = [float(x["kib"]) for x in ext if x["config"] == cfg]
        body.append(f"{names[cfg]} & {min(kib):.0f}--{max(kib):.0f} & " + " & ".join(cells) + " \\\\")
    body.append("\\midrule")
    body.append(f"\\multicolumn{{{len(dss)+2}}}{{@{{}}l}}{{\\emph{{Event-level isotonic recalibration (fitted on the calibration half)}}}}\\\\")
    inames = {"FP32": "FP32: isotonic $-$ per-channel", "U3": "INT3 vs.\\ FP32 (both isotonic)",
              "HAWQ-MSE@3": "HAWQ-MSE vs.\\ FP32 (both isotonic)", "JERA@3": "JERA vs.\\ FP32 (both isotonic)"}
    for cfg, nm in inames.items():
        cells = []
        for d in dss:
            r = [x for x in iso if x["dataset"] == d and x["config"] == cfg]
            cells.append(ci(r[0], "d_x1e4", "lo", "hi", 1) if r else "--")
        body.append(f"{nm} & & " + " & ".join(cells) + " \\\\")
    w("tab_extras.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Exploratory controls (not covered by the frozen "
      "gates; budget 3 bits/weight, test, \\NSeeds\\ seeds, 95\\% hierarchical bootstrap CI). Top: event-Brier change "
      "($10^{-4}$) relative to recalibrated FP32 after per-channel recalibration. $^\\ddagger$added allocators: HAWQ-NLL "
      "(trace proxy on the Gaussian NLL), TQS-MCKP (the TQS proxy solved by the exact knapsack), JERA-clip (negative "
      "table entries clipped to zero), HAWQ-MSE+G (the covariance heads \\texttt{head\\_F} and \\texttt{head\\_D} forced to $\\ge$4 bits). KiB: range of stored weight sizes over datasets. Bottom: the 31 event "
      "probabilities recalibrated one by one with isotonic regression instead of per-channel recalibration.}"
      "\\label{tab:extras}\n\\footnotesize\n\\begin{tabular}{@{}lr" + "r" * len(dss) + "@{}}\n\\toprule\nMethod & KiB & " +
      " & ".join(DNAME[d] for d in dss) + "\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_family():
    """Per-event-family Brier change vs recalibrated FP32 at 3 bits (supplementary)."""
    import numpy as np
    rows = [r for r in rd("allocators.csv") if float(r["budget"]) == float(C.PRIMARY_BUDGET)]
    fams = ["AGG", "KOFN", "PEAK"]
    body = []
    for d in C.DATASETS:
        fp = {}
        for fam in fams:
            v = [np.load(os.path.join(R, "raw", f"{d}_s{sd}_test.npz"))[f"FP32|marg|brier_{fam}"].mean() for sd in C.SEEDS]
            fp[fam] = float(np.mean(v))
        if body:
            body.append("\\midrule")
        body.append(f"\\emph{{{DNAME[d]}}} (FP32 level, $10^{{-2}}$) & " + " & ".join(f"{1e2*fp[x]:.2f}" for x in fams) + " \\\\")
        for m in [f"U{int(C.PRIMARY_BUDGET)}", "HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres", "JERA"]:
            r = [x for x in rows if x["dataset"] == d and x["method"] == m]
            if not r:
                continue
            body.append(f"\\quad {MNAME.get(m, m.replace('U', 'INT'))} & " +
                        " & ".join(f(1e4 * (float(r[0]['brier_' + x]) - fp[x]), 1, True) for x in fams) + " \\\\")
    w("tab_family.tex", "\\begin{table}[t]\n\\centering\n\\caption{Event Brier by event family at 3 bits (test, "
      "mean over seeds): FP32 level ($10^{-2}$) and change relative to recalibrated FP32 ($10^{-4}$) for the aggregate "
      "exceedances (AGG, 18 events), the $k$-of-$n$ events (KOFN, 12) and the peak event (PEAK, 1).}\\label{tab:family}\n"
      "\\scriptsize\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n & AGG & KOFN & PEAK\\\\\n\\midrule\n" +
      "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def tab_robust():
    rows = rd("robustness.csv")
    if not rows:
        return
    body = []
    for r in rows:
        if r["comparison"] in ("U3 - FP32",):
            continue
        cells = " & ".join(f"[{f(r['lo_L'+L],1,True)}, {f(r['hi_L'+L],1,True)}]" for L in ("12", "48", "168"))
        ph = " / ".join(fp(r["p_holm_L" + L]) for L in ("12", "48", "168")) if r["p_holm_L48"] != "" else "--"
        body.append(f"{DNAME[r['dataset']]} & {r['comparison'].replace('@3','').replace('U3','INT3')} & {f(r['mean_x1e4'],1,True)} & "
                    f"{cells} & [{f(r['seed_t_lo'],1,True)}, {f(r['seed_t_hi'],1,True)}] & {ph} \\\\")
    w("tab_robust.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Post-hoc robustness of headline comparisons "
      "(event Brier, $10^{-4}$, 3 bits, test): 95\\% hierarchical bootstrap CIs with block lengths $L=12$, 48 (used in "
      "the paper) and 168 origins; a seed-level $t$-interval from the five per-seed mean differences (4 d.f.; it ignores origin-sampling "
      "variance, so it can be narrower or wider than the bootstrap intervals); and "
      "Holm-adjusted $p$ for the frozen G2 family at $L=12/48/168$.}\\label{tab:robust}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nDataset & comparison & mean & $L{=}12$ & $L{=}48$ & $L{=}168$ & seed $t$ & "
      "Holm $p$\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def recal_state_bytes(d, N, n_events=31):
    """Deployed side information besides the weights, stored as fp16: per coordinate the G recalibrated
    quantiles, two tail slopes and the interval/median levels (G+5 values); the per-channel scaler (2N);
    the event thresholds (n_events)."""
    return 2 * (d * (C.RECAL_GRID + 5) + 2 * N + n_events)


def tab_systems():
    by = rd("bytes.csv")
    lat = rd("latency.csv")
    dsr = {r["dataset"]: r for r in rd("datasets.csv")}
    body = []
    for d in ["electricity", "etth1", "synth_gauss", "synth_t4"]:
        b = {r["config"]: r for r in by if r["dataset"] == d}
        if not b:
            continue
        l1 = [r for r in lat if r["dataset"] == d and r["batch"] == "1"]
        l64 = [r for r in lat if r["dataset"] == d and r["batch"] == "64"]
        lt = "-- & --" if not l1 else (f"{f(l1[0]['fp32_us'],0)} / {f(l1[0]['int8dyn_us'],0)} & "
                                        f"{f(l64[0]['fp32_us'],0)} / {f(l64[0]['int8dyn_us'],0)}")
        rs = recal_state_bytes(int(dsr[d]["d"]), int(dsr[d]["N"]))
        body.append(f"{DNAME[d]} & {int(b['FP32']['bytes'])/1024:.0f} & {int(b['U8']['bytes'])/1024:.0f} & "
                    f"{int(b['U4']['bytes'])/1024:.0f} & {int(b['U3']['bytes'])/1024:.0f} & {int(b['U2']['bytes'])/1024:.0f} & "
                    f"{rs/1024:.1f} & {100*rs/int(b['U3']['bytes']):.0f}\\% / {200*rs/int(b['U3']['bytes']):.0f}\\% & {lt} \\\\")
    w("tab_systems.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Stored size of the weights (KiB, length of the "
      "bit-packed blob incl.\\ fp16 scales and biases), size of the recalibration state that a deployment must also "
      "ship (``rec.'': $G{+}5$ values per coordinate, scaler, thresholds; size \\emph{computed} for fp16 storage, not "
      "serialised or round-tripped, since evaluation keeps it in float64) and its share of the INT3 weights at fp16 / fp32, "
      "and measured CPU latency ($\\mu$s, median, one thread, seed-0 model, forward pass only, without sampling, "
      "recalibration or event probabilities) of FP32 vs.\\ PyTorch dynamic INT8 (qnnpack; it also quantises activations, "
      "so it is not the evaluated weight-only INT8 model) at batch 1 and 64, on the development laptop CPU (Apple M5 Max), "
      "\\emph{not} an edge device, under a 1-min load average of \\LatLoad. "
      "Sub-8-bit models are fake-quantised and have no integer kernel here, so no latency is reported for them."
      "}\\label{tab:systems}\n\\footnotesize\n\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{5}{c}{weights (KiB)}"
      " & \\multicolumn{2}{c}{rec.} & \\multicolumn{2}{c}{FP32 / INT8 ($\\mu$s)}\\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(l){9-10}\nDataset & FP32 & INT8 & "
      "INT4 & INT3 & INT2 & KiB & /INT3 & batch 1 & batch 64\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ---------------------------------------------------------------- figures
COL = {"synth_gauss": "blue", "synth_t4": "red", "electricity": "black", "etth1": "teal"}
MARK = {"synth_gauss": "*", "synth_t4": "square*", "electricity": "triangle*", "etth1": "diamond*"}


def fig_dose():
    rows = rd("dose.csv")
    import math
    # (a) synthetic: error against the TRUE event probabilities, raw / recalibrated / dependence-only
    pa = []
    for d, col in (("synth_gauss", "blue"), ("synth_t4", "red")):
        rs = sorted([r for r in rows if r["dataset"] == d and r["bits"] != "32"], key=lambda r: int(r["bits"]))
        for key, sty, lab in (("raw_abserr_x1e3", "dashed", "raw"), ("marg_abserr_x1e3", "solid", "recal."),
                              ("dep_abserr_x1e3", "dotted", "dep.-only")):
            co = " ".join(f"({r['bits']},{max(float(r[key]), 0.01):.3f})" for r in rs)
            pa.append(f"\\addplot[{col},{sty},thick,mark=*,mark size=1.2pt] coordinates {{{co}}};"
                      f"\\addlegendentry{{{DNAME[d]} {lab}}}")
    # (b) real data: relative event-Brier excess after recalibration
    pb = []
    for d in ("electricity", "etth1"):
        rs = sorted([r for r in rows if r["dataset"] == d and r["bits"] != "32"], key=lambda r: int(r["bits"]))
        if not rs:
            continue
        co = " ".join(f"({r['bits']},{float(r['marg_pct']):.3f})" for r in rs if int(r["bits"]) >= 3)
        pb.append(f"\\addplot[color={COL[d]},mark={MARK[d]},thick] coordinates {{{co}}};\\addlegendentry{{{DNAME[d]}}}")
    ax = "width=0.47\\linewidth,height=4.3cm,xlabel={uniform bits},xtick={2,3,4,6,8},grid=major,grid style={dashed,gray!30},"
    w("fig_dose.tex", "\\begin{figure}[t]\n\\centering\n\\begin{tikzpicture}\n\\begin{axis}[" + ax +
      "ymode=log,ylabel={$\\Delta|\\hat p-p^\\ast|$ ($10^{-3}$)},legend style={font=\\tiny,at={(0.5,-0.32)},anchor=north},"
      "legend columns=2]\n" + "\n".join(pa) + "\n\\end{axis}\n\\end{tikzpicture}%\n\\begin{tikzpicture}\n\\begin{axis}[" + ax +
      "xtick={3,4,6,8},ylabel={$\\Delta$Brier after recal.\\ (\\% of FP32)},legend style={font=\\tiny,at={(0.5,-0.32)},anchor=north},legend columns=2]\n" + "\n".join(pb) +
      "\n\\addplot[gray,dashed,domain=3:8,forget plot] {0};\n\\end{axis}\n\\end{tikzpicture}\n"
      "\\caption{Dose--response of uniform weight quantisation (test, mean over seeds). Left (synthetic): increase of the mean absolute "
      "error of the 31 event probabilities against the \\emph{true} probabilities, for the raw model, after per-channel "
      "recalibration, and for the dependence-only hybrid (FP32 marginals, quantised copula); log scale, values $\\le0.01$ "
      "drawn at $0.01$. Right (real data, $\\ge3$ bits): event-Brier change after recalibration relative to FP32; INT2 is off "
      "scale and reported in Table~\\ref{tab:premise}.}\\label{fig:dose}\n\\end{figure}\n")


def fig_bar(bb):
    """One horizontal bar panel per dataset (own x scale): event-Brier change vs. recalibrated FP32
    (1e-4) with the 95% block-bootstrap CI as error bars."""
    rows = [r for r in rd("allocators.csv") if float(r["budget"]) == float(bb)]
    methods = [f"U{int(float(bb))}", "HAWQ-MSE", "Fisher-NLL", "TQS-PTQ", "CovPres", "KL-Pres", "JERA"]
    names = {m: ("INT" + m[1:] if m.startswith("U") else m) for m in methods}
    colors = ["gray!50", "orange!70", "yellow!70!black", "purple!50", "cyan!60", "green!50!black", "blue!80"]
    ycoords = ",".join(names[m] for m in methods)
    panels = []
    for d in C.DATASETS:
        rs = {r["method"]: r for r in rows if r["dataset"] == d}
        if not rs:
            continue
        ps = []
        for m, c in zip(methods, colors):
            if m not in rs:
                continue
            v, lo, hi = float(rs[m]["dbrier_x1e4"]), float(rs[m]["dbrier_lo"]), float(rs[m]["dbrier_hi"])
            ps.append(f"\\addplot[xbar,bar shift=0pt,fill={c},draw=black!60,error bars/.cd,x dir=both,x explicit] "
                      f"coordinates {{({v:.3f},{names[m]}) += ({max(hi - v, 0):.3f},0) -= ({max(v - lo, 0):.3f},0)}};")
        panels.append(f"\\nextgroupplot[title={{{DNAME[d]}}}]\n" + "\n".join(ps))
    lab = "fig:bar" + ("" if float(bb) == C.PRIMARY_BUDGET else budget_tag(bb).replace(".", ""))
    w(f"fig_bar_{budget_tag(bb).replace('.', '')}.tex",
      "\\begin{figure}[t]\n\\centering\n\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=4 by 1,"
      "horizontal sep=0.45cm,yticklabels at=edge left},width=0.29\\linewidth,height=3.8cm,"
      "symbolic y coords={" + ycoords + "},ytick={" + ycoords + "},y dir=reverse,enlarge y limits=0.12,xbar,/pgf/bar width=5pt,"
      "xmajorgrids,grid style={dashed,gray!30},tick label style={font=\\scriptsize},title style={font=\\small,yshift=-1ex},"
      "extra x ticks={0},extra x tick style={grid=major,grid style={black,solid},tick label style={opacity=0}}]\n"
      + "\n".join(panels) + "\n\\end{groupplot}\n\\end{tikzpicture}\n"
      "\\caption{Event-Brier change after per-channel recalibration relative to recalibrated FP32 ($10^{-4}$; lower is "
      "better) at an equal budget of " + budget_tag(bb) + " bits/weight, with 95\\% hierarchical (seed $\\times$ block) bootstrap CIs (test, mean over "
      "seeds). Note the different scales per panel.}\\label{" + lab + "}\n\\end{figure}\n")


def fig_reliability():
    rows = rd("reliability.csv")
    plots = []
    styles = {"FP32": "black,mark=*", "U2": "red,mark=x", f"HAWQ-MSE@{C.PRIMARY_BUDGET}": "orange,mark=square*",
              f"JERA@{C.PRIMARY_BUDGET}": "blue,mark=triangle*"}
    for d, pos in [("synth_t4", 0), ("electricity", 1)]:
        ps = []
        for cfg, st in styles.items():
            rs = [r for r in rows if r["dataset"] == d and r["config"] == cfg]
            if rs:
                co = " ".join(f"({float(r['p_mean']):.3f},{float(r['o_mean']):.3f})" for r in rs)
                ps.append(f"\\addplot[{st},thick] coordinates {{{co}}};" +
                          (f"\\addlegendentry{{{cfg.replace('U2','INT2').replace('@',' @')}}}" if pos == 0 else ""))
        plots.append((d, ps))
    tex = "\\begin{figure}[t]\n\\centering\n"
    for d, ps in plots:
        vals = [max(float(r["p_mean"]), float(r["o_mean"])) for r in rows if r["dataset"] == d]
        top = min(1.0, (int(max(vals + [0.1]) * 10) + 1) / 10)
        tex += ("\\begin{tikzpicture}\n\\begin{axis}[width=0.49\\linewidth,height=5cm,xmin=0,xmax=" + f"{top}" +
                ",ymin=0,ymax=" + f"{top}" + ","
                "xlabel={forecast probability},ylabel={observed frequency},title={" + DNAME[d] + "},grid=major,"
                "grid style={dashed,gray!30},legend style={font=\\tiny,at={(0.02,0.98)},anchor=north west}]\n"
                "\\addplot[gray,dashed,domain=0:1,forget plot] {x};\n" + "\n".join(ps) + "\n\\end{axis}\n\\end{tikzpicture}%\n")
    tex += ("\\caption{Reliability of the aggregate-exceedance event (aggregate above its 95\\% training quantile one "
            "hour ahead) after per-channel recalibration (test; bins with $\\ge10$ origins; probabilities averaged over seeds)."
            "}\\label{fig:reliability}\n\\end{figure}\n")
    w("fig_reliability.tex", tex)


# ---------------------------------------------------------------- macros
def macros():
    s = json.load(open(os.path.join(R, "summary.json")))
    out = {"NSeeds": str(len(C.SEEDS)), "LookBack": str(C.BASE["electricity"]["lookback"]), "Horizon": str(C.HORIZON),
           "Hidden": str(C.BASE["electricity"]["hidden"]), "OldHidden": str(C.HIDDEN), "Rank": str(C.RANK), "NSamples": str(C.N_SAMPLES),
           "BootReps": str(C.BOOT_REPS), "BlockLen": str(C.BLOCK_LEN), "PrimaryBudget": str(C.PRIMARY_BUDGET),
           "Epochs": str(C.EPOCHS), "TruthSamples": str(C.TRUTH_SAMPLES)}
    for k, v in s.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        name = macro_name(k)
        if abs(v) >= 100:
            val = f"{v:.0f}"
        elif "pct" in k or "x1e4" in k or k.endswith("|lo") or k.endswith("|hi") or "dep_" in k:
            val = f"{v:.1f}" if abs(v) >= 1 else f"{v:.2f}"
        elif "p_holm" in k or k.endswith("|p") or "brier" in k:
            val = f"{v:.3f}" if "p" in k.split("|")[-1] else f"{v:.4f}"
        else:
            val = f"{v:.3f}"
        out[name] = val.replace("-", "\\text{-}") if False else val
    g = s.get("gates", {})
    out["GOnePassed"] = "passed" if g.get("G1", {}).get("passed") else "failed"
    out["GOneAPassed"] = "passed" if g.get("G1", {}).get("G1a_survival_passed") else "failed"
    out["GOneBPassed"] = "passed" if g.get("G1", {}).get("G1b_dependence_passed") else "failed"
    gj = json.load(open(os.path.join(C.ROOT, "gates.json")))
    out["GOneMaxMase"] = f"{gj['G1_premise']['max_abs_dmase_pct']:.0f}"
    out["GOneMaxCov"] = f"{gj['G1_premise']['max_covdev']:.2f}"
    out["GTwoPassed"] = "passed" if g.get("G2", {}).get("passed") else "failed"
    out["GTwoSynth"] = "passed" if g.get("G2", {}).get("synthetic_passed") else "failed"
    out["GTwoReal"] = "passed" if g.get("G2", {}).get("real_passed") else "failed"
    lat = rd("latency.csv")
    for r in lat:
        out[macro_name(f"lat{r['dataset']}b{r['batch']}speedup")] = f"{float(r['speedup']):.2f}"
        out[macro_name(f"lat{r['dataset']}b{r['batch']}fp")] = f"{float(r['fp32_us']):.0f}"
        out[macro_name(f"lat{r['dataset']}b{r['batch']}int")] = f"{float(r['int8dyn_us']):.0f}"
    if lat:
        sl = [float(r["fp32_us"]) and float(r["int8dyn_us"]) / float(r["fp32_us"]) for r in lat]
        out["LatSlowMin"] = f"{min(sl):.1f}"; out["LatSlowMax"] = f"{max(sl):.1f}"
        env = json.load(open(os.path.join(R, "latency_env.json")))
        out["LatLoad"] = f"{env.get('load_average_1_5_15', [float('nan')])[0]:.0f}"
    out.update(friendly_macros(s))
    out.update(p2_macros())
    out.update(decomp_macros())
    import fresh_paths
    out["PtK"] = str(fresh_paths.K_PATHS)
    op = os.path.join(R, "prefreeze_oldmodel", "test", "premise.csv")
    if os.path.exists(op):
        with open(op) as fh:
            for r in csv.DictReader(fh):
                if r["dataset"] not in ("synth_gauss", "synth_t4") or r["config"] not in ("U3", "FP32"):
                    continue
                p = "Old" + DABBR[r["dataset"]] + ("UT" if r["config"] == "U3" else "FP")
                out[p + "Mase"] = f"{float(r['mase']):.3f}"
                if r["config"] == "U3":
                    for k, nm, nd in (("dbrier_x1e4", "R", 1), ("dbrier_lo", "RLo", 1), ("dbrier_hi", "RHi", 1),
                                      ("dbrier_lo_o", "RLoO", 1), ("dbrier_hi_o", "RHiO", 1), ("dep_x1e4", "Dep", 2),
                                      ("dep_lo", "DepLo", 2), ("dep_hi", "DepHi", 2), ("dexpbrier_x1e4", "ExpB", 1),
                                      ("dexpbrier_lo", "ExpBLo", 1), ("dexpbrier_hi", "ExpBHi", 1), ("dmase_pct", "DMase", 2)):
                        out[p + nm] = sg(r[k], nd)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(out.items())]
    w("macros.tex", "% generated by artifact/src/render.py -- do not edit\n" + "\n".join(lines) + "\n")


DABBR = {"synth_gauss": "SG", "synth_t4": "ST", "electricity": "EL", "etth1": "ET"}
CABBR = {"U2": "UTwo", "U3": "UThree", "U4": "UFour", "U8": "UEight", "HAWQ-MSE@3": "HMThree", "JERA@3": "JThree"}
MABBR = {"HAWQ-MSE": "HM", "Fisher-NLL": "FN", "TQS-PTQ": "TQ", "CovPres": "CP", "KL-Pres": "KL", "JERA": "JE",
         "JERA-T": "JT", "JERA-raw": "JR", "U3": "UT", "U2": "UTw", "U4": "UF"}
BABBR = {2.5: "TwoFive", 3.0: "Three", 4.0: "Four"}


def sg(x, nd=1):
    """signed number for prose (math mode minus)"""
    x = float(x)
    t = f"{x:+.{nd}f}"
    return t.replace("-", "$-$")


def friendly_macros(summ):
    out = {}
    for r in rd("premise.csv"):
        d, c = DABBR[r["dataset"]], CABBR.get(r["config"])
        if c is None:
            continue
        p = d + c
        if r["config"] != "FP32":
            out[p + "Recal"] = sg(r["dbrier_x1e4"]); out[p + "RecalLo"] = sg(r["dbrier_lo"]); out[p + "RecalHi"] = sg(r["dbrier_hi"])
            out[p + "RecalPct"] = sg(r["dbrier_pct"]); out[p + "Raw"] = sg(r["brier_raw_x1e4"])
            out[p + "Dep"] = sg(r["dep_x1e4"], 2); out[p + "DepLo"] = sg(r["dep_lo"], 2); out[p + "DepHi"] = sg(r["dep_hi"], 2)
            out[p + "DepSeeds"] = r["dep_seeds_pos"]; out[p + "MargOnly"] = sg(r["margonly_x1e4"])
            out[p + "DMase"] = sg(r["dmase_pct"], 2); out[p + "Corr"] = f"{float(r['corr_mad']):.3f}"
            out[p + "Cov"] = f"{float(r['cov']):.3f}"; out[p + "CovDev"] = f"{float(r['covdev']):.3f}"
            out[p + "kB"] = f"{float(r['kbytes']):.0f}"
            fpb = summ.get(f"{r['dataset']}_fp_brier")
            if r.get("dabserr_x1e3"):
                out[p + "AbsErr"] = sg(r["dabserr_x1e3"], 2)
                out[p + "AbsErrLo"] = sg(r["dabserr_lo"], 2); out[p + "AbsErrHi"] = sg(r["dabserr_hi"], 2)
                out[p + "AbsErrDep"] = sg(r["dep_dabserr_x1e3"], 2)
                out[p + "AbsErrDepLo"] = sg(r["dep_dabserr_lo"], 2); out[p + "AbsErrDepHi"] = sg(r["dep_dabserr_hi"], 2)
            rv = float(r["brier_raw_x1e4"]); rc = float(r["dbrier_x1e4"])
            out[p + "RemovedPct"] = f"{100 * (1 - rc / rv):.0f}" if rv > 0 else "--"
            out[p + "DepShare"] = f"{100 * float(r['dep_x1e4']) / rc:.0f}" if rc > 0 else "--"
    for r in rd("premise.csv"):
        if r["config"] == "FP32" and r.get("abserr"):
            out[DABBR[r["dataset"]] + "FPAbsLvl"] = f"{1e3 * float(r['abserr']):.2f}"
    for d in DABBR:
        if f"{d}_fp_brier" in summ:
            out[DABBR[d] + "FPBrier"] = f"{1e4 * summ[d + '_fp_brier']:.1f}"
            out[DABBR[d] + "BaseRate"] = f"{summ[d + '_base_rate']:.3f}"
            out[DABBR[d] + "FPkB"] = f"{summ[d + '_fp_bytes'] / 1024:.0f}"
            out[DABBR[d] + "Params"] = f"{summ[d + '_params'] / 1e6:.2f}"
    fpm = {r["dataset"]: float(r["mase"]) for r in rd("premise.csv") if r["config"] == "FP32"}
    for r in rd("dose.csv"):
        if not r.get("raw_abserr_x1e3") or r["bits"] in ("32", "8", "6"):
            continue
        p = DABBR[r["dataset"]] + {"2": "UTwo", "3": "UThree", "4": "UFour"}[r["bits"]] + "Truth"
        raw, rec, dep = float(r["raw_abserr_x1e3"]), float(r["marg_abserr_x1e3"]), float(r["dep_abserr_x1e3"])
        out[p + "Raw"] = f"{raw:.2f}"; out[p + "Recal"] = f"{rec:.2f}"; out[p + "Dep"] = f"{dep:.2f}"
        out[p + "Removed"] = f"{100 * (1 - rec / raw):.0f}" if raw > 0 else "--"
        out[p + "DepShare"] = f"{100 * dep / rec:.0f}" if rec > 0 else "--"
    for r in rd("allocators.csv"):
        b = BABBR.get(float(r["budget"]))
        p = DABBR[r["dataset"]] + MABBR[r["method"]] + b
        out[p] = sg(r["dbrier_x1e4"]); out[p + "Lo"] = sg(r["dbrier_lo"]); out[p + "Hi"] = sg(r["dbrier_hi"])
        out[p + "Pct"] = sg(r["dbrier_pct"]); out[p + "Corr"] = f"{float(r['corr_mad']):.3f}"
        out[p + "Dep"] = sg(r["dep_x1e4"], 2); out[p + "Cop"] = sg(r["copula_x1e4"])
        out[p + "ES"] = f"{float(r['es']):.3f}"
        if r["dataset"] in fpm:
            out[p + "DMase"] = sg(100 * (float(r["mase"]) / fpm[r["dataset"]] - 1), 1)
        if r.get("abserr_x1e3"):  # absolute level (not a difference); distinct name from premise AbsErr
            out[p + "AbsLvl"] = f"{float(r['abserr_x1e3']):.2f}"
    for r in rd("shift_control.csv"):   # post-hoc: recalibration fitted on the selection half
        if r["recal_on"] == "sel" and r["config"] in ("FP32", "JERA@3", "U3", "KL-Pres@3"):
            tag = {"FP32": "FP", "JERA@3": "JE", "U3": "UT", "KL-Pres@3": "KL"}[r["config"]]
            out[DABBR[r["dataset"]] + "Shift" + tag] = sg(r["dbrier_x1e4"])
            out[DABBR[r["dataset"]] + "Shift" + tag + "Lo"] = sg(r["lo"])
            out[DABBR[r["dataset"]] + "Shift" + tag + "Hi"] = sg(r["hi"])
    for r in rd("selection.csv"):   # selection split (in-sample for the allocators)
        if "@" not in r["config"]:
            continue
        m_, bb = r["config"].split("@")
        if m_ in MABBR and float(bb) in BABBR:
            out[DABBR[r["dataset"]] + MABBR[m_] + BABBR[float(bb)] + "Sel"] = sg(r["sel_dbrier_x1e4"])
    for r in rd("premise.csv"):
        if r["config"] == "FP32":
            out[DABBR[r["dataset"]] + "FPCovDev"] = f"{float(r['covdev']):.3f}"
            out[DABBR[r["dataset"]] + "FPCov"] = f"{float(r['cov']):.3f}"
            out[DABBR[r["dataset"]] + "FPMase"] = f"{float(r['mase']):.3f}"
            out[DABBR[r["dataset"]] + "FPES"] = f"{float(r['es']):.3f}"
    for r in rd("ablation.csv"):
        if r["config"] == "FP32" and float(r["budget"]) == float(C.PRIMARY_BUDGET):
            out[DABBR[r["dataset"]] + "FPCopula"] = sg(r["copula_x1e4"])
    for r in rd("stats_truth.csv"):
        b = BABBR.get(float(r["budget"]))
        p = "Tr" + DABBR[r["dataset"]] + MABBR[r["baseline"]] + b
        out[p] = sg(r["diff_x1e3"], 2); out[p + "P"] = fp(r['p_holm'])
        out[p + "Seeds"] = r["seeds_jera_better"]
    for r in rd("stats.csv"):
        b = BABBR.get(float(r["budget"]))
        p = "Vs" + DABBR[r["dataset"]] + MABBR[r["baseline"]] + b
        out[p] = sg(r["diff_x1e4"]); out[p + "P"] = fpr(r['p_holm'])
        out[p + "PO"] = fpr(r["p_holm_o"]); out[p + "Lo"] = sg(r["lo"]); out[p + "Hi"] = sg(r["hi"])
        out[p + "Seeds"] = r["seeds_jera_better"]
    # three-term decomposition (total = dependence-only + marginal-only + interaction) and expected-Brier excess
    for r in rd("premise.csv"):
        d, c = DABBR[r["dataset"]], CABBR.get(r["config"])
        if c is None or r["config"] == "FP32":
            continue
        p = d + c
        out[p + "Inter"] = sg(float(r["dbrier_x1e4"]) - float(r["dep_x1e4"]) - float(r["margonly_x1e4"]))
        if r.get("dexpbrier_x1e4"):
            out[p + "ExpB"] = sg(r["dexpbrier_x1e4"], 2)
            out[p + "ExpBLo"] = sg(r["dexpbrier_lo"], 2); out[p + "ExpBHi"] = sg(r["dexpbrier_hi"], 2)
            out[p + "MargAbs"] = sg(r["marg_dabserr_x1e3"], 2)
        out[p + "DepLoO"] = sg(r["dep_lo_o"], 2); out[p + "DepHiO"] = sg(r["dep_hi_o"], 2)
        out[p + "RecalLoO"] = sg(r["dbrier_lo_o"]); out[p + "RecalHiO"] = sg(r["dbrier_hi_o"])
    # reference forecasters and base rates
    for r in rd("naive.csv"):
        d = DABBR[r["dataset"]]
        out[d + "MaseSN"] = f"{float(r['mase_snaive']):.3f}"; out[d + "MasePers"] = f"{float(r['mase_persist']):.3f}"
        out[d + "BrierClim"] = f"{1e4*float(r['brier_clim']):.1f}"; out[d + "BrierPers"] = f"{1e4*float(r['brier_persist']):.1f}"
        out[d + "SelBase"] = f"{float(r['base_rate_main_sel']):.3f}"; out[d + "TrainBase"] = f"{float(r['base_rate_main_train']):.3f}"
        out[d + "TestBase"] = f"{float(r['base_rate_main_test']):.3f}"
        if r["dataset"] == "etth1":
            out["ETAggNegPct"] = f"{100*float(r['agg_negative_frac']):.1f}"
    dsr = {r["dataset"]: r for r in rd("datasets.csv")}
    by = {(r["dataset"], r["config"]): int(r["bytes"]) for r in rd("bytes.csv")}
    for d in dsr:
        rs = recal_state_bytes(int(dsr[d]["d"]), int(dsr[d]["N"]))
        out[DABBR[d] + "RecKiB"] = f"{rs/1024:.1f}"
        if (d, "U3") in by:
            out[DABBR[d] + "RecPct"] = f"{100*rs/by[(d, 'U3')]:.0f}"
    # hierarchical-bootstrap gate re-evaluation
    gh = summ.get("gates_hierarchical", {})
    if gh:
        out["GHOneAPassed"] = "passed" if gh.get("G1", {}).get("G1a_survival_passed") else "failed"
        out["GHOneBPassed"] = "passed" if gh.get("G1", {}).get("G1b_dependence_passed") else "failed"
        out["GHTwoPassed"] = "passed" if gh.get("G2", {}).get("passed") else "failed"
    # post-hoc revision controls
    XABBR = {"U3": "UT", "HAWQ-MSE@3": "HM", "HAWQ-NLL@3": "HN", "TQS-MCKP@3": "TM", "HAWQ-MSE+G@3": "HG",
             "CovPres@3": "CP", "JERA@3": "JE", "JERA-clip@3": "JC", "FP32": "FP"}
    for r in rd("extras.csv"):
        p = "X" + DABBR[r["dataset"]] + XABBR[r["config"]]
        out[p] = sg(r["dbrier_x1e4"]); out[p + "Lo"] = sg(r["lo"]); out[p + "Hi"] = sg(r["hi"])
        out[p + "Dep"] = sg(r["dep_x1e4"], 2); out[p + "DMase"] = sg(r["dmase_pct"], 1)
        out[p + "ES"] = f"{float(r['es']):.3f}"; out[p + "HeadsLow"] = r["heads_lt4_seeds"]
        if r.get("dexpbrier_x1e4"):
            out[p + "ExpB"] = sg(r["dexpbrier_x1e4"], 2)
            out[p + "ExpBLo"] = sg(r["dexpbrier_lo"], 2); out[p + "ExpBHi"] = sg(r["dexpbrier_hi"], 2)
            out[p + "AbsDep"] = sg(r["dep_dabserr_x1e3"], 2)
            out[p + "AbsDepLo"] = sg(r["dep_dabserr_lo"], 2); out[p + "AbsDepHi"] = sg(r["dep_dabserr_hi"], 2)
        out[p + "DepLo"] = sg(r["dep_lo"], 2); out[p + "DepHi"] = sg(r["dep_hi"], 2)
    psj = os.path.join(R, "shift_control.json")
    if os.path.exists(psj):
        for d, v in json.load(open(psj)).items():
            out[DABBR[d] + "ShiftGap"] = sg(v["jera_minus_fp32sel_x1e4"])
            out[DABBR[d] + "ShiftGapLo"] = sg(v["lo"]); out[DABBR[d] + "ShiftGapHi"] = sg(v["hi"])
    for r in rd("isotonic.csv"):
        p = "Iso" + DABBR[r["dataset"]] + XABBR[r["config"]]
        out[p] = sg(r["d_x1e4"]); out[p + "Lo"] = sg(r["lo"]); out[p + "Hi"] = sg(r["hi"])
        if r.get("dabserr_x1e3"):
            out[p + "Abs"] = sg(r["dabserr_x1e3"], 2)
            out[p + "AbsLo"] = sg(r["dabserr_lo"], 2); out[p + "AbsHi"] = sg(r["dabserr_hi"], 2)
    pe = os.path.join(R, "summary_extras.json")
    if os.path.exists(pe):
        se = json.load(open(pe))
        if "etth1_random_k" in se:
            out["RandK"] = str(se["etth1_random_k"])
            out["RandFracBeat"] = f"{100*se['etth1_random_frac_beat_fp32']:.0f}"
            out["RandBestK"] = sg(se["etth1_random_best_of_k_x1e4"])
            out["RandJera"] = sg(se["etth1_random_jera_x1e4"])
            out["RandMedian"] = sg(se["etth1_random_median_x1e4"])
            out["RandQTen"] = sg(se["etth1_random_q10_x1e4"])
    for k in ["additivity_corr", "additivity_ratio_U2", "additivity_ratio_U34"]:
        if k in summ:
            out[macro_name(k.replace("_", " ").title().replace(" ", ""))] = sg(summ[k], 2) if summ[k] < 0 else f"{summ[k]:.2f}"
    # review round 2: paired tests vs post-hoc allocators, guard effect, robustness, persistence skill
    XS = {"JERA@3 - HAWQ-NLL@3": "HN", "JERA@3 - HAWQ-MSE+G@3": "HG", "JERA@3 - TQS-MCKP@3": "TM"}
    for r in rd("extras_stats.csv"):
        d = DABBR[r["dataset"]]
        if r["comparison"] in XS:
            p = "XVs" + d + XS[r["comparison"]]
            out[p] = sg(r["diff_x1e4"]); out[p + "P"] = fp(r["p_holm"], 3); out[p + "Seeds"] = r["seeds_jera_better"]
        else:
            nd = 2
            out["Guard" + d] = sg(r["diff_x1e4"], nd); out["Guard" + d + "Lo"] = sg(r["lo"], nd)
            out["Guard" + d + "Hi"] = sg(r["hi"], nd)
    RB = {"JERA@3 - Fisher-NLL@3": "FN", "JERA@3 - KL-Pres@3": "KL", "JERA@3 - FP32": "FP", "JERA@3 - U3": "UT",
          "JERA@3 - HAWQ-MSE@3": "HM", "U3 dep-only - FP32": "UTDep", "HAWQ-MSE@3 dep-only - FP32": "HMDep",
          "Fisher-NLL@3 dep-only - FP32": "FNDep", "TQS-PTQ@3 dep-only - FP32": "TQDep", "CovPres@3 dep-only - FP32": "CPDep",
          "KL-Pres@3 dep-only - FP32": "KLDep", "JERA@3 dep-only - FP32": "JEDep"}
    for r in rd("robustness.csv"):
        if r["comparison"] not in RB:
            continue
        p = "Rb" + DABBR[r["dataset"]] + RB[r["comparison"]]
        out[p + "TLo"] = sg(r["seed_t_lo"]); out[p + "THi"] = sg(r["seed_t_hi"])
        out[p + "Mean"] = sg(r["mean_x1e4"], 2); out[p + "Lo"] = sg(r["lo_L48"], 2); out[p + "Hi"] = sg(r["hi_L48"], 2)
        if r["p_holm_L168"] != "":
            out[p + "PL"] = fp(r["p_holm_L168"]); out[p + "PS"] = fp(r["p_holm_L12"])
    for r in rd("naive.csv"):
        d = DABBR[r["dataset"]]
        out[d + "MainFP"] = f"{float(r['brier_main_fp32']):.4f}"; out[d + "MainPers"] = f"{float(r['brier_main_persist']):.4f}"
        out[d + "MainClim"] = f"{float(r['brier_main_clim']):.4f}"
    for r in rd("extras.csv"):
        if r["config"] in ("JERA@3",) or r["config"] == "U3":
            d = DABBR[r["dataset"]]
            out[d + "WidthFP"] = f"{float(r['width_fp']):.2f}"
            out[d + ("WidthJE" if r["config"] == "JERA@3" else "WidthUT")] = f"{float(r['width_z']):.2f}"
    for d in dsr:
        out[DABBR[d] + "BufKiB"] = f"{C.N_SAMPLES * int(dsr[d]['d']) * 4 / 1024:.0f}"
    pe = os.path.join(R, "summary_extras.json")
    if os.path.exists(pe):
        se = json.load(open(pe))
        if "etth1_random_jera_seeds" in se:
            import numpy as np
            from scipy import stats as sst
            dd = np.array(se["etth1_random_jera_seeds"]) - np.array(se["etth1_random_best_of_k_seeds"])
            h = sst.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
            out["RandGap"] = sg(dd.mean()); out["RandGapLo"] = sg(dd.mean() - h); out["RandGapHi"] = sg(dd.mean() + h)
            out["RandJeraSeeds"] = ", ".join(sg(x) for x in se["etth1_random_jera_seeds"])
            out["RandJeraBeatsBest"] = str(se["etth1_random_jera_beats_bestk_seeds"])
    # INT3 excess as a share of FP32's Brier skill margin over training climatology
    nv = {r["dataset"]: r for r in rd("naive.csv")}
    for r in rd("premise.csv"):
        if r["config"] == "U3" and r["dataset"] in nv and f"{r['dataset']}_fp_brier" in summ:
            margin = 1e4 * (float(nv[r["dataset"]]["brier_clim"]) - summ[f"{r['dataset']}_fp_brier"])
            out[DABBR[r["dataset"]] + "UThreeSkillShare"] = f"{100 * float(r['dbrier_x1e4']) / margin:.0f}"
    # confirmatory G1 re-test on fresh synthetic test streams (fresh_synth.py)
    FC = {"U3": "UT", "HAWQ-MSE@3": "HM", "JERA@3": "JE"}
    for r in rd("fresh_synth.csv"):
        p = "Fr" + DABBR[r["dataset"]] + FC[r["config"]]
        for key, m, nd in (("dbrier_x1e4", "Recal", 1), ("dep_x1e4", "Dep", 2), ("dabserr_x1e3", "AbsErr", 2),
                           ("dep_dabserr_x1e3", "AbsErrDep", 2), ("dexpbrier_x1e4", "ExpB", 1)):
            base = key.replace("_x1e4", "").replace("_x1e3", "")
            out[p + m] = sg(r[key], nd)
            out[p + m + "Lo"] = sg(r[{"dbrier": "dbrier_lo", "dep": "dep_lo", "dabserr": "dabserr_lo",
                                      "dep_dabserr": "dep_dabserr_lo", "dexpbrier": "dexpbrier_lo"}[base]], nd)
            out[p + m + "Hi"] = sg(r[{"dbrier": "dbrier_hi", "dep": "dep_hi", "dabserr": "dabserr_hi",
                                      "dep_dabserr": "dep_dabserr_hi", "dexpbrier": "dexpbrier_hi"}[base]], nd)
        out[p + "DMase"] = sg(r["dmase_pct"], 2)
        out[p + "Cov"] = f"{float(r['cov']):.3f}"
        out["Fr" + DABBR[r["dataset"]] + "FPBrier"] = f"{1e4 * float(r['fp_brier']):.1f}"
        out["Fr" + DABBR[r["dataset"]] + "FPMase"] = f"{float(r['fp_mase']):.3f}"
    fj = os.path.join(R, "fresh_synth.json")
    if os.path.exists(fj):
        fz = json.load(open(fj))
        for tag, t in (("frozen", "Fr"), ("hierarchical", "FrH")):
            out[t + "GOneA"] = "passed" if fz[tag]["G1a_survival_passed"] else "failed"
            out[t + "GOneB"] = "passed" if fz[tag]["G1b_dependence_passed"] else "failed"
    # old (pre-fix) model gates, for the disclosure
    oj = os.path.join(R, "prefreeze_oldmodel", "test", "summary.json")
    if os.path.exists(oj):
        og = json.load(open(oj))
        for tag, t in (("gates", "Old"), ("gates_hierarchical", "OldH")):
            g = og.get(tag, {})
            out[t + "GOneA"] = "passed" if g.get("G1", {}).get("G1a_survival_passed") else "failed"
            out[t + "GOneB"] = "passed" if g.get("G1", {}).get("G1b_dependence_passed") else "failed"
            out[t + "GTwo"] = "passed" if g.get("G2", {}).get("passed") else "failed"
    return out


def tab_fresh():
    rows = rd("fresh_synth.csv")
    if not rows:
        return
    body, cur = [], None
    for r in rows:
        if r["dataset"] != cur:
            if cur is not None:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{DNAME[r['dataset']]} (fresh stream)}}; FP32 reference: "
                        f"31-event Brier {1e4 * float(r['fp_brier']):.1f}$\\times10^{{-4}}$, MASE {f(r['fp_mase'],3)}}}\\\\")
            cur = r["dataset"]
        cfg = {"U3": "INT3", "HAWQ-MSE@3": "HAWQ-MSE @3", "JERA@3": "JERA @3"}[r["config"]]
        body.append(f"{cfg} & {f(r['dmase_pct'],2,True)} & {f(r['cov'],3)} & "
                    f"{ci(r,'dbrier_x1e4','dbrier_lo','dbrier_hi',1)} & {ci(r,'dep_x1e4','dep_lo','dep_hi',2)} & "
                    f"{ci(r,'dexpbrier_x1e4','dexpbrier_lo','dexpbrier_hi',1)} \\\\")
    w("tab_fresh.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Confirmatory re-test of G1 on fresh synthetic "
      "test streams (new simulation seed, same process; trained models, allocations and recalibration unchanged). "
      "Columns as in Table~\\ref{tab:premise}; last column: expected Brier excess against the truth ($10^{-4}$). "
      "95\\% hierarchical bootstrap CIs.}\\label{tab:fresh}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nConfig & $\\Delta$MASE & Cov & $\\Delta$Brier [CI] & Dep.-only [CI] & "
      "exp.\\ Brier [CI]\\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_tune():
    """Validation-only base-model grid (results/tune_base.csv): mean over the tuning seeds."""
    rows = rd("tune_base.csv")
    if not rows:
        return
    dsets = [d for d in C.DATASETS if any(r["dataset"] == d for r in rows)]
    specs = sorted({int(r["spec"]) for r in rows})
    mean = lambda d, k, key: sum(float(r[key]) for r in rows if r["dataset"] == d and int(r["spec"]) == k) / \
        max(1, sum(1 for r in rows if r["dataset"] == d and int(r["spec"]) == k))
    best = {d: min(specs, key=lambda k: mean(d, k, "nll_sel")) for d in dsets}
    body = []
    for k in specs:
        r0 = next(r for r in rows if int(r["spec"]) == k)
        anc = {"none": "none", "mix": "mix", "mix_rel": "mix+rel"}[r0["anchor"]]
        cells = []
        for d in dsets:
            nll, ms = f(mean(d, k, "nll_sel"), 3), f(mean(d, k, "mase_sel"), 3)
            cells.append(f"\\textbf{{{nll}}} & \\textbf{{{ms}}}" if best[d] == k else f"{nll} & {ms}")
        body.append(f"{anc} & {r0['lookback']} & {r0['hidden']} & " + " & ".join(cells) + " \\\\")
    ref = []
    for key, lab in (("mase_snaive_sel", "seasonal-naive"), ("mase_persist_sel", "persistence")):
        ref.append(f"\\multicolumn{{3}}{{@{{}}l}}{{{lab}}} & " +
                   " & ".join(f"-- & {f(mean(d, specs[0], key), 3)}" for d in dsets) + " \\\\")
    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{DNAME[d]}}}" for d in dsets)
    cm = " ".join(f"\\cmidrule(lr){{{4 + 2*i}-{5 + 2*i}}}" for i in range(len(dsets)))
    w("tab_tune.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Post-freeze base-model selection on the "
      "\\emph{selection half of the validation period} (test data never used): joint NLL per coordinate and MASE of "
      "the recalibrated median, mean over seeds 0--1. Anchor: none (with $L=48$ and width 256 this is the frozen original model), learned "
      "persistence/seasonal-naive mix, or mix with history relative to its last value (+rel). Bold: chosen by the "
      "pre-set rule (lowest NLL).}\\label{tab:tune}\n\\scriptsize\n\\begin{tabular}{@{}lrr" + "rr" * len(dsets) +
      "@{}}\n\\toprule\n & & & " + hdr + "\\\\\n" + cm + "\nanchor & $L$ & width & " +
      " & ".join(["NLL & MASE"] * len(dsets)) + "\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\midrule\n" + "\n".join(ref) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ------------------------------------------------------------------ protocol P2 (fresh_paths.py)
P2Q = {"R_x1e4": ("R", 1), "T_x1e4": ("T", 1), "Rsingle_x1e4": ("Rm", 1), "Tsingle_x1e4": ("Tm", 1),
       "Rrel_pct": ("Rrel", 2), "Rsinglerel_pct": ("Rmrel", 2), "dCRPS_pct": ("Crps", 2), "dES_pct": ("Es", 2),
       "dMASE_pct": ("Mase", 2), "Rdep_x1e4": ("Rdep", 2), "Rdep_bonf_x1e4": ("RdepB", 2), "Tdep_x1e4": ("Tdep", 2),
       "rho": ("Rho", 2), "brier_cond_x1e4": ("CondR", 1), "sq_cond_x1e4": ("CondT", 1),
       "brier_m_cond_x1e4": ("CondRm", 1), "sq_m_cond_x1e4": ("CondTm", 1),
       "brier_removed_share": ("CondRShare", 0), "sq_removed_share": ("CondTShare", 0),
       "brier_m_removed_share": ("CondRmShare", 0), "sq_m_removed_share": ("CondTmShare", 0),
       "fp_cond_minus_glob_brier_x1e4": ("FPCondR", 1), "fp_cond_minus_glob_sq_x1e4": ("FPCondT", 1)}
P2C = {"U3": "UT", "HAWQ-MSE@3": "HM", "JERA@3": "JE", "FP32": "FP"}
KW = ["Ka", "Kb", "Kc", "Kd", "Ke", "Kf", "Kg", "Kh", "Ki", "Kj", "Kk", "Kl"]
ANAME = {"none": "none", "mix": "mix", "mix_rel": "mix+rel"}


def p2_rows():
    return rd("fresh_paths.csv")


def p2_get(rows, d, b, c, q):
    return next((r for r in rows if r["dataset"] == d and r["block"] == b and r["config"] == c and r["quantity"] == q), None)


def p2_macros():
    rows, out = p2_rows(), {}
    if not rows:
        return out
    for r in rows:
        if r["quantity"] not in P2Q:
            continue
        nm, nd = P2Q[r["quantity"]]
        c = P2C.get(r["config"]) if r["block"] != "grid" else KW[int(r["config"][1:])]
        p = "Pt" + DABBR[r["dataset"]] + c + nm
        share = "share" in r["quantity"]
        val = (lambda x: f"{100 * float(x):.0f}") if share else \
            ((lambda x: f"{float(x):.2f}") if nm == "Rho" else (lambda x: sg(x, nd)))
        out[p] = val(r["mean"])
        out[p + "Lo"], out[p + "Hi"] = val(r["lo"]), val(r["hi"])
        if r.get("t_lo") not in (None, ""):
            out[p + "TLo"], out[p + "THi"] = val(r["t_lo"]), val(r["t_hi"])
        if r.get("seeds_pos") not in (None, ""):
            out[p + "Seeds"], out[p + "Paths"] = r["seeds_pos"], r["paths_pos"]
    js = json.load(open(os.path.join(R, "fresh_paths.json")))
    dec = js["decisions"]
    gr = [r for r in rows if r["block"] == "grid" and r["quantity"] == "R_x1e4"]
    pairs = [(r, next(o for o in gr if o["dataset"] == r["dataset"] and o["anchor"] == r["anchor"]
                      and o["lookback"] == r["lookback"] and o["hidden"] == "256")) for r in gr if r["hidden"] == "128"]
    out["PtWidthPairs"] = str(len(pairs))
    out["PtWidthNarrower"] = str(sum(float(a["mean"]) > float(b["mean"]) for a, b in pairs))
    out["PtGOneA"] = "passed" if dec["G1a_multipath"]["passed"] else "failed"
    out["PtGOneB"] = "passed" if dec["G1b_multipath"]["passed"] else "failed"
    out["PtArchHolds"] = str(dec["architecture_holds_count"])
    out["PtArchN"] = str(len(dec["architecture_holds"]))
    out["PtReframe"] = "yes" if dec["reframe_as_conditional_calibration"] else "no"
    rr = [float(p2_get(rows, d, "deployed", "U3", "Rrel_pct")["mean"]) for d in ("synth_gauss", "synth_t4")]
    out["PtRelMin"], out["PtRelMax"] = f"{min(rr):.1f}", f"{max(rr):.1f}"
    gl = [float(r["lo"]) for r in gr]
    out["PtArchCIs"] = str(len(gl))
    out["PtArchMinLo"] = f"{min(gl):.1f}"
    for d in ("synth_gauss", "synth_t4"):
        g = js["deployed"][d]
        out["Pt" + DABBR[d] + "FPBrier"] = f"{1e4 * g['fp_brier']:.1f}"
        out["Pt" + DABBR[d] + "FPBrierMin"] = f"{1e4 * g['fp_brier_path_min']:.1f}"
        out["Pt" + DABBR[d] + "FPBrierMax"] = f"{1e4 * g['fp_brier_path_max']:.1f}"
        out["Pt" + DABBR[d] + "FPMase"] = f"{g['fp_mase']:.3f}"
        for k, v in js["grid"][d].items():
            out["Pt" + DABBR[d] + KW[int(k)] + "FPMase"] = f"{v['fp_mase']:.3f}"
        for c in ("U3", "HAWQ-MSE@3", "JERA@3"):
            rh = g["D"][c]["rho"]
            out["Pt" + DABBR[d] + P2C[c] + "Nj"] = f"{rh['Nj_pct']:.2f}"
            out["Pt" + DABBR[d] + P2C[c] + "Ns"] = f"{rh['Ns_pct']:.2f}"
            out["Pt" + DABBR[d] + P2C[c] + "Cov"] = f"{g['D'][c]['cov']:.3f}"
            out["Pt" + DABBR[d] + P2C[c] + "CovDev"] = f"{g['D'][c]['covdev']:.3f}"
    return out


def tab_p2():
    rows = p2_rows()
    if not rows:
        return
    body = []
    for d in ("synth_gauss", "synth_t4"):
        body.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{DNAME[d]}}}}}\\\\")
        for c, nm in (("U3", "INT3"), ("HAWQ-MSE@3", "HAWQ-MSE@3"), ("JERA@3", "JERA@3")):
            g = lambda q: p2_get(rows, d, "deployed", c, q)
            dep = g("Rdep_bonf_x1e4")
            rho = g("rho")
            body.append(f"{nm} & {f(g('dMASE_pct')['mean'], 2, True)} & {f(g('dCRPS_pct')['mean'], 2, True)} & "
                        f"{f(g('Rsingle_x1e4')['mean'], 1, True)} & {ci(g('R_x1e4'), 'mean', 'lo', 'hi', 1)} & "
                        f"{f(g('T_x1e4')['mean'], 1, True)} & "
                        f"{ci(dep, 'mean', 'lo', 'hi', 2) if dep else '--'} & "
                        f"{f(rho['mean'], 2)} [{f(rho['lo'], 2)}, {f(rho['hi'], 2)}] \\\\")
        if d == "synth_gauss":
            body.append("\\midrule")
    w("tab_p2.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Protocol P2: confirmatory test on \\PtK\\ fresh, never-used "
      "paths per synthetic process (deployed models, \\NSeeds\\ seeds; recalibration, scaler and thresholds from the "
      "original data). Differences to recalibrated FP32: $\\Delta$MASE and per-coordinate $\\Delta$CRPS in \\%; "
      "Brier differences in $10^{-4}$ for 216 single-channel exceedance events (realised) and the 31 joint events "
      "(realised, and against the true probabilities: ``truth''); dependence-only: FP32 marginals with the quantised "
      "copula, with 97.5\\% CIs (Bonferroni over its two configurations); $\\rho$: truth-based joint excess over single-channel excess, each normalised by the Bernoulli variance "
      "$p^\\ast(1-p^\\ast)$ of its family ($\\rho>1$: joint events degrade more). 95\\% crossed bootstrap CIs over "
      "paths and seeds.}\\label{tab:p2}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nConfig & $\\Delta$MASE & $\\Delta$CRPS & Single-ch.\\ $\\Delta$Brier & "
      "Joint $\\Delta$Brier & Joint, truth & Dep.-only $\\Delta$Brier & $\\rho$\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def tab_arch():
    rows = p2_rows()
    if not rows:
        return
    js = json.load(open(os.path.join(R, "fresh_paths.json")))
    holds = js["decisions"]["architecture_holds"]
    import tune_base
    body = []
    for k, g in enumerate(tune_base.GRID):
        tag = ""
        if k == 1:
            tag = "$^{\\ast}$"
        if C.BASE["synth_gauss"]["anchor"] == g["anchor"] and g["lookback"] == 48 and g["hidden"] == 128:
            tag += "$^{\\mathrm{G}}$"
        if C.BASE["synth_t4"]["anchor"] == g["anchor"] and g["lookback"] == 48 and g["hidden"] == 128:
            tag += "$^{\\mathrm{t}}$"
        cells = []
        for d in ("synth_gauss", "synth_t4"):
            fm = js["grid"][d][str(k)]["fp_mase"]
            r = p2_get(rows, d, "grid", f"k{k}", "R_x1e4")
            t = p2_get(rows, d, "grid", f"k{k}", "T_x1e4")
            cells.append(f"{fm:.3f} & {ci(r, 'mean', 'lo', 'hi', 1)} & {f(t['mean'], 1, True)}")
        body.append(f"{ANAME[g['anchor']]}{tag} & {g['lookback']} & {g['hidden']} & " + " & ".join(cells) +
                    f" & {'yes' if holds[str(k)] else 'no'} \\\\")
    w("tab_arch.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Architecture sweep under protocol P2: uniform INT3 "
      "after per-channel recalibration for all \\PtArchN\\ base-model specifications of the validation grid (\\NSeeds\\ "
      "seeds each, \\PtK\\ fresh paths, every 4th test origin). MASE of recalibrated FP32; realised joint-event "
      "$\\Delta$Brier ($10^{-4}$, 95\\% crossed bootstrap CI) and its truth-based counterpart. ``Holds'': CI above zero on "
      "both streams. $^{\\ast}$original (pre-freeze) architecture; $^{\\mathrm{G}}$/$^{\\mathrm{t}}$deployed on "
      "Synth-Gauss / Synth-$t_4$.}\\label{tab:arch}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n& & & \\multicolumn{3}{c}{Synth-Gauss} & "
      "\\multicolumn{3}{c}{Synth-$t_4$} & \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\nAnchor & $L$ & Width & MASE & "
      "$\\Delta$Brier [CI] & truth & MASE & $\\Delta$Brier [CI] & truth & Holds\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


# ---------------------------------------------------------------- post-hoc decomposition (decomp.py)
DCQ = {"bs": "BS", "mcb": "MCB", "dsc": "DSC", "t": "T", "t_mcb": "TMCB", "t_li": "TLI"}


def decomp_macros():
    p = os.path.join(R, "decomp.json")
    if not os.path.exists(p):
        return {}
    js, out = json.load(open(p)), {}

    def put(name, r, fmt):
        out[name], out[name + "Lo"], out[name + "Hi"] = fmt(r["mean"]), fmt(r["lo"]), fmt(r["hi"])

    pct = lambda x: f"{100 * float(x):.0f}"
    two = lambda x: f"{float(x):.2f}"
    for d, D in js["synth"].items():
        for fam, F in (("J", "joint"), ("S", "single")):
            for cfg in ("U3", "HAWQ-MSE@3"):
                o = D[F][cfg]
                for k, nm in DCQ.items():
                    put("Dc" + DABBR[d] + P2C[cfg] + fam + nm, o[k], lambda x: sg(x, 1))
                    out["Dc" + DABBR[d] + P2C[cfg] + fam + nm + "Paths"] = str(o[k]["paths_pos"])
                put("Dc" + DABBR[d] + P2C[cfg] + fam + "DscShare", o["dsc_share"], pct)
                put("Dc" + DABBR[d] + P2C[cfg] + fam + "LiShare", o["li_share"], pct)
        for cfg in ("U3", "HAWQ-MSE@3"):
            put("Dc" + DABBR[d] + P2C[cfg] + "RhoRel", D["rho_rel"][cfg], two)
    for d, D in js["real"].items():
        for cfg in ("U3", "HAWQ-MSE@3"):
            o = D[cfg]
            for k, nm in (("joint_dbs", "JBS"), ("joint_dmcb", "JMCB"), ("joint_ddsc", "JDSC"), ("single_dbs", "SBS"),
                          ("single_dmcb", "SMCB"), ("single_ddsc", "SDSC")):
                put("Dx" + DABBR[d] + P2C[cfg] + nm, o[k], lambda x: sg(x, 1))
            for k, nm in (("joint_rel", "JRel"), ("single_rel", "SRel"), ("crps", "Crps")):
                put("Dx" + DABBR[d] + P2C[cfg] + nm, o[k], lambda x: sg(x, 2))
            put("Dx" + DABBR[d] + P2C[cfg] + "RhoRel", o["rho_rel"], two)
    out["DcArchPearson"] = f"{js['arch_assoc']['pearson']:.2f}"
    out["DcArchSpearman"] = f"{js['arch_assoc']['spearman']:.2f}"
    out["DcArchN"] = str(js["arch_assoc"]["n"])
    return out


def tab_decomp():
    p = os.path.join(R, "decomp.json")
    if not os.path.exists(p):
        return
    js = json.load(open(p))
    c1 = lambda r: f"{f(r['mean'], 1, True)} [{f(r['lo'], 1, True)}, {f(r['hi'], 1, True)}]"
    body = []
    for d in ("synth_gauss", "synth_t4"):
        body.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{DNAME[d]}}}}}\\\\")
        for cfg, nm in (("U3", "INT3"), ("HAWQ-MSE@3", "HAWQ-MSE@3")):
            for fam, fn in (("joint", "joint"), ("single", "single-ch.")):
                o = js["synth"][d][fam][cfg]
                body.append(f"{nm} & {fn} & {c1(o['bs'])} & {c1(o['mcb'])} & {c1(o['dsc'])} & "
                            f"{f(100 * float(o['dsc_share']['mean']), 0)} & {f(o['t']['mean'], 1, True)} & "
                            f"{f(o['t_mcb']['mean'], 1, True)} & {f(o['t_li']['mean'], 1, True)}\\\\")
        if d == "synth_gauss":
            body.append("\\midrule")
    w("tab_decomp.tex", "\\begin{table*}[t]\n\\centering\n\\caption{CORP reliability/resolution decomposition "
      "(post hoc) of the recalibrated event Brier scores on the \\PtK\\ protocol-P2 paths, as differences to "
      "recalibrated FP32 ($10^{-4}$; 95\\% crossed bootstrap CIs over paths and seeds; averages over the 31 joint or "
      "216 single-channel events). $\\Delta$BS $=\\Delta$MCB $-\\,\\Delta$DSC, since the uncertainty term is shared. "
      "MCB: miscalibration given the forecast value (removable by an in-sample per-event isotonic map); DSC: "
      "discrimination (resolution). Lost DSC: $-\\Delta$DSC$/\\Delta$BS in \\%. Truth-based: squared error against the "
      "true probability ($\\Delta T$), split into a part removable by isotonic regression of the true probability on the "
      "forecast (MCB$^\\ast$) and the remainder (lost information, LI$^\\ast$).}\\label{tab:decomp}\n"
      "\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n"
      "& & \\multicolumn{4}{c}{Realised (CORP)} & \\multicolumn{3}{c}{Truth-based}\\\\\n"
      "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\nConfig & Events & $\\Delta$BS & $\\Delta$MCB & $\\Delta$DSC & Lost DSC "
      "& $\\Delta T$ & $\\Delta$MCB$^\\ast$ & $\\Delta$LI$^\\ast$\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    body = []
    c2 = lambda r: f"{f(r['mean'], 2, True)} [{f(r['lo'], 2, True)}, {f(r['hi'], 2, True)}]"
    for d in C.DATASETS:
        for cfg, nm in (("U3", "INT3"), ("HAWQ-MSE@3", "HAWQ-MSE@3")):
            o = js["real"][d][cfg]
            body.append(f"{DNAME[d] if cfg == 'U3' else ''} & {nm} & {c2(o['crps'])} & {c2(o['single_rel'])} & "
                        f"{c2(o['joint_rel'])} & {f(o['rho_rel']['mean'], 2)} [{f(o['rho_rel']['lo'], 2)}, {f(o['rho_rel']['hi'], 2)}] & "
                        f"{f(o['joint_dmcb']['mean'], 1, True)} & "
                        f"{f(o['joint_ddsc']['mean'], 1, True)}\\\\")
    w("tab_realmarg.tex", "\\begin{table*}[t]\n\\centering\n\\caption{Marginal controls on the original test split "
      "of every stream (post hoc, descriptive; \\NSeeds\\ seeds, hierarchical seed\\,$\\times$\\,block bootstrap "
      "95\\% CIs). Changes relative to recalibrated FP32 in \\%: per-coordinate CRPS, Brier score of the single-channel "
      "exceedance events at the training 90/95/99\\% quantiles, and of the 31 joint events. $\\rho_{\\mathrm{rel}}$: "
      "relative joint change over relative single-channel change ($>1$: joint events degrade more), the realised "
      "analogue of $\\rho$ in Table~\\ref{tab:p2}. Last two columns: CORP $\\Delta$MCB and $\\Delta$DSC of the joint "
      "events ($10^{-4}$).}\\label{tab:realmarg}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
      "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\nStream & Config & $\\Delta$CRPS & Single-ch.\\ $\\Delta$BS & "
      "Joint $\\Delta$BS & $\\rho_{\\mathrm{rel}}$ & $\\Delta$MCB & $\\Delta$DSC\\\\\n\\midrule\n" + "\n".join(body) +
      "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


if __name__ == "__main__":
    tab_p2()
    tab_decomp()
    tab_arch()
    tab_tune()
    tab_fresh()
    tab_datasets()
    tab_premise()
    for bb in C.BUDGET_BITS:
        tab_alloc(bb, "tab:alloc" if bb == C.PRIMARY_BUDGET else f"tab:alloc{budget_tag(bb).replace('.', '')}")
        if bb == C.PRIMARY_BUDGET:
            fig_bar(bb)
    tab_ablation()
    tab_stats_all()
    tab_systems()
    tab_extras()
    tab_robust()
    tab_family()
    fig_dose()
    fig_reliability()
    macros()
    print("rendered to", OUT)
