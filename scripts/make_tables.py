"""Turns the stored result cells into everything the paper shows: LaTeX tables, the CSV behind the main figure, and paper/generated/numbers.tex (one macro per number used in the text, so no number in the paper is typed by hand).
Reporting follows the DLBAC paper: F1 (also FPR, TPR, precision in the appendix) at threshold 0.5, pooled over the four operations; a paired t-test across the 8 datasets, p < 0.05, as the DLBAC paper uses for its RF comparison. A difference is the mean over the 8 datasets of (mean over seeds).
usage (from the repository root): python -I scripts/make_tables.py"""
import csv, os, re, sys
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import analyze as A
import json
ROOT, OUT = "results", "paper/generated"; os.makedirs(OUT, exist_ok=True)
DS = A.DS; SHORT = {d: d.replace("u", "U", 1) for d in DS}
R = A.read(ROOT, "e1", "f1", "g1", "j1", "m1"); RC = A.read(ROOT, "e3", "f3")
camel = lambda s: "".join(w.capitalize() for w in s.split("_"))
NAME = {"resnet": "ResNet (authors' recipe)", "resnet_eq": "ResNet + indicators", "resnet_head": "ResNet, hidden-layer head", "resnet_eq_head": "ResNet, hidden-layer head + indicators", "resnet_tuned": "ResNet, tuned (12 configurations)",
        "rf_theirs": "RF, default configuration", "svm_theirs": "SVM, default configuration", "mlp_raw_theirs": "MLP, default configuration",
        "rf_tuned": "RF, tuned", "gb_tuned": "GB, tuned", "mlp_tuned": "MLP, tuned (one-hot)", "svm_tuned": "SVM, tuned (one-hot)",
        "rf_tuned_eq": "RF, tuned + indicators", "gb_tuned_eq": "GB, tuned + indicators", "mlp_tuned_eq": "MLP, tuned + indicators", "svm_tuned_eq": "SVM, tuned + indicators"}
GROUP = {"resnet": "ResNet", "resnet_eq": "ResNet", "resnet_head": "ResNet", "resnet_eq_head": "ResNet", "resnet_tuned": "ResNet", "rf_theirs": "default", "svm_theirs": "default", "mlp_raw_theirs": "default",
         "rf_tuned": "tuned", "gb_tuned": "tuned", "mlp_tuned": "tuned", "svm_tuned": "tuned", "rf_tuned_eq": "tuned + indicators", "gb_tuned_eq": "tuned + indicators", "mlp_tuned_eq": "tuned + indicators", "svm_tuned_eq": "tuned + indicators"}
NAME.update({"rf_theirs_eq": "RF, default configuration + indicators", "svm_theirs_eq": "SVM, default configuration + indicators", "mlp_raw_theirs_eq": "MLP, default configuration + indicators"})
GROUP.update({"rf_theirs_eq": "default + indicators", "svm_theirs_eq": "default + indicators", "mlp_raw_theirs_eq": "default + indicators"})
OH = ["mlp_onehot_theirs", "svm_onehot_theirs", "mlp_onehot_theirs_eq", "svm_onehot_theirs_eq"]  # results/j1: the default MLP and SVM on one-hot input (docs/plan_followups.md, experiment A)
NAME.update(dict(zip(OH, ["MLP, default settings, one-hot", "SVM, default settings, one-hot", "MLP, default settings, one-hot + indicators", "SVM, default settings, one-hot + indicators"])))
GROUP.update(dict(zip(OH, ["default, one-hot"] * 2 + ["default, one-hot + indicators"] * 2)))
F = lambda m, key="f1": A.ds_mean(R, m, lambda r: r[key])            # (8,) mean over seeds, per dataset
FS = lambda m, s, key="f1": np.array([R[(d, s)][m][key] for d in DS])  # (8,) one seed
CF = lambda m, s: A.ds_mean(RC, m, lambda r: (r["per_set"].get(s) or {}).get("f1"))
for m in NAME: assert not np.isnan(F(m)).any(), f"missing cells for {m}"
M = {}  # macro name -> text
f4 = lambda x: f"{x:.4f}"; sgn = lambda x: f"{x:+.4f}" if round(x, 4) != 0 else "0.0000"; pf = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"; pf4 = lambda p: "$<$0.0001" if p < 0.0001 else f"{p:.4f}"
for m in NAME: M["f" + camel(m)] = f4(F(m).mean())
bd = lambda s, on=True: f"\\textbf{{{s}}}" if on else s; star = lambda p: "$^{*}$" if p < .05 else ""  # table marks: bold, and a star on a difference with p < 0.05 (unrounded p)
def best(vals, nd=4, low=False):  # vals formatted to nd decimals, the best one (highest; lowest when low) in bold, and every value that equals it after rounding
    s = [f"{v:.{nd}f}" for v in vals]; b = f"{(min if low else max)(vals):.{nd}f}"; return [bd(x, x == b) for x in s]
pt = lambda v: str((abs(Decimal(v)) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))  # "0.9398" -> "94.0", "+0.0049" -> "0.5": percentage points, one decimal
assert best([.91234, .91226, .9]) == ["\\textbf{0.9123}", "\\textbf{0.9123}", "0.9000"] and best([.2, .1], low=True) == ["0.2000", "\\textbf{0.1000}"] and (pt("0.9398"), pt("+0.0049"), pt("-0.0395")) == ("94.0", "0.5", "4.0"), "table helpers"  # self-check: ties after rounding are both bold; lowest for low=True

# ---------- Table: ResNet minus each model (ladder) ----------
order = ["rf_theirs", "mlp_raw_theirs", "svm_theirs", "mlp_onehot_theirs", "svm_onehot_theirs", "rf_theirs_eq", "mlp_raw_theirs_eq", "svm_theirs_eq", "mlp_onehot_theirs_eq", "svm_onehot_theirs_eq", "rf_tuned", "gb_tuned", "mlp_tuned", "svm_tuned", "rf_tuned_eq", "gb_tuned_eq", "mlp_tuned_eq", "svm_tuned_eq"]
rows = []
for m in order:
    d = F("resnet") - F(m); p = stats.ttest_rel(F("resnet"), F(m)).pvalue; rows.append((m, F(m).mean(), d.mean(), int((d > 0).sum()), p))
with open(f"{OUT}/tab_ladder.tex", "w") as f:
    f.write("\\begin{tabular}{llrrrr}\n\\toprule\nBaseline & Setting & F1 & \\shortstack{ResNet\\\\minus baseline} & \\shortstack{Datasets won\\\\by ResNet} & $p$ \\\\\n\\midrule\n")
    prev = None
    for m, mean, d, w, p in rows:
        if prev and GROUP[m] != prev: f.write("\\midrule\n")
        prev = GROUP[m]; fam = {"rf": "RF", "gb": "GB", "mlp": "MLP", "svm": "SVM"}[m.split("_")[0]]
        f.write(f"{fam} & {GROUP[m]} & {bd(f'{mean:.4f}', d < 0)} & {bd(f'{d:+.4f}', d < 0)}{star(p)} & {w} of 8 & {pf(p)} \\\\\n")  # bold: the baseline is ahead of the ResNet
    f.write("\\bottomrule\n\\end{tabular}\n")
    for m, mean, d, w, p in rows:
        M["d" + camel(m)] = sgn(d); M["w" + camel(m)] = str(w); M["p" + camel(m)] = pf(p)
print("ResNet minus each baseline (paired t-test over the 8 datasets):"); [print(f"  {NAME[m]:40s} F1 {mean:.4f} diff {d:+.4f} won {w}/8 p {p:.3f}") for m, mean, d, w, p in rows]
print("Rule A1 inputs (docs/plan_followups.md), ResNet lead / datasets won / p:"); [print(f"  {NAME[m]:48s} lead {d:+.4f} won {w}/8 p {p:.4f}") for m, mean, d, w, p in rows if m in OH]

# ---------- Gain from the indicators, per family ----------
gains = {}
for fam in ("rf", "gb", "mlp", "svm"):
    a, b = F(f"{fam}_tuned"), F(f"{fam}_tuned_eq"); gains[fam] = (b - a).mean(); M["gain" + fam.capitalize()] = sgn(gains[fam]); M["gainWins" + fam.capitalize()] = str(int(((b - a) > 0).sum()))
print("gain from the 64 indicators:", {k: round(float(v), 4) for k, v in gains.items()}, {fam: M["gainWins" + fam.capitalize()] + "/8" for fam in gains})

# ---------- ResNet variants ----------
def vmac(tag, x, y):  # x minus y per dataset: mean difference, paired t-test over the datasets, star (unrounded p), datasets where x is higher
    d = x - y; p = stats.ttest_rel(x, y).pvalue; M["v" + tag] = sgn(d.mean()); M["vp" + tag] = pf(p); M["vs" + tag] = star(p); M["vw" + tag] = str(int((d > 0).sum()))
for a, b, tag in (("resnet_head", "resnet", "HeadVsResnet"), ("resnet_eq_head", "resnet_head", "IndicatorsOnHead"), ("resnet_eq", "resnet", "IndicatorsOnResnet"), ("resnet_eq_head", "resnet_eq", "HeadEqVsEq"), ("resnet_head", "gb_tuned_eq", "HeadVsGbEq"), ("resnet_head", "mlp_tuned_eq", "HeadVsMlpEq"), ("resnet_head", "rf_tuned_eq", "HeadVsRfEq"), ("resnet_head", "svm_tuned_eq", "HeadVsSvmEq"), ("resnet_tuned", "resnet", "TunedVsResnet"), ("resnet_head", "resnet_tuned", "HeadVsTuned"), ("resnet_head", "rf_tuned", "HeadVsRfTuned"), ("resnet_head", "mlp_tuned", "HeadVsMlpTuned"), ("resnet_head", "gb_tuned", "HeadVsGbTuned"), ("resnet_head", "svm_tuned", "HeadVsSvmTuned")):
    vmac(tag, F(a), F(b))  # vs: star for the hand-written hidden-layer table, empty when the unrounded p >= 0.05
print("hidden-layer head vs ResNet:", M["vHeadVsResnet"], "won", M["vwHeadVsResnet"], "/8; indicators on top of the head:", M["vIndicatorsOnHead"], "; head vs GB+eq", M["vHeadVsGbEq"])
print("tuned ResNet vs authors' ResNet:", M["vTunedVsResnet"], "won", M["vwTunedVsResnet"], "/8 p", M["vpTunedVsResnet"], "| hidden-layer head vs tuned ResNet:", M["vHeadVsTuned"], "won", M["vwHeadVsTuned"], "/8 p", M["vpHeadVsTuned"])

# ---------- Table: tuned ResNet minus each model (experiment C; four decimals in p, because one p is 0.0499) ----------
tun = ["rf_tuned", "gb_tuned", "mlp_tuned", "svm_tuned", "rf_tuned_eq", "gb_tuned_eq", "mlp_tuned_eq", "svm_tuned_eq", "mlp_onehot_theirs", "svm_onehot_theirs", "mlp_onehot_theirs_eq", "svm_onehot_theirs_eq"]
rowsT = []
for m in tun:
    d = F("resnet_tuned") - F(m); p = stats.ttest_rel(F("resnet_tuned"), F(m)).pvalue; rowsT.append((m, F(m).mean(), d.mean(), int((d > 0).sum()), p))
with open(f"{OUT}/tab_tuned.tex", "w") as f:
    f.write("\\begin{tabular}{llrrrr}\n\\toprule\nBaseline & Setting & F1 & \\shortstack{Tuned ResNet\\\\minus baseline} & \\shortstack{Datasets won\\\\by tuned ResNet} & $p$ \\\\\n\\midrule\n")
    prev = None
    for m, mean, d, w, p in rowsT:
        if prev and GROUP[m] != prev: f.write("\\midrule\n")
        prev = GROUP[m]; fam = {"rf": "RF", "gb": "GB", "mlp": "MLP", "svm": "SVM"}[m.split("_")[0]]
        f.write(f"{fam} & {GROUP[m]} & {bd(f'{mean:.4f}', d < 0)} & {bd(f'{d:+.4f}', d < 0)}{star(p)} & {w} of 8 & {pf4(p)} \\\\\n"); M["td" + camel(m)] = sgn(d); M["tw" + camel(m)] = str(w); M["tp" + camel(m)] = pf4(p)
    f.write("\\bottomrule\n\\end{tabular}\n")
print("Tuned ResNet minus each model (paired t-test over the 8 datasets):"); [print(f"  {NAME[m]:48s} F1 {mean:.4f} diff {d:+.4f} won {w}/8 p {p:.4f}") for m, mean, d, w, p in rowsT]

# ---------- Seeds: the orderings the text states, checked in every seed ----------
seeds = sorted({k[1] for k in R}); rowsS = []; ok_cfg = ok_ind = True
for s_ in seeds:
    r = {m: FS(m, s_).mean() for m in NAME}; row = [s_, r["resnet"]]
    for fam, d0 in (("rf", "rf_theirs"), ("mlp", "mlp_raw_theirs"), ("svm", "svm_theirs")):
        c = r[d0] < r[f"{fam}_tuned"]; i0 = r[d0] < r[d0 + "_eq"]; i1 = r[f"{fam}_tuned"] < r[f"{fam}_tuned_eq"]; ok_cfg &= c; ok_ind &= bool(i0 and i1)
        row += [r[d0], r[d0 + "_eq"], r[f"{fam}_tuned"], r[f"{fam}_tuned_eq"], c, i0, i1]
    i1 = r["gb_tuned"] < r["gb_tuned_eq"]; ok_ind &= bool(i1); row += [r["gb_tuned"], r["gb_tuned_eq"], i1] + [r[m] for m in OH]; rowsS.append(row)
with open(f"{OUT}/seed_check.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "resnet"] + [f"{fam}_{c}" for fam in ("rf", "mlp", "svm") for c in ("default", "default_eq", "tuned", "tuned_eq", "tuned_gt_default", "default_eq_gt_default", "tuned_eq_gt_tuned")] + ["gb_tuned", "gb_tuned_eq", "gb_eq_gt"] + OH)
    [w.writerow([x if not isinstance(x, float) else f"{x:.4f}" for x in r]) for r in rowsS]
M["seedOrderConfig"] = f"all {len(seeds)} seeds" if ok_cfg else "not in every seed"; M["seedOrderIndicators"] = f"all {len(seeds)} seeds" if ok_ind else "not in every seed"; M["nSeeds"] = str(len(seeds))
sd = lambda m: float(np.std([FS(m, s).mean() for s in seeds], ddof=1)); M["seedSdResnet"] = f4(sd("resnet"))
M["seedSdDsResnet"] = f4(np.std([FS("resnet", s) for s in seeds], axis=0, ddof=1).mean())  # authors' ResNet: the standard deviation over seeds, averaged over the 8 datasets
print("per seed: tuned > default for RF, MLP, SVM:", ok_cfg, "| indicators raise every family, default and tuned:", ok_ind, "| ResNet std over seeds of the 8-dataset mean:", M["seedSdResnet"])

# ---------- Figure data ----------
with open(f"{OUT}/ladder.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "name", "group", "f1", "std_over_seeds"])
    for m in sorted(NAME, key=lambda m: F(m).mean()): w.writerow([m, NAME[m], GROUP[m], f"{F(m).mean():.4f}", f"{sd(m):.4f}"])
with open(f"{OUT}/spread.csv", "w", newline="") as f:  # the paper's robustness claim: spread of the per-dataset F1 over the 8 datasets
    w = csv.writer(f); w.writerow(["model", "name", "std_over_datasets"]); [w.writerow([m, NAME[m], f"{F(m).std(ddof=1):.4f}"]) for m in sorted(NAME, key=lambda m: F(m).std(ddof=1))]

# ---------- Reproduction check against the published figures (chart-read, +-0.015) ----------
T = json.load(open("data/paper_targets.json")); tol = T["tolerance_prestated"]["f1_tpr_precision_abs"]; mine = {"dlbac_r": "resnet", "rf": "rf_theirs", "svm": "svm_theirs", "mlp": "mlp_raw_theirs"}; within = n = 0; outside = []
with open(f"{OUT}/tab_reproduction.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{ResNet} & \\multicolumn{2}{c}{RF} & \\multicolumn{2}{c}{MLP} & \\multicolumn{2}{c}{SVM} \\\\\nDataset & paper & ours & paper & ours & paper & ours & paper & ours \\\\\n\\midrule\n")
    for i, d in enumerate(DS):
        cells = [d]
        for k in ("dlbac_r", "rf", "mlp", "svm"):
            t = T["datasets"][d][k]["f1"]; o = F(mine[k])[i]; n += 1; within += abs(t - o) <= tol; cells += [f"{t:.3f}", f"{o:.3f}" if abs(t - o) <= tol else f"\\textbf{{{o:.3f}}}"]; (None if abs(t - o) <= tol else outside.append(f"{d} {k} paper {t:.3f} ours {o:.3f}"))
        f.write(" & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print("outside the tolerance:", *outside, sep="\n  "); M["reproWithin"] = str(within); M["reproCells"] = str(n); M["reproTol"] = f"{tol:.2f}"
dm = {k: float(np.mean([F(mine[k])[i] - T["datasets"][d][k]["f1"] for i, d in enumerate(DS)])) for k in mine}; M["reproMlpGap"] = sgn(dm["mlp"]); M["reproResnetGap"] = sgn(dm["dlbac_r"])
gx = float(np.mean([F("resnet")[i] - T["datasets"][d]["dlbac_r"]["f1"] for i, d in enumerate(DS) if i != DS.index("u4k-r6k-auth28k")])); M["reproResnetGapX"] = sgn(gx); assert gx < 0, f"reproduction: our ResNet must be below the published one on average without 28k: {gx:+.4f}"  # without 28k
print(f"our runs within {tol} of the chart-read published F1: {within} of {n} cells; mean (ours - paper): {({k: round(v, 3) for k, v in dm.items()})}")

# ---------- Cold splits ----------
cold_models = ["rf_tuned", "gb_tuned", "mlp_tuned", "svm_tuned", "resnet", "resnet_head", "rf_tuned_eq", "gb_tuned_eq", "mlp_tuned_eq", "svm_tuned_eq"]; SETS = ["warm"] + A.COLD
for m in cold_models: assert not np.isnan(CF(m, "warm")).any() and all(not np.isnan(CF(m, s)).any() for s in A.COLD), m
with open(f"{OUT}/tab_cold.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\nModel & Warm & User-cold & Resource-cold & Both-cold \\\\\n\\midrule\n")
    B = {s: best([CF(m, s).mean() for m in cold_models]) for s in SETS}  # best model of each column in bold
    for i, m in enumerate(cold_models):
        if i in (4, 6): f.write("\\midrule\n")
        f.write(f"{NAME[m]} & " + " & ".join(B[s][i] for s in SETS) + " \\\\\n")
        for s in SETS: M["c" + camel(m) + camel(s)] = f4(CF(m, s).mean())
    f.write("\\bottomrule\n\\end{tabular}\n")
for m in cold_models: M["drop" + camel(m)] = f4(CF(m, "warm").mean() - CF(m, "both_cold").mean())
for aware in ("rf_tuned_eq", "gb_tuned_eq", "mlp_tuned_eq", "svm_tuned_eq"):
    for s in A.COLD: M["cd" + camel(aware) + camel(s)] = sgn((CF(aware, s) - CF("resnet", s)).mean())
    for s in A.COLD: M["chd" + camel(aware) + camel(s)] = sgn((CF(aware, s) - CF("resnet_head", s)).mean())
cl = [(CF("resnet", s_) - CF("gb_tuned", s_)).mean() for s_ in A.COLD]; M["coldGbLeadMin"], M["coldGbLeadMax"] = sgn(min(cl)), sgn(max(cl))  # the ResNet's lead over the tuned GB on the three cold sets (smallest and largest), for the paper's "A to B points, not significant"
# hold-out comparisons: difference of the means over datasets (paired t-test over the datasets), for the three cold sets
CMP = [("ResNet minus tuned RF", "resnet", "rf_tuned"), ("ResNet minus tuned GB", "resnet", "gb_tuned"), ("ResNet minus tuned MLP", "resnet", "mlp_tuned"), ("ResNet minus tuned SVM", "resnet", "svm_tuned"), None,
       ("ResNet + hidden layer minus tuned RF", "resnet_head", "rf_tuned"), ("ResNet + hidden layer minus tuned GB", "resnet_head", "gb_tuned"), ("ResNet + hidden layer minus tuned MLP", "resnet_head", "mlp_tuned"), ("ResNet + hidden layer minus tuned SVM", "resnet_head", "svm_tuned"), None,
       ("RF + indicators minus ResNet", "rf_tuned_eq", "resnet"), ("GB + indicators minus ResNet", "gb_tuned_eq", "resnet"), ("MLP + indicators minus ResNet", "mlp_tuned_eq", "resnet"), ("SVM + indicators minus ResNet", "svm_tuned_eq", "resnet"), None,
       ("ResNet + hidden layer minus RF + indicators", "resnet_head", "rf_tuned_eq"), ("ResNet + hidden layer minus GB + indicators", "resnet_head", "gb_tuned_eq"), ("ResNet + hidden layer minus MLP + indicators", "resnet_head", "mlp_tuned_eq"), ("ResNet + hidden layer minus SVM + indicators", "resnet_head", "svm_tuned_eq")]
cold_p = {}
for c in CMP:
    if c is None: continue
    for s_ in A.COLD: cold_p[(c[0], s_)] = stats.ttest_rel(CF(c[1], s_), CF(c[2], s_)).pvalue
keys = list(cold_p)
with open(f"{OUT}/tab_cold_cmp.tex", "w") as f:
    f.write("\\begin{tabular}{lrrr}\n\\toprule\nComparison & User-cold & Resource-cold & Both-cold \\\\\n\\midrule\n")
    for c in CMP:
        if c is None: f.write("\\midrule\n"); continue
        lab, x, y = c; up = -1 if x.startswith("resnet") else 1; cells = []  # bold: the classical model is ahead of the ResNet variant of the pair, i.e. x minus y > 0 when x is the classical model, < 0 when x is the ResNet variant
        for s_ in A.COLD: v = (CF(x, s_) - CF(y, s_)).mean(); cells.append(f"{bd(f'{v:+.4f}', up * v > 0)}{star(cold_p[(lab, s_)])} ({pf(cold_p[(lab, s_)])})")
        f.write(f"{lab} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
grp = lambda pre: [k for k in keys if k[0].startswith(pre)]
aw, hd = grp("RF + ind") + grp("GB + ind") + grp("MLP + ind") + grp("SVM + ind"), grp("ResNet + hidden layer minus RF") + grp("ResNet + hidden layer minus GB") + grp("ResNet + hidden layer minus MLP")
M["coldAwareN"] = str(len(aw)); M["coldAwareSig"] = str(sum(cold_p[k] < .05 for k in aw)); M["coldHeadN"] = str(len(hd)); M["coldHeadSig"] = str(sum(cold_p[k] < .05 for k in hd))
for nm, pre in (("Rf", "ResNet minus tuned RF"), ("Gb", "ResNet minus tuned GB"), ("Mlp", "ResNet minus tuned MLP"), ("Svm", "ResNet minus tuned SVM")):
    M["coldRes" + nm + "PMax"] = pf(max(cold_p[k] for k in grp(pre)))
cht = {(x, s_): (CF("resnet_head", s_) - CF(f"{x.lower()}_tuned", s_)).mean() for x in ("Rf", "Gb", "Mlp", "Svm") for s_ in A.COLD}; chtP = {(x, s_): cold_p[(f"ResNet + hidden layer minus tuned {x.upper()}", s_)] for x, s_ in cht}  # hidden-layer ResNet minus the tuned models without indicators, on the three cold sets
for (x, s_), v in cht.items(): M["cht" + x + camel(s_)] = sgn(v)
M["chtMin"], M["chtMax"], M["chtN"] = sgn(min(cht.values())), sgn(max(cht.values())), str(len(cht)); M["chtSig"] = str(sum(p < .05 for p in chtP.values())); M["chtMlpUserP"] = pf(chtP[("Mlp", "user_cold")])
M["chtLarger"] = str(sum(v > (F("resnet_head") - F(f"{x.lower()}_tuned")).mean() for (x, _), v in cht.items()))  # cold leads that are larger than the same model's lead on the authors' split
assert len(cht) == 12 and all(v > 0 for v in cht.values()), f"cold sets: the hidden-layer ResNet must lead every tuned model without indicators on all three: {cht}"
assert [k for k, p in chtP.items() if p >= .05] == [("Mlp", "user_cold")], f"cold sets: only the lead over the tuned MLP on user-cold may have p >= 0.05: {chtP}"
assert M["chtLarger"] == "11", f"cold sets: 11 of the 12 leads of the hidden-layer ResNet must be larger than on the authors' split: {M['chtLarger']}"
print("hidden-layer ResNet minus tuned models on the cold sets:", {f"{x} {s_}": (round(float(v), 4), round(float(chtP[(x, s_)]), 4)) for (x, s_), v in cht.items()}, "| p < 0.05:", M["chtSig"], "| larger than on the authors' split:", M["chtLarger"])
print("hold-out comparisons with p < 0.05: equality-aware minus ResNet", M["coldAwareSig"], "of", M["coldAwareN"], "| hidden-layer minus equality-aware RF, GB, MLP", M["coldHeadSig"], "of", M["coldHeadN"])
print("cold F1 (warm -> both-cold drop):", {m: (f4(CF(m, 'warm').mean()), f4(CF(m, 'both_cold').mean())) for m in cold_models})

dl = F("resnet") - F("rf_theirs"); M["rfLeadLargeMinU"] = f4(dl[2:].min()); M["rfLeadLargeMaxU"] = f4(dl[2:].max())  # the six larger datasets (19k-32k), for the paper's "0.03 to 0.09 improvements over RF"
M["rfLeadTwelve"] = sgn(dl[DS.index("u5k-r5k-auth12k")]); assert dl[DS.index("u5k-r5k-auth12k")] < 0, f"12k: the default RF must be ahead of the authors' ResNet, the exception the original authors report: {dl[DS.index('u5k-r5k-auth12k')]:+.4f}"
for m_ in NAME: M["spread" + camel(m_)] = f4(F(m_).std(ddof=1))  # standard deviation of the per-dataset F1 over the 8 datasets
import glob; M["nCells"] = str(len([f for f in glob.glob(f"{ROOT}/*/*.json") if not f.split("/")[1].startswith("_")]))  # stored result cells (one json each)
# ---------- Port check (E2): shipped weights, confusion counts ----------
E2 = json.load(open(f"{ROOT}/e2_port_results.json")); t2 = E2["models"]["tf_same"]
for k in ("tn", "fp", "fn", "tp"): M["port" + k.upper()] = str(t2[k])
M["portDecisions"] = f"{sum(E2['authors_counts'].values())}"; M["portDiff"] = str(E2["count_l1_difference_tf_same"]); M["portFOne"] = f"{t2['f1']:.4f}"; M["portFOneSymmetric"] = f"{E2['models']['symmetric']['f1']:.3f}"

# ---------- Table: default / tuned x without / with the 64 indicators (the 2x2 that separates configuration from indicators) ----------
cell = lambda m: bd(f"{F(m).mean():.4f}", F(m).mean() >= F("resnet").mean()); OHF = {"mlp": "mlp_onehot_theirs", "svm": "svm_onehot_theirs"}; GC = {}  # RF and GB take integer codes in every configuration, so no one-hot default
with open(f"{OUT}/tab_gain.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{Default configuration} & \\multicolumn{2}{c}{Default, one-hot} & \\multicolumn{2}{c}{Tuned} \\\\\nModel & without & with indicators & without & with indicators & without & with indicators \\\\\n\\midrule\n")
    for fam, d0, nm in (("rf", "rf_theirs", "RF"), ("mlp", "mlp_raw_theirs", "MLP"), ("svm", "svm_theirs", "SVM"), ("gb", None, "GB")):
        t0, t1 = F(f"{fam}_tuned"), F(f"{fam}_tuned_eq"); g = t1 - t0; M["gain" + camel(fam)] = sgn(g.mean()); M["gainWins" + camel(fam)] = str(int((g > 0).sum()))
        if d0:
            e0, e1 = F(d0), F(d0 + "_eq"); gd = e1 - e0; M["gainDef" + camel(fam)] = sgn(gd.mean()); M["gainDefWins" + camel(fam)] = str(int((gd > 0).sum()))
            M["cfg" + camel(fam)] = sgn((t0 - e0).mean()); M["cfgInd" + camel(fam)] = sgn((t1 - e1).mean())  # effect of the configuration, without / with the indicators
            oh = OHF.get(fam)
            if oh: M["encShare" + camel(fam)] = f"{100 * (F(oh).mean() - e0.mean()) / (t0.mean() - e0.mean()):.0f}"; GC[fam] = 100 * (F(oh).mean() - e0.mean()) / (F('resnet').mean() - e0.mean()); M["gapClosed" + camel(fam)] = f"{GC[fam]:.0f}"  # percent of the gain from default to tuned that one-hot input alone gives (no indicators); percent of the ResNet's lead over the default model on integer codes that disappears when the same default model reads the one-hot grid = 100 (lead over default - lead over one-hot) / lead over default
            f.write(f"{nm} & {cell(d0)} & {cell(d0 + '_eq')} & {cell(oh) if oh else '--'} & {cell(oh + '_eq') if oh else '--'} & {cell(f'{fam}_tuned')} & {cell(f'{fam}_tuned_eq')} \\\\\n")
        else: f.write(f"{nm} & -- & -- & -- & -- & {cell(f'{fam}_tuned')} & {cell(f'{fam}_tuned_eq')} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

gdef = lambda m: (F(m + "_eq") - F(m)).mean(); GO = list(gains.values()) + [gdef(m) for m in ("rf_theirs", "mlp_onehot_theirs", "svm_onehot_theirs")]; M["gainOtherMin"], M["gainOtherMax"] = sgn(min(GO)), sgn(max(GO))  # the 7 gains that are not the default MLP's and SVM's: tuned RF, GB, MLP, SVM, default RF, one-hot default MLP and SVM
assert len(GO) == 7 and min(gdef("mlp_raw_theirs"), gdef("svm_theirs")) > max(GO), f'the default MLP and SVM must gain most from the indicators: {gdef("mlp_raw_theirs"):.4f} {gdef("svm_theirs"):.4f} against the largest of the other seven {max(GO):.4f}'
print("gain from the indicators, the seven other than default MLP and SVM (min, max):", M["gainOtherMin"], M["gainOtherMax"], "| default MLP, SVM:", M["gainDefMlp"], M["gainDefSvm"])

# ---------- Figure 1: dot chart of the ladder (pgfplots; colours from a validated categorical palette, marker shapes for grey-scale print) ----------
FIG = {"svm_theirs": "SVM (default)", "mlp_raw_theirs": "MLP (default)", "rf_theirs": "RF (default)", "rf_tuned": "RF (tuned)", "svm_tuned": "SVM (tuned)", "gb_tuned": "GB (tuned)", "mlp_tuned": "MLP (tuned)",
       "resnet": "ResNet (authors)", "resnet_eq": "ResNet + indicators", "resnet_head": "ResNet + hidden layer", "resnet_eq_head": "ResNet + hidden layer + indicators", "resnet_tuned": "ResNet (tuned)",
       "mlp_tuned_eq": "MLP (tuned) + indicators", "rf_tuned_eq": "RF (tuned) + indicators", "svm_tuned_eq": "SVM (tuned) + indicators", "gb_tuned_eq": "GB (tuned) + indicators",
       "svm_theirs_eq": "SVM (default) + indicators", "mlp_raw_theirs_eq": "MLP (default) + indicators", "rf_theirs_eq": "RF (default) + indicators",
       "mlp_onehot_theirs": "MLP (one-hot default)", "svm_onehot_theirs": "SVM (one-hot default)", "mlp_onehot_theirs_eq": "MLP (one-hot default) + indicators", "svm_onehot_theirs_eq": "SVM (one-hot default) + indicators"}  # no commas: pgfplots splits symbolic coordinates at commas
STYLE = {"default": ("gray", "square*"), "default + indicators": ("seriesViolet", "pentagon*"), "tuned": ("seriesBlue", "*"), "ResNet": ("seriesOrange", "diamond*"), "tuned + indicators": ("seriesAqua", "triangle*"),
         "default, one-hot": ("gray", "square*, mark options={fill=white}"), "default, one-hot + indicators": ("seriesViolet", "pentagon*, mark options={fill=white}")}  # same colour as the integer-code default, open marker (white fill) = one-hot input
rank = sorted(NAME, key=lambda m: F(m).mean()); ref = F("resnet").mean()
with open(f"{OUT}/fig_ladder.tex", "w") as f:
    f.write("% generated by scripts/make_tables.py: do not edit\n\\definecolor{seriesBlue}{HTML}{2A78D6}\\definecolor{seriesOrange}{HTML}{EB6834}\\definecolor{seriesAqua}{HTML}{1BAF7A}\\definecolor{seriesViolet}{HTML}{6250D6}\n")
    f.write("\\begin{tikzpicture}\\begin{axis}[width=0.68\\linewidth, height=11.5cm, xmin=0.74, xmax=0.97, xtick distance=0.04, xlabel={F1 (mean over 8 datasets and 5 seeds)}, symbolic y coords={" + ",".join(FIG[m] for m in rank) + "}, ytick={" + ",".join("{" + FIG[m] + "}" for m in rank) + "}, ytick style={draw=none}, yticklabel style={font=\\small}, xmajorgrids, major grid style={gray!25}, enlarge y limits=0.04, legend style={at={(0.02,0.98)}, anchor=north west, font=\\small, draw=none, fill=white, fill opacity=0.85, text opacity=1}, legend cell align=left, legend image post style={fill opacity=1}]\n")
    f.write(f"\\addplot[black, dashed, thin, forget plot] coordinates {{({ref:.4f},{{{FIG[rank[0]]}}}) ({ref:.4f},{{{FIG[rank[-1]]}}})}};\n")
    pt_ = lambda grp, err: " ".join(f"({F(m).mean():.4f},{{{FIG[m]}}})" + (f" +- ({sd(m):.4f},0)" if err else "") for m in rank if GROUP[m] == grp)  # the error lines (standard deviation over seeds) are drawn first, without caps (a custom draw error bar; error mark=none and mark=none each draw a circle) and without a legend entry, so that every marker, open ones with a white fill, covers the part of its line that lies inside it
    for grp, (col, mark) in STYLE.items(): f.write(f"\\addplot[only marks, mark size=0pt, forget plot, color={col}, error bars/.cd, x dir=both, x explicit, draw error bar/.code 2 args={{\\draw ##1 -- ##2;}}] coordinates {{{pt_(grp, True)}}};\n")
    for grp, (col, mark) in STYLE.items(): f.write(f"\\addplot[only marks, color={col}, mark={mark}, mark size=2.4pt] coordinates {{{pt_(grp, False)}}};\n\\addlegendentry{{{grp}}}\n")
    f.write("\\end{axis}\\end{tikzpicture}\n")

# ---------- Control without equality structure: the authors' real-world amazon1 (8 user fields, 1 resource field, one operation; no indicators) ----------
RA = A.read(ROOT, "h1"); AMS = sorted(k[1] for k in RA if k[0] == "amazon1")
AM = [("resnet", "ResNet (authors' recipe)", "dlbac_r"), ("rf_theirs", "RF, default configuration", "rf"), ("svm_theirs", "SVM, default configuration", "svm"), ("mlp_raw_theirs", "MLP, default configuration", "mlp"),
      ("rf_tuned", "RF, tuned", None), ("gb_tuned", "GB, tuned", None), ("mlp_tuned", "MLP, tuned", None)]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import dlbac as D
xa_tr, ya_tr, xa_te, yte, _ = D.load("amazon1"); yte = yte.ravel(); pos = float(yte.mean())  # all-allow reference: precision = share of allows, TPR = FPR = 1, AUC = 0.5
M["nAmazonTuples"] = f"{len(xa_tr) + len(xa_te):,}".replace(",", "{,}"); M["nAmazonTrain"] = f"{len(xa_tr):,}".replace(",", "{,}"); M["nAmazonTest"] = f"{len(xa_te):,}".replace(",", "{,}"); M["amPosRate"] = f"{100 * pos:.1f}"; M["amAllAllowFOne"] = f4(2 * pos / (1 + pos)); M["amSeeds"] = str(len(AMS))
def amv(m, key):  # values over seeds that have the metric (AUC is absent when a model outputs a constant or only hard decisions)
    return [RA[("amazon1", s_)][m][key] for s_ in AMS if m in RA[("amazon1", s_)] and key in RA[("amazon1", s_)][m]]
with open(f"{OUT}/tab_amazon.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrr}\n\\toprule\nModel & Published F1 & F1 & FPR & TPR & AUC \\\\\n\\midrule\n")
    f.write(f"All-allow reference & -- & {2 * pos / (1 + pos):.4f} & 1.0000 & 1.0000 & 0.5000 \\\\\n\\midrule\n")
    V = {m: {k: amv(m, k) for k in ("f1", "fpr", "tpr", "auc")} for m, *_ in AM}  # only the best F1 and the best AUC in bold (not the all-allow row, not the published F1, not FPR or TPR: a model that allows everything has the best TPR); the AUC mean can cover fewer seeds
    B = {k: dict(zip([m for m, *_ in AM if V[m][k]], best([np.mean(V[m][k]) for m, *_ in AM if V[m][k]]))) for k in ("f1", "auc")}
    for m, lab, pk in AM:
        v = V[m]; assert len(v["f1"]) == len(AMS) > 0, (m, len(AMS))
        pub = f"{T['datasets']['amazon-kaggle'][pk]['f1']:.3f}" if pk else "--"
        auc = (f"{B['auc'][m]} ({len(v['auc'])} of {len(AMS)} seeds)" if len(v["auc"]) < len(AMS) else B["auc"][m]) if v["auc"] else "--"
        f.write(f"{lab} & {pub} & {B['f1'][m]} & {np.mean(v['fpr']):.4f} & {np.mean(v['tpr']):.4f} & {auc} \\\\\n")
        for k in ("f1", "fpr", "tpr", "auc"):
            if v[k]: M["am" + camel(m) + {"f1": "FOne"}.get(k, k.capitalize())] = f4(np.mean(v[k]))
        if v["auc"]: M["am" + camel(m) + "AucSd"] = f4(np.std(v["auc"], ddof=1) if len(v["auc"]) > 1 else 0.0)
    f.write("\\bottomrule\n\\end{tabular}\n")
print("amazon1 control:", {m: (f4(np.mean(amv(m, 'f1'))), f4(np.mean(amv(m, 'auc'))) if amv(m, 'auc') else None) for m, *_ in AM}, "| all-allow F1", M["amAllAllowFOne"])

# ---------- Appendix: per-dataset tables for the four metrics ----------
for key, title in (("f1", "F1"), ("fpr", "FPR"), ("tpr", "TPR"), ("precision", "precision")):
    with open(f"{OUT}/tab_app_{key}.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * 9 + "}\n\\toprule\nModel & " + " & ".join(d.split("auth")[1] for d in DS) + " & mean \\\\\n\\midrule\n")
        ms = sorted(NAME, key=lambda m: -F(m).mean()); B = [best([(list(F(m, key)) + [F(m, key).mean()])[j] for m in ms], 3, key == "fpr") for j in range(9)]  # best model of each dataset column and of the mean column in bold (lowest for FPR)
        for i, m in enumerate(ms): f.write(f"{NAME[m]} & " + " & ".join(B[j][i] for j in range(9)) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

# ---------- Edited-request tests (results/i1; protocol in docs/plan_edited_requests.md; the statistics are those of scripts/edited_report.py) ----------
EG = ("resnet", "resnet_head", "gb_tuned_eq"); assert DS == D.SYNTHETIC
I1 = {(d, s_, g): f"{ROOT}/i1/{d}_s{s_}_{g}.json" for d in DS for s_ in range(5) for g in EG}; assert len(I1) == 120 and all(os.path.exists(p_) for p_ in I1.values()), "results/i1 must hold all 120 cells"
I1 = {k_: json.load(open(p_))["models"][k_[2]] for k_, p_ in I1.items()}
M["edCells"] = str(len(I1)); M["edExact"] = str(sum(bool(m["repro"]["counts_equal"] and m["repro"]["prob_identical"]) for m in I1.values()))

# ---------- Experiment C: the ResNet search (results/m0: 12 configurations per dataset, seed 0, validation rows) and the refits (results/m1); protocol in docs/plan_followups.md ----------
SRC = {d: [json.load(open(f"{ROOT}/m0/{d}_cfg{k}.json"))["models"][f"resnet_cfg{k}"] for k in range(12)] for d in DS}  # one record per configuration, K = 0..11 of GRIDS["resnet"] in run_cell.py
VAL = {d: [r["f1"] for r in SRC[d]] for d in DS}; CFG = {d: int(np.argmax(VAL[d])) for d in DS}  # np.argmax = first maximum, the rule run_cell.py applies
AK = {d: 0 if i < 2 else 8 for i, d in enumerate(DS)}  # the authors' own configuration: depth 8 (11k, 12k) or 56, rate 0.001, penalty 0.0001
for i, d in enumerate(DS):
    assert [SRC[d][AK[d]][k] for k in ("depth", "rate", "penalty")] == [8 if i < 2 else 56, 1e-3, 1e-4], d
    for s_ in seeds:  # the configuration stored in every refit is the argmax of the stored validation scores
        r, c = R[(d, s_)]["resnet_tuned"], SRC[d][CFG[d]]; assert r["cfg"] == CFG[d] and r["val_f1"] == VAL[d] and [r[k] for k in ("depth", "rate", "penalty")] == [c[k] for k in ("depth", "rate", "penalty")], (d, s_)
dt, da = F("resnet_tuned"), F("resnet"); gt = dt - da; short = lambda d: d.split("auth")[1]
with open(f"{OUT}/tab_search.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Chosen configuration} & \\multicolumn{2}{c}{Validation F1} & \\multicolumn{2}{c}{Test F1} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\nDataset & Depth & Rate & Penalty & chosen & authors' & tuned & authors' \\\\\n\\midrule\n")
    for i, d in enumerate(DS): c = SRC[d][CFG[d]]; f.write(f"{short(d)} & {c['depth']} & {c['rate']:g} & {c['penalty']:g} & {VAL[d][CFG[d]]:.4f} & {VAL[d][AK[d]]:.4f} & {dt[i]:.4f} & {da[i]:.4f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open(f"{OUT}/tab_search_val.tex", "w") as f:  # 8 datasets x 12 configurations, the chosen one in bold; rate over penalty under each depth
    f.write("\\begin{tabular}{@{}l" + "@{\\hspace{6pt}}r" * 12 + "@{}}\n\\toprule\nDepth" + "".join(f" & \\multicolumn{{4}}{{c}}{{{dp}}}" for dp in (8, 20, 56)) + " \\\\\n" + "".join(f"\\cmidrule(lr){{{2 + 4 * j}-{5 + 4 * j}}}" for j in range(3)) + "\n")
    f.write("\\shortstack[l]{rate\\\\penalty}" + "".join(f" & \\shortstack{{{c['rate']:g}\\\\{c['penalty']:g}}}" for c in SRC[DS[0]]) + " \\\\\n\\midrule\n")
    for d in DS: f.write(" & ".join([short(d)] + [f"\\textbf{{{v:.4f}}}" if k == CFG[d] else f"{v:.4f}" for k, v in enumerate(VAL[d])]) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
M["nSearchCells"] = str(len(glob.glob(f"{ROOT}/m0/*.json"))); M["nRefitCells"] = str(len(glob.glob(f"{ROOT}/m1/*.json"))); assert (M["nSearchCells"], M["nRefitCells"]) == (str(12 * len(DS)), str(len(seeds) * len(DS)))
M["searchSameN"] = str(sum(CFG[d] == AK[d] for d in DS)); M["searchGainMax"] = f4(max(gt.max(), 0)); M["searchLossMax"] = f4(max(-gt.min(), 0))  # largest test-F1 gain / loss of the tuned over the authors' ResNet on one dataset (0.0000 if none)
print("ResNet search: chosen configuration K per dataset", [CFG[d] for d in DS], "| the authors' own on", M["searchSameN"], "of 8 | test F1 tuned minus authors' per dataset", [round(float(x), 4) for x in gt], "| largest gain", M["searchGainMax"], "largest loss", M["searchLossMax"])

# ---------- Probe: which MLP settings reproduce the published MLP (results/n1: 12 settings, seed 0, CPU; protocol in docs/plan_followups.md) ----------
if os.path.isdir(f"{ROOT}/n1"):
    PRB = {d: json.load(open(f"{ROOT}/n1/{d}_s0_mlp_probe.json"))["models"] for d in DS}; PK = list(PRB[DS[0]]); assert all(list(PRB[d]) == PK for d in DS) and len(PK) == 12, "n1 must hold the same 12 settings on every dataset"
    M["probeSettings"] = str(len(PK)); M["probeBestWithin"] = str(max(sum(abs(PRB[d][k]["f1"] - T["datasets"][d]["mlp"]["f1"]) <= tol for d in DS) for k in PK))  # datasets (of 8) on which the best single setting is within reproTol of the published MLP F1

# ---------- Follow-up of 11 Dec 2026 (results/o1, o2, o3; protocol and decision rules in docs/plan_followups.md): all metadata exposed, the linear head, the published ResNet values, false grants ----------
RO = {e: A.read(ROOT, e) for e in ("o1", "o2", "o3")}; X28 = DS.index("u4k-r6k-auth28k"); EX = DS[2:]; pub = lambda k: np.array([T["datasets"][d][k]["f1"] for d in DS])  # EX: the six datasets whose released columns hide metadata; pub: the published F1 per dataset
assert sorted(RO["o1"]) == [(DS[X28], s_) for s_ in range(3)] and sorted(RO["o2"]) == sorted((d, 0) for d in EX if d != DS[X28]) and sorted(RO["o3"]) == sorted((d, 0) for d in DS), "results/o1, o2 and o3 must hold their 16 cells"
ex0 = lambda d: RO["o1" if d == DS[X28] else "o2"][(d, 0)]["resnet"]["f1"]  # all metadata exposed, seed 0 (28k: o1)
expT = np.mean([RO["o1"][(DS[X28], s_)]["resnet"]["f1"] for s_ in range(3)]); M["expTwentyEight"] = f4(expT); M["pubTwentyEight"] = f4(pub("dlbac_r")[X28]); M["relTwentyEight"] = f4(F("resnet")[X28]); M["reproGapTwentyEight"] = sgn(F("resnet")[X28] - pub("dlbac_r")[X28]); M["pubSvmMean"] = f4(pub("svm").mean())
with open(f"{OUT}/tab_exposed.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\nDataset & Published & Released columns & All metadata & Difference \\\\\n\\midrule\n")
    for d in EX: i = DS.index(d); df = ex0(d) - pub("dlbac_r")[i]; f.write(f"{short(d)} & {pub('dlbac_r')[i]:.3f} & {FS('resnet', 0)[i]:.4f} & {ex0(d):.4f} & {bd(sgn(df), abs(df) > .01)} \\\\\n")  # bold: more than \margin (0.01) from the published value
    f.write("\\bottomrule\n\\end{tabular}\n")
print("all metadata exposed minus published (seed 0; 28k: o1):", {short(d): round(float(ex0(d) - pub("dlbac_r")[DS.index(d)]), 4) for d in EX}, "| 28k, three seeds:", M["expTwentyEight"], "published", M["pubTwentyEight"], "released columns", M["relTwentyEight"])
for fam, d0, oh in (("Mlp", "mlp_raw_theirs", "mlp_onehot_theirs"), ("Svm", "svm_theirs", "svm_onehot_theirs")):  # share of the published ResNet's lead over OUR default MLP / SVM (integer codes) that one-hot input alone removes, over the 8 datasets and without 28k
    for tag, ix in (("", list(range(8))), ("X", [i for i in range(8) if i != X28])): M[f"gapClosed{fam}Pub{tag}"] = f"{100 * (1 - (pub('dlbac_r')[ix].mean() - F(oh)[ix].mean()) / (pub('dlbac_r')[ix].mean() - F(d0)[ix].mean())):.0f}"
M["shareOneHotPubMlp"] = f"{100 * (F('mlp_onehot_theirs') - F('mlp_raw_theirs')).mean() / (pub('dlbac_r') - pub('mlp')).mean():.0f}"  # percent of the PUBLISHED ResNet-to-MLP gap that the one-hot input accounts for (our default MLP is already above the published one)
print("one-hot input accounts for this percent of the published ResNet-to-MLP gap:", M["shareOneHotPubMlp"])
print("one-hot input closes this percent of the published ResNet's lead over our default model (8 datasets, without 28k): MLP", M["gapClosedMlpPub"], M["gapClosedMlpPubX"], "SVM", M["gapClosedSvmPub"], M["gapClosedSvmPubX"])
lin, res0, hed0 = (np.array([RO["o3"][(d, 0)]["resnet_linhead"]["f1"] for d in DS]), FS("resnet", 0), FS("resnet_head", 0)); vmac("LinVsResnet", lin, res0); vmac("HeadVsLin", hed0, lin); vmac("HeadVsResnetSeed", hed0, res0)  # the linear control of the hidden layer, seed 0 only
print("linear two-layer head minus authors' head:", M["vLinVsResnet"], "won", M["vwLinVsResnet"], "/8 p", M["vpLinVsResnet"], "| hidden layer minus linear head:", M["vHeadVsLin"], "won", M["vwHeadVsLin"], "/8 p", M["vpHeadVsLin"], "| hidden layer minus authors' head, seed 0:", M["vHeadVsResnetSeed"], "won", M["vwHeadVsResnetSeed"], "/8 p", M["vpHeadVsResnetSeed"], "| hidden layer minus tuned RF, MLP, GB, SVM:", [M["vHeadVs" + x + "Tuned"] for x in ("Rf", "Mlp", "Gb", "Svm")])
# false grants at 95% / 99% of the correct grants: the cache of scripts/false_grants.py (needs the stored arrays; make report does not)
FGP = f"{OUT}/false_grants.csv"; os.path.exists(FGP) or sys.exit(f"{FGP} is missing: regenerate it with scripts/false_grants.py (needs the stored .npz arrays, GitHub release stored-arrays-v1; set DLBAC_STORED to their folder)")
FG = {r["model"]: r for r in csv.DictReader(open(FGP))}; FGR = [("resnet", "ResNet (authors')", 0), ("gb_tuned", "GB (tuned)", 1), ("mlp_tuned", "MLP (tuned)", 1), ("resnet_head", "ResNet + hidden layer", 0), ("rf_tuned_eq", "RF (tuned) + indicators", 1), ("mlp_tuned_eq", "MLP (tuned) + indicators", 1), ("gb_tuned_eq", "GB (tuned) + indicators", 1)]  # last field: 1 = classical model (bold when below the ResNet)
assert list(FG) == [m for m, *_ in FGR], "false_grants.csv must hold the seven models of the table, in this order"; fpr = lambda m, k="fpr95": float(FG[m][k])
with open(f"{OUT}/tab_false_grants.tex", "w") as f:
    f.write("\\begin{tabular}{lrrr}\n\\toprule\nModel & Wrong grants (\\%) & Change vs ResNet & Datasets lower \\\\\n\\midrule\n")
    for m, lab, cl_ in FGR: f.write(f"{lab} & {bd(f'{100 * fpr(m):.1f}', bool(cl_) and fpr(m) < fpr('resnet'))} & " + ("-- & --" if m == "resnet" else f"{100 * (fpr(m) / fpr('resnet') - 1):+.1f}\\% & {FG[m]['lower95']} of 8") + " \\\\\n")  # bold: a classical model with fewer wrong grants than the authors' ResNet
    f.write("\\bottomrule\n\\end{tabular}\n")
M["fgResnetPct"] = f"{100 * fpr('resnet'):.1f}"; M["fgGbEqPct"] = f"{100 * fpr('gb_tuned_eq'):.1f}"; M["fgGbEqChange"] = f"{100 * (1 - fpr('gb_tuned_eq') / fpr('resnet')):.0f}"; M["fgGbEqLower"] = FG["gb_tuned_eq"]["lower95"]; M["fgResnetNinePct"] = f"{100 * fpr('resnet', 'fpr99'):.1f}"; M["fgGbEqNinePct"] = f"{100 * fpr('gb_tuned_eq', 'fpr99'):.1f}"
print("false grants at 95% of the correct grants (resnet, gb_tuned_eq):", M["fgResnetPct"], M["fgGbEqPct"], "% (", M["fgGbEqChange"], "% fewer, lower on", M["fgGbEqLower"], "of 8 ); at 99%:", M["fgResnetNinePct"], M["fgGbEqNinePct"], "%")

# ---------- Experiment G (results/p1; docs/plan_followups.md): the default RF, SVM and MLP given ALL metadata. Read on its own: its model names are those of e1 ----------
RG = A.read(ROOT, "p1"); assert sorted(RG) == sorted((d, s_) for d in EX for s_ in range(5)), "results/p1 must hold exactly the 30 cells (six datasets, seeds 0-4)"
GM = (("Rf", "rf_theirs", "rf"), ("Svm", "svm_theirs", "svm"), ("Mlp", "mlp_raw_theirs", "mlp")); ie = [DS.index(d) for d in EX]; j28 = EX.index(DS[X28])  # macro suffix, model, key of the published value
rel = {x: F(m)[ie] for x, m, _ in GM}; alm = {x: np.array([np.mean([RG[(d, s_)][m]["f1"] for s_ in range(5)]) for d in EX]) for x, m, _ in GM}; gp = {x: alm[x] - rel[x] for x in rel}  # released columns (e1), all metadata (p1), gain; per dataset, means over the five seeds
with open(f"{OUT}/tab_exposed_base.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{2}{c}{RF} & \\multicolumn{2}{c}{SVM} & \\multicolumn{2}{c}{MLP} \\\\\nDataset & released & all & released & all & released & all \\\\\n\\midrule\n")
    for j, d in enumerate(EX): f.write(f"{short(d)} & " + " & ".join(f"{rel[x][j]:.4f} & {bd(f4(alm[x][j]), gp[x][j] >= .005)}" for x, *_ in GM) + " \\\\\n")  # bold: a gain of 0.005 or more (rule G1)
    f.write("\\bottomrule\n\\end{tabular}\n")
for x, m, k in GM:
    gap = pub("dlbac_r")[X28] - pub(k)[X28]; M["gxMin" + x], M["gxMax" + x], M[f"gx{x}TwentyEight"] = sgn(gp[x].min()), sgn(gp[x].max()), sgn(gp[x][j28])
    M[f"gxPubGap{x}TwentyEight"] = sgn(gap); M["gxShare" + x] = f"{100 * gp[x][j28] / gap:.0f}"  # the 28k gain as a percentage of the published ResNet's lead over that baseline
M["gxGOneN"] = str(sum(int((v >= .005).sum()) for v in gp.values())); M["gxCells"] = str(sum(v.size for v in gp.values()))
dev = {x: np.abs(rel[x] - pub(k)[ie]).max() for x, _, k in GM}; M["gxRelRfMax"], M["gxRelSvmMax"] = f4(dev["Rf"]), f4(dev["Svm"])  # our released-column default model against the published value
M["gxAllRfVsPubTwentyEight"] = sgn(alm["Rf"][j28] - pub("rf")[X28]); M["gxAllSvmVsPubMin"] = sgn((alm["Svm"] - pub("svm")[ie]).min())
assert gp["Rf"][j28] >= .02, f"rule G2: the RF gain on 28k must be at least 0.02 (the paper then reports it): {gp['Rf'][j28]:+.4f}"
assert dev["Rf"] < .005 and dev["Svm"] < .005, f"the released-column default RF and SVM must be within 0.005 of the published values on all six: RF {dev['Rf']:.4f}, SVM {dev['Svm']:.4f}"
assert alm["Rf"][j28] - pub("rf")[X28] >= .02, f"all-metadata RF must be at least 0.02 above the published RF on 28k: {alm['Rf'][j28] - pub('rf')[X28]:+.4f}"
assert (alm["Svm"] - pub("svm")[ie]).min() >= .02, f"all-metadata SVM must be at least 0.02 above the published SVM on all six: {alm['Svm'] - pub('svm')[ie]}"
print("experiment G, gain from all metadata (19k 21k 20k 22k 28k 32k):", {x: [round(float(v), 4) for v in gp[x]] for x in gp}, "| 28k share of the published gap (%):", {x: M["gxShare" + x] for x in gp}, "| cells with gain >= 0.005:", M["gxGOneN"], "of", M["gxCells"])

# ---------- Experiment H (results/q1; docs/plan_followups.md, post hoc): which equality indicators carry the gain. Read on its own, like experiment G ----------
import run_cell as RN  # eq_cols: the columns of the 64 indicators that compare one attribute on both sides
HK = (("DefRf", "rf_theirs", "RF (default)"), ("DefSvm", "svm_theirs", "SVM (default)"), ("DefMlp", "mlp_raw_theirs", "MLP (default)"), ("TunRf", "rf_tuned", "RF (tuned)"), ("TunGb", "gb_tuned", "GB (tuned)"), ("TunMlp", "mlp_tuned", "MLP (tuned)"), ("TunSvm", "svm_tuned", "SVM (tuned)"))  # macro suffix, model, row label
RQ = A.read(ROOT, "q1"); QM = [m + "_eq" + x for _, m, _ in HK for x in ("same", "other") if (m, x) != ("svm_tuned", "other")]  # the tuned SVM was run with the same-attribute pairs only
assert sorted(RQ) == sorted((d, s_) for d in DS for s_ in range(5)) and len(QM) == 13 and all(set(v) == set(QM) for v in RQ.values()), "results/q1 must hold all 40 (dataset, seed) keys with all 13 models"
FQ = {m: A.ds_mean(RQ, m, lambda r: r["f1"]) for m in QM}; es = {}  # es: suffix -> (gain from all 64, from same, from other or None, same minus ResNet, its paired t p)
with open(f"{OUT}/tab_eq_split.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Gain in F1 from} & \\\\\n\\cmidrule(lr){2-4}\nModel & All 64 pairs & Same attribute & Other pairs & \\shortstack{Same attribute,\\\\minus ResNet} \\\\\n\\midrule\n")
    for k, m, lab in HK:
        if k == "TunRf": f.write("\\midrule\n")
        ga, gs = (F(m + "_eq") - F(m)).mean(), (FQ[m + "_eqsame"] - F(m)).mean(); go = (FQ[m + "_eqother"] - F(m)).mean() if m + "_eqother" in FQ else None
        d = FQ[m + "_eqsame"] - F("resnet"); p = stats.ttest_rel(FQ[m + "_eqsame"], F("resnet")).pvalue; es[k] = (ga, gs, go, d.mean(), p)
        M["esGainAll" + k], M["esGainSame" + k], M["esShare" + k], M["esVsRn" + k], M["esVsRnP" + k] = sgn(ga), sgn(gs), f"{100 * gs / ga:.0f}", sgn(d.mean()), pf(p)
        if go is not None: M["esGainOther" + k] = sgn(go)
        f.write(f"{lab} & {sgn(ga)} & {sgn(gs)} & {'--' if go is None else sgn(go)} & {bd(sgn(d.mean()), d.mean() > 0)}{star(p)} \\\\\n")  # bold: the classical model is ahead of the authors' ResNet
    f.write("\\bottomrule\n\\end{tabular}\n")
shares = [int(M["esShare" + k]) for k in es]; M["esShareMin"], M["esShareMax"] = str(min(shares)), str(max(shares))
rest = {k: v[2] for k, v in es.items() if k != "DefMlp" and v[2] is not None}; M["esOtherRestMax"] = sgn(max(rest.values()))  # the other-pairs gains besides the default MLP's
nSame = [len(RN.eq_cols(d, "same")) for d in DS]; M["esNSameMin"], M["esNSameMax"] = str(min(nSame)), str(max(nSame))
print("experiment H, gain from all 64 / same / other, same minus ResNet (p):", {k: (round(float(a), 4), round(float(s), 4), None if o is None else round(float(o), 4), round(float(d), 4), round(float(p), 4)) for k, (a, s, o, d, p) in es.items()}, "| share of the gain from same (%):", {k: round(float(100 * v[1] / v[0]), 2) for k, v in es.items()}, "| same-attribute pairs per dataset:", nSame)

# worded claims in paper/main.tex ("more than nine tenths", "under one point", "no setting reproduces")
assert min(GC["mlp"], GC["svm"]) > 90, "gapClosed: one-hot input alone must close more than 90 percent of the ResNet's lead over the default MLP and SVM"
assert all(0 < F("resnet_tuned").mean() - F(m).mean() < .01 for m in ("mlp_tuned", "gb_tuned", "svm_tuned")), "tuned ResNet must lead the tuned MLP, GB and SVM (no indicators) by under 0.01"
assert all(abs(F("resnet").mean() - F(m).mean()) < .01 for m in ("mlp_tuned", "gb_tuned", "svm_tuned")), "the authors' ResNet must be within 0.01 of the tuned MLP, GB and SVM (no indicators)"
assert all(CF(m, "warm").mean() - CF(m, "both_cold").mean() < .01 for m in ("rf_tuned_eq", "gb_tuned_eq", "mlp_tuned_eq")), "warm minus both-cold F1 of tuned RF, GB and MLP with indicators must be under 0.01"
assert int(M.get("probeBestWithin", 0)) < 7, "some single MLP setting reproduces the published MLP on 7 or more datasets"

# worded claims in paper/main.tex ("within one point", "above it", "not significantly different", "on all eight datasets")
def tost(a, b, delta=.01):  # equivalence test: two one-sided paired t-tests on the 8 dataset means; p = the larger of the two (same as analyze.one)
    d = np.asarray(a) - np.asarray(b); se = d.std(ddof=1) / np.sqrt(len(d)); return max(1 - stats.t.cdf((d.mean() + delta) / se, len(d) - 1), stats.t.cdf((d.mean() - delta) / se, len(d) - 1))
assert abs(expT - pub("dlbac_r")[X28]) <= .01, "Rule D: the ResNet with all metadata (28k, three seeds) must be within 0.01 of the published 28k value"
dex = {d: (expT if d == DS[X28] else ex0(d)) - pub("dlbac_r")[DS.index(d)] for d in EX}  # exposed minus published; 28k from the three-seed mean
assert all(abs(dex[d]) <= .01 for d in EX if d[-3:] in ("19k", "21k", "28k", "32k")) and all(dex[d] > .01 for d in EX if d[-3:] in ("20k", "22k")), f"Appendix C: all metadata must be within 0.01 of the published value on 19k, 21k, 28k, 32k and above it by more than 0.01 on 20k and 22k: {dex}"
assert (lin - res0).mean() < .005 and (hed0 - lin).mean() >= .005, "Rule F: the linear two-layer head must add under 0.005 to the authors' head and the hidden layer 0.005 or more on top of it"
xs = {x: (F("resnet_head") - F(f"{x.lower()}_tuned")) for x in ("Rf", "Mlp", "Gb", "Svm")}
assert all(v.mean() > 0 and stats.ttest_rel(F("resnet_head"), F(f"{x.lower()}_tuned")).pvalue < .05 for x, v in xs.items()), "the hidden-layer ResNet must lead each tuned model without indicators, significantly"
lead = {x: xs[x].mean() for x in ("Mlp", "Gb", "Svm")}; assert min(lead, key=lead.get) == "Mlp" and max(lead, key=lead.get) == "Svm", '"A to B points": of the leads over the tuned MLP, GB and SVM, the MLP lead must be the smallest and the SVM lead the largest'
assert abs(float(M["pubSvmMean"]) - F("svm_theirs").mean()) <= .001, "the SVM model on integer codes must reproduce the published SVM mean (within 0.001)"
for a_, b_ in (("resnet", "rf_theirs_eq"), ("resnet_tuned", "mlp_tuned_eq"), ("resnet_head", "rf_tuned_eq"), ("resnet_head", "mlp_tuned_eq")): assert tost(F(a_), F(b_)) < .05, f"equivalence test (margin 0.01) must pass for {a_} against {b_}: p {tost(F(a_), F(b_)):.3f}"
for a_, b_ in (("resnet", "mlp_onehot_theirs_eq"), ("resnet_tuned", "rf_tuned_eq")): assert tost(F(a_), F(b_)) >= .05, f"equivalence test (margin 0.01) must not pass for {a_} against {b_}: p {tost(F(a_), F(b_)):.3f}"
for a_, b_, eq_ in (("resnet", "mlp_tuned", 1), ("resnet", "gb_tuned", 0), ("resnet", "svm_tuned", 0), ("resnet_head", "gb_tuned_eq", 1), ("resnet_head", "svm_tuned_eq", 1)): assert (tost(F(a_), F(b_)) < .05) == bool(eq_), f"equivalence test (margin 0.01) must {'pass' if eq_ else 'not pass'} for {a_} against {b_}: p {tost(F(a_), F(b_)):.3f}"
for b_ in ("mlp_tuned", "gb_tuned", "svm_tuned"): assert stats.ttest_rel(F("resnet"), F(b_)).pvalue >= .05, f"the authors' ResNet must not differ significantly from {b_}: p {stats.ttest_rel(F('resnet'), F(b_)).pvalue:.3f}"
assert M["dGbTuned"][0] == "+" and M["dSvmTuned"][0] == "+", f"the authors' ResNet must lead the tuned GB and SVM (no indicators): {M['dGbTuned']} {M['dSvmTuned']}"
for b_ in ("rf_tuned_eq", "mlp_tuned_eq", "gb_tuned_eq"): assert stats.ttest_rel(F("resnet_head"), F(b_)).pvalue >= .05, f"the hidden-layer ResNet must not differ significantly from {b_}: p {stats.ttest_rel(F('resnet_head'), F(b_)).pvalue:.3f}"
tv = stats.ttest_rel(F("resnet_head"), F("svm_tuned_eq")); assert tv.pvalue < .05 and (F("resnet_head") - F("svm_tuned_eq")).mean() < 0, f"the tuned SVM with indicators must be significantly ahead of the hidden-layer ResNet: p {tv.pvalue:.4f}, difference {(F('resnet_head') - F('svm_tuned_eq')).mean():+.4f}"
print("worded-claim tests (TOST p / paired t p):", {f"{a_} vs {b_}": (round(float(tost(F(a_), F(b_))), 4), round(float(stats.ttest_rel(F(a_), F(b_)).pvalue), 4)) for a_, b_ in (("resnet", "mlp_tuned"), ("resnet", "gb_tuned"), ("resnet", "svm_tuned"), ("resnet_head", "rf_tuned_eq"), ("resnet_head", "mlp_tuned_eq"), ("resnet_head", "gb_tuned_eq"), ("resnet_head", "svm_tuned_eq"))})
assert sum(tost(CF("resnet_head", s_), CF("svm_tuned_eq", s_)) < .05 for s_ in A.COLD) == 2, "hidden-layer ResNet against tuned SVM with indicators: the equivalence test must pass on exactly two of the three cold sets"
assert all(stats.ttest_rel(F("resnet"), F(m_)).pvalue >= .05 for m_ in ("rf_theirs_eq", "mlp_onehot_theirs_eq")), "the authors' ResNet must not differ significantly from the default RF with indicators and the one-hot default MLP with indicators"
assert all(stats.ttest_rel(CF("resnet", s_), CF(m_, s_)).pvalue >= .05 for s_ in A.COLD for m_ in ("gb_tuned", "mlp_tuned")) and all((CF("resnet", s_) - CF("gb_tuned", s_)).mean() > 0 for s_ in A.COLD), "cold sets: the ResNet must be ahead of the tuned GB on all three, and not significantly different from the tuned GB and MLP"
assert M["fgGbEqLower"] == "8", "tuned GB with indicators must grant fewer wrong requests than the authors' ResNet on all 8 datasets"
# the abstract's claim: the tuned ResNet against the tuned models without indicators
for a_, b_, eq_ in (("resnet_tuned", "mlp_tuned", 1), ("resnet_tuned", "gb_tuned", 0), ("resnet_tuned", "svm_tuned", 0)): assert (tost(F(a_), F(b_)) < .05) == bool(eq_), f"equivalence test (margin 0.01) must {'pass' if eq_ else 'not pass'} for {a_} against {b_}: p {tost(F(a_), F(b_)):.3f}"
for b_, sig_ in (("svm_tuned", 1), ("rf_tuned", 1), ("mlp_tuned", 0), ("gb_tuned", 0)): assert (stats.ttest_rel(F("resnet_tuned"), F(b_)).pvalue < .05) == bool(sig_), f"the tuned ResNet {'must' if sig_ else 'must not'} differ significantly from {b_}: p {stats.ttest_rel(F('resnet_tuned'), F(b_)).pvalue:.4f}"
print("tuned ResNet against tuned models (TOST p / paired t p):", {b_: (round(float(tost(F("resnet_tuned"), F(b_))), 4), round(float(stats.ttest_rel(F("resnet_tuned"), F(b_)).pvalue), 4)) for b_ in ("mlp_tuned", "gb_tuned", "svm_tuned", "rf_tuned")})
# margin sensitivity: every "within one point" claim on the authors' split, at half and at twice the margin (the plan's two sensitivity margins)
PAIRS = (("resnet", "rf_theirs_eq"), ("resnet_tuned", "mlp_tuned_eq"), ("resnet_head", "rf_tuned_eq"), ("resnet_head", "mlp_tuned_eq"), ("resnet_head", "gb_tuned_eq"), ("resnet_head", "svm_tuned_eq"), ("resnet", "mlp_tuned"), ("resnet_tuned", "mlp_tuned"))
NP = {m_: int(sum(tost(F(a_), F(b_), m_) < .05 for a_, b_ in PAIRS)) for m_ in (.005, .01, .02)};M["tostN"], M["tostPassHalf"], M["tostPassTwo"] = str(len(PAIRS)), str(NP[.005]), str(NP[.02])
assert (len(PAIRS), NP[.01], NP[.005], NP[.02]) == (8, 8, 0, 8), f"margin sensitivity: all 8 must pass at 0.01 and at 0.02 and none at 0.005: passes by margin {NP}"
print("equivalence passes out of", M["tostN"], "by margin:", NP, "| largest TOST p at 0.01 and 0.02, smallest at 0.005:", [round(float(f(tost(F(a_), F(b_), m_) for a_, b_ in PAIRS)), 4) for f, m_ in ((max, .01), (max, .02), (min, .005))])
# the claims of 12 Dec 2026 (abstract, Table 1, Section 4 conclusion, the hidden-layer model on the cold sets)
hl = {x: v.mean() for x, v in xs.items()}; assert min(hl, key=hl.get) == "Mlp" and max(hl, key=hl.get) == "Rf", f'abstract "A to B points": of the hidden-layer ResNet leads over the four tuned models without indicators, the MLP lead must be the smallest and the RF lead the largest: {hl}'
tl = {x: (F("resnet_tuned") - F(f"{x}_tuned")).mean() for x in ("mlp", "gb", "svm")}; assert min(tl, key=tl.get) == "mlp" and max(tl, key=tl.get) == "svm", f'Table 1 "A lead of A to B points": of the tuned ResNet leads over the tuned MLP, GB and SVM, the MLP lead must be the smallest and the SVM lead the largest: {tl}'
eqR = {x: ((F(f"{x}_tuned_eq") - F("resnet")).mean(), stats.ttest_rel(F(f"{x}_tuned_eq"), F("resnet")).pvalue) for x in ("rf", "gb", "mlp", "svm")}; assert all(d_ > 0 and p_ < .05 for d_, p_ in eqR.values()), f"every tuned model with indicators must be ahead of the authors' ResNet, significantly: {eqR}"
assert all((F(f"{x}_tuned_eq") > F("resnet")).all() for x in ("gb", "svm")), f"tuned GB and SVM with indicators must win on all eight datasets against the authors' ResNet: {[int((F(x + '_tuned_eq') > F('resnet')).sum()) for x in ('gb', 'svm')]}"
no28 = [i for i in range(len(DS)) if i != X28]; pNo28 = stats.ttest_rel(F("mlp_tuned_eq")[no28], F("resnet")[no28]).pvalue; assert pNo28 >= .05, f"without 28k the tuned MLP with indicators must not differ significantly from the authors' ResNet: p {pNo28:.4f}"
chEq = {(x, s_): ((CF(f"{x}_tuned_eq", s_) - CF("resnet_head", s_)).mean(), stats.ttest_rel(CF(f"{x}_tuned_eq", s_), CF("resnet_head", s_)).pvalue) for x in ("rf", "gb", "mlp", "svm") for s_ in A.COLD}
assert len(chEq) == 12 and all(d_ > 0 for d_, _ in chEq.values()), f"cold sets: every tuned model with indicators must be ahead of the hidden-layer ResNet on all three: {chEq}"
assert all((p_ < .05) == (x != "svm") for (x, _), (_, p_) in chEq.items()), f"cold sets: the leads of the tuned RF, GB and MLP with indicators over the hidden-layer ResNet must be significant on all three, the SVM lead on none: {chEq}"
print("claims of 12 Dec | hidden-layer leads:", {k: round(float(v), 4) for k, v in hl.items()}, "| tuned ResNet leads:", {k: round(float(v), 4) for k, v in tl.items()}, "| indicators minus authors' ResNet (diff, p):", {k: (round(float(d_), 4), round(float(p_), 4)) for k, (d_, p_) in eqR.items()}, "| smallest per-dataset win of GB, SVM:", [round(float((F(x + "_tuned_eq") - F("resnet")).min()), 4) for x in ("gb", "svm")], "| MLP without 28k p:", round(float(pNo28), 4), "| cold, indicators minus hidden layer (diff, p):", {f"{x} {s_}": (round(float(d_), 4), round(float(p_), 4)) for (x, s_), (d_, p_) in chEq.items()})
# experiment H: what the text states about the same-attribute pairs, and the tuned ResNet's lead over the tuned SVM
assert all(int(M["esShare" + k]) >= 80 for k in es), f"the same-attribute pairs must give at least 80 percent of the gain from all 64, for all seven models: {[M['esShare' + k] for k in es]}"
assert len(rest) == 5 and all(v < .01 and es["DefMlp"][2] > v for v in rest.values()), f"other pairs: the default MLP must gain more than each of the other five, and each of those under 0.01: MLP {es['DefMlp'][2]:+.4f}, others { {k: round(float(v), 4) for k, v in rest.items()} }"
assert tost(FQ["rf_theirs_eqsame"], F("resnet")) < .05, f"equivalence test (margin 0.01) must pass for the default RF with the same-attribute pairs against the ResNet: p {tost(FQ['rf_theirs_eqsame'], F('resnet')):.4f}"
for k, sig_ in (("TunGb", 1), ("TunSvm", 1), ("TunRf", 0), ("TunMlp", 0)): assert es[k][3] > 0 and (es[k][4] < .05) == bool(sig_), f"same-attribute pairs: {k} must be ahead of the authors' ResNet, {'significantly' if sig_ else 'not significantly'}: difference {es[k][3]:+.4f} p {es[k][4]:.4f}"
pSvm = stats.ttest_rel(F("resnet_tuned"), F("svm_tuned")).pvalue; assert .04 < pSvm < .05, f'"significant only just": the paired t p of the tuned ResNet against the tuned SVM must be between 0.04 and 0.05: {pSvm:.4f}'
for b_ in ("gb_tuned", "svm_tuned"): d_ = FQ[b_ + "_eqsame"] - F("resnet_tuned"); p_ = stats.ttest_rel(FQ[b_ + "_eqsame"], F("resnet_tuned")).pvalue; assert d_.mean() > 0 and p_ < .05, f"same-attribute pairs: {b_} must be significantly ahead of the tuned ResNet: difference {d_.mean():+.4f} p {p_:.4f}"

for k, v in list(M.items()):  # unsigned twin (suffix U) of every signed number, for sentences like "by X to Y"; twin Pt of every number 0.dddd: percentage points
    if v[:1] in ("+", "-") or v == "0.0000": M[k + "U"] = v.lstrip("+-")  # "0.0000" (sgn of a value that rounds to zero) keeps its twin
    if re.fullmatch(r"[+-]?0\.\d{4}", v): M[k + "Pt"] = pt(v)
for t in ("HeadVsRfEq", "HeadVsMlpEq", "HeadVsGbEq", "HeadVsSvmEq"): M["vb" + t] = bd(M["v" + t], M["v" + t][0] == "-")  # hidden-layer table: the printed difference, in bold when the classical model is ahead (negative); after the twin loop on purpose, so no U / Pt twin is made
with open(f"{OUT}/numbers.tex", "w") as f:
    f.write("% generated by scripts/make_tables.py: do not edit\n")
    for k, v in sorted(M.items()): f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(M)} macros and 8 tables/csv to {OUT}/")
