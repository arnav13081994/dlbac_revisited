"""Report of the edited-request tests (protocol and decision rules: docs/plan_edited_requests.md). Reads results/i1/*.json and writes results/REPORT_i1.txt.
The decision rules are judged on the six datasets that were not looked at before the protocol was fixed; the two small datasets are printed and marked as explored.
usage (from the repository root): python -I scripts/edited_report.py [--results results]"""
import argparse, json, os, sys
import numpy as np
from scipy.stats import ttest_rel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import dlbac as D
p = argparse.ArgumentParser(); p.add_argument("--results", default="results"); a = p.parse_args()
EXPLORED, CONFIRM = D.SYNTHETIC[:2], D.SYNTHETIC[2:]; GROUPS = ["resnet", "resnet_head", "gb_tuned_eq"]; SEEDS = range(5)
NAME = {"resnet": "authors' ResNet", "resnet_head": "ResNet + hidden layer", "gb_tuned_eq": "GB + indicators"}
cell = lambda ds, s, g: f"{a.results}/i1/{ds}_s{s}_{g}.json"
got = {(ds, s, g): json.load(open(cell(ds, s, g)))["models"][g] for ds in D.SYNTHETIC for s in SEEDS for g in GROUPS if os.path.exists(cell(ds, s, g))}
lines = []
def say(t=""): print(t); lines.append(t)
col = lambda ds, g, f: np.array([np.nan if (v := f(got[(ds, s, g)])) is None else v for s in SEEDS if (ds, s, g) in got], float)
full = lambda ds, g: all((ds, s, g) in got for s in SEEDS)
mean = lambda ds, g, f: float(np.nanmean(col(ds, g, f)))
tag = lambda ds: ds.split("auth")[1] + ("*" if ds in EXPLORED else "")

say(f"Edited-request tests: {len(got)} of {len(D.SYNTHETIC) * len(SEEDS) * len(GROUPS)} cells. Datasets marked * were explored before the protocol was fixed and do not count in the decision rules.")
say("\n== 0. Do the models trained again give the stored outputs? ==")
for g in GROUPS:
    r = [got[c]["repro"] for c in sorted(got) if c[2] == g]
    if r: say(f"  {NAME[g]:22s} cells {len(r):2d}   confusion counts equal {sum(x['counts_equal'] for x in r):2d}   probabilities identical {sum(bool(x['prob_identical']) for x in r):2d} of {sum(x['prob_identical'] is not None for x in r):2d} compared   largest difference {max([x['max_abs_diff'] or 0. for x in r]):.2e}")

say("\n== 1. Share of grants kept (among the request-operation pairs granted before the edit; mean over 5 seeds) ==")
say("   dataset  k  visible  cases | model                  | one match removed: kept (granted before -> after) | reference edit: kept | user swapped: kept (cases) | natural requests below k granted")
for ds in D.SYNTHETIC:
    for g in GROUPS:
        if not full(ds, g): continue
        e = lambda q, r: mean(ds, g, lambda m: m["edited"][q][r]); m0 = got[(ds, 0, g)]["edited"]
        say(f"   {tag(ds):7s} {m0['k']:2d} {m0['visible_attributes']:7d} {m0['match']['cases']:6d} | {NAME[g]:22s} | {e('match', 'kept'):.3f} ({e('match', 'granted_before'):.3f} -> {e('match', 'granted_after'):.3f})"
            f"                    | {e('reference', 'kept'):.3f}                | {e('swap', 'kept'):.3f} ({int(e('swap', 'cases'))})              | {mean(ds, g, lambda m: m['edited']['natural_below_k']['granted']):.4f}")

def verdict(g, q):
    v = [mean(ds, g, lambda m: m["edited"][q]["kept"]) for ds in CONFIRM if full(ds, g)]
    if len(v) < len(CONFIRM): return None, v
    hi, lo = sum(x > .5 for x in v), sum(x < .5 for x in v)
    return ("does not treat a match as required" if hi >= 5 else "largely respects the rule" if lo >= 5 else "mixed"), v

for q, title in (("match", "2. Rule A: one required match removed"), ("swap", "3. Rule A applied to the user swap")):
    say(f"\n== {title} (six datasets; more than half kept in at least 5 -> 'does not treat a match as required'; less than half in at least 5 -> 'largely respects the rule'; else 'mixed') ==")
    for g in GROUPS:
        v, vals = verdict(g, q); say(f"  {NAME[g]:22s} kept per dataset {np.round(vals, 3).tolist()}   -> {v or 'incomplete'}")

say("\n== 4. Rule B: GB + indicators against the authors' ResNet, one required match removed (lower in at least 5 of 6 datasets AND paired t-test over the six, p < 0.05) ==")
if all(full(ds, g) for ds in CONFIRM for g in ("resnet", "gb_tuned_eq")):
    x, y = [np.array([mean(ds, g, lambda m: m["edited"]["match"]["kept"]) for ds in CONFIRM]) for g in ("gb_tuned_eq", "resnet")]; t = ttest_rel(x, y)
    say(f"  GB + indicators minus ResNet: mean {np.mean(x - y):+.3f}; lower in {int((x < y).sum())} of 6; p = {t.pvalue:.4f}   -> {'respects the rule more than the ResNet' if (x < y).sum() >= 5 and t.pvalue < .05 else 'not shown'}")
    x, y = [np.array([mean(ds, g, lambda m: m["edited"]["match"]["kept"]) for ds in CONFIRM]) for g in ("resnet_head", "resnet")]; t = ttest_rel(x, y)
    say(f"  (reported, no rule) ResNet + hidden layer minus ResNet: mean {np.mean(x - y):+.3f}; lower in {int((x < y).sum())} of 6; p = {t.pvalue:.4f}")
else: say("  incomplete")

say("\n== 5. Rule C: lookup veto (helps a model on a dataset if FPR falls in at least 4 of 5 seeds and mean F1 does not fall; 'helps' if that holds on at least 5 of the 6 datasets) ==")
for g in GROUPS:
    ok = {}
    for ds in D.SYNTHETIC:
        if not full(ds, g): continue
        f0, f1 = col(ds, g, lambda m: m["edited"]["veto"]["before"]["fpr"]), col(ds, g, lambda m: m["edited"]["veto"]["after"]["fpr"]); a0, a1 = col(ds, g, lambda m: m["edited"]["veto"]["before"]["f1"]), col(ds, g, lambda m: m["edited"]["veto"]["after"]["f1"])
        ok[ds] = bool((f1 < f0).sum() >= 4 and a1.mean() >= a0.mean())
        say(f"  {NAME[g]:22s} {tag(ds):5s} FPR {f0.mean():.4f} -> {f1.mean():.4f} (lower in {int((f1 < f0).sum())}/5)   F1 {a0.mean():.4f} -> {a1.mean():.4f}   {'helps' if ok[ds] else 'no'}")
    if all(ds in ok for ds in CONFIRM): say(f"  -> {NAME[g]}: helps on {sum(ok[ds] for ds in CONFIRM)} of 6   -> {'helps' if sum(ok[ds] for ds in CONFIRM) >= 5 else 'not shown'}")
open(f"{a.results}/REPORT_i1.txt", "w").write("\n".join(lines) + "\n")
