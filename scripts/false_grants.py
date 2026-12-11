"""False grants at a fixed share of correct grants, from the stored per-decision probabilities (the paper's false-grant table; F1 at 0.5 treats a false grant and a false deny alike).
For each cell (dataset, seed) and target share tpr of the requests that should be granted: pool the four operations; repeat 10 times: permute the tuples, split them into two halves, choose on one half the threshold at which the model grants that share of the positives, and score the other half (share of negatives granted = wrong grants, share of positives granted = the realised true-grant share); both directions, so 20 scores per cell, averaged; then the mean over the 5 seeds and the 8 datasets. The SVM is left out: its scores are hard decisions.
Reads the .npz cells under $DLBAC_STORED/{e1,f1,g1}/ (default `results`; the arrays are not in git, they are in the GitHub release `stored-arrays-v1`) and writes paper/generated/false_grants.csv, the cache that make_tables.py reads, so `make report` needs no arrays.
usage (from the repository root): DLBAC_STORED=<folder with e1 f1 g1> python -I scripts/false_grants.py"""
import csv, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import analyze as A
OUT, STORED = "paper/generated", os.environ.get("DLBAC_STORED", "results")
MODELS = ["resnet", "gb_tuned", "mlp_tuned", "resnet_head", "rf_tuned_eq", "mlp_tuned_eq", "gb_tuned_eq"]; TPR = (0.95, 0.99); SEEDS, REPEATS = range(5), 10

def wrong_grants(s_fit, y_fit, s_ev, y_ev, tpr):
    """threshold t on (s_fit, y_fit) = the floor((1 - tpr) * n_pos)-th smallest positive score, so that the model grants about tpr of the positives; returns, on (s_ev, y_ev), the share of negatives with score >= t (wrong grants) and of positives with score >= t (realised true-grant share)"""
    t = np.sort(s_fit[y_fit == 1])[int(np.floor((1 - tpr) * (y_fit == 1).sum()))]
    return (s_ev[y_ev == 0] >= t).mean(), (s_ev[y_ev == 1] >= t).mean()

def load_cell(ds, seed):  # Y and the probabilities of every model in MODELS, whichever cell file holds the key <model>__prob
    P, Y = {}, None
    for f in sorted(f for e in ("e1", "f1", "g1") for f in glob.glob(f"{STORED}/{e}/{ds}_s{seed}_*.npz")):
        z = np.load(f); Y = z["Y"]; P.update({m: z[f"{m}__prob"] for m in MODELS if f"{m}__prob" in z.files})
    assert Y is not None and sorted(P) == sorted(MODELS) and Y.shape[1] == 4 and all(p.shape == Y.shape for p in P.values()), f"{ds} seed {seed}: arrays missing under {STORED}/e1, f1, g1 (the arrays are in the GitHub release stored-arrays-v1)"
    return Y, P

def cell_scores(Y, P, i, seed):  # {model: [[wrong grants, realised share] per tpr]}, the same ten splits for every model and target
    rng = np.random.default_rng(100 * seed + i); perms = [rng.permutation(len(Y)) for _ in range(REPEATS)]; out = {}
    for m in MODELS:
        out[m] = [np.mean([wrong_grants(P[m][fit].ravel(), Y[fit].ravel(), P[m][ev].ravel(), Y[ev].ravel(), tpr) for p in perms for fit, ev in ((p[:len(p) // 2], p[len(p) // 2:]), (p[len(p) // 2:], p[:len(p) // 2]))], 0) for tpr in TPR]
    return out

if __name__ == "__main__":
    S = np.zeros((len(A.DS), len(MODELS), len(TPR), 2))  # mean over seeds, per dataset
    for i, ds in enumerate(A.DS):
        for seed in SEEDS:
            Y, P = load_cell(ds, seed); c = cell_scores(Y, P, i, seed); S[i] += np.array([c[m] for m in MODELS]) / len(SEEDS)
        print(f"{ds}: " + "  ".join(f"{m} {100 * S[i, k, 0, 0]:.2f}%" for k, m in enumerate(MODELS)))
    lower = (S[:, :, 0, 0] < S[:, [0], 0, 0]).sum(0); M = S.mean(0)  # lower95: datasets on which the wrong-grant rate at 0.95 is below the authors' ResNet's
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/false_grants.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "fpr95", "tpr95", "fpr99", "tpr99", "lower95"])
        for k, m in enumerate(MODELS): w.writerow([m, f"{M[k, 0, 0]:.6f}", f"{M[k, 0, 1]:.6f}", f"{M[k, 1, 0]:.6f}", f"{M[k, 1, 1]:.6f}", int(lower[k])])
    for k, m in enumerate(MODELS): print(f"{m:14s} wrong grants at 0.95: {100 * M[k, 0, 0]:.2f}% (realised true-grant share {M[k, 0, 1]:.4f}), at 0.99: {100 * M[k, 1, 0]:.2f}% ({M[k, 1, 1]:.4f}); datasets lower than the authors' ResNet at 0.95: {lower[k]}")
