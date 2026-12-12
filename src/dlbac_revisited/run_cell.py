"""Experiments on the authors' own datasets (analysis plan: docs/analysis_plan.md). One job = one (experiment, dataset, seed, model group); it writes <out>.json (metrics) and <out>.npz (per-decision probabilities and predictions).
  main   : the authors' own train/test files.                groups: resnet | resnet_eq | resnet_head | resnet_eq_head | resnet_linhead | resnet_tuned | theirs | theirs_eq | theirs_onehot | tuned | svm | mlp_probe  (--ds amazon1 also works: one resource field and one operation, so no *_eq groups, no svm; depth-8 ResNet, binary encoding of the metadata as in the paper)
  cold   : E3, entity hold-out (warm / user-cold / resource-cold / both-cold test sets); --seed is the split seed AND the model seed
  layout : E4, column / field permutations of the one-hot grid (their ResNet-8 and the paper's MLP configuration).   --cond none|same|user|fields  --model resnet|mlp
  values : experiment B (docs/plan_followups.md), h attribute VALUES (codes) held out of training; --seed is the split seed AND the model seed   --h 2  --side both|user|resource  (warm + user_value / resource_value / both_value, or warm + user_side / resource_side)
  search : experiment C (docs/plan_followups.md), one configuration of the ResNet search (--cfg 0-11 of GRIDS["resnet"]) trained on 80% of the TRAINING rows and scored on the other 20%; seed 0 only; the test file is not scored. group resnet_tuned (main) then refits the best of the 12 stored searches (--search DIR, default results/m0)
"Their model" = the released recipe (depth 8 for the two datasets with 8+8 metadata, else 56; epochs, batch, schedule, L2 as in dlbac.recipe) in PyTorch with TensorFlow 'same' padding (validated by src/dlbac_revisited/port_check.py).
resnet_eq = our addition: the 64 indicators 1[user field i == resource field j] are concatenated to the pooled 64-d vector before the output layer. tuned = RF / GB / one-hot MLP, each without and with the indicators, 12-config grid chosen on a 20% validation split of train.
resnet_linhead = follow-up of 11 Dec 2026 (docs/plan_followups.md, results/o3): the output layer of resnet_head without its ReLU, Linear(64, 128) - Linear(128, n_out), the linear control for the hidden layer. --expose-all (main, groups resnet | resnet_head | resnet_linhead | theirs only; results/o1, o2; theirs: results/p1, the default RF / SVM / MLP read all the integer codes): ALL metadata fields of both sides are visible instead of the released code's 8 + 8, a diagnostic; the json protocol field says so; the depth rule is unchanged (it depends on the dataset only). --eq-subset same|other (main, groups theirs_eq | tuned | svm; experiment H, post hoc, results/q1): keeps only the indicators that compare one attribute on both sides (same) or all the others (other), fits only with them, and the model names end in _eqsame / _eqother.
usage: python -I src/dlbac_revisited/run_cell.py main --ds u4k-r4k-auth11k --seed 0 --group tuned --out results/e1/u4k-r4k-auth11k_s0_tuned.json [--threads 1] [--device cpu|mps] [--tiny] [--expose-all] [--eq-subset same|other]"""
import argparse, json, os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")  # before numpy/sklearn load: sklearn's OpenMP (HistGradientBoosting) ignores --threads, and with several jobs in parallel the spinning threads made one fit about 20x slower
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dlbac as D
warnings.filterwarnings("ignore")
M = 8
eqf = lambda X: (X[:, :M, None] == X[:, None, M:]).reshape(len(X), -1).astype(np.float32)  # 1[user field i == resource field j], all 64 pairs of the visible fields
def eq_cols(ds, subset):
    """--eq-subset: columns of eqf(X). The released columns are user attributes 0..7 and resource attributes nm-8..nm-1, so same = the pairs (a, a) for a in nm-8..7; other = the remaining columns."""
    nm = D.load(ds, expose_all=True)[0].shape[1] // 2; same = [a * M + a - (nm - M) for a in range(nm - M, M)]
    return same if subset == "same" else [c for c in range(M * M) if c not in same]
flat = lambda E: E.reshape(len(E), -1).astype(np.float32)
GRIDS = {"rf": [dict(n_estimators=a, max_features=b, min_samples_leaf=c) for a in (200, 500) for b in ("sqrt", 0.5, 1.0) for c in (1, 2)],
         "gb": [dict(learning_rate=a, max_leaf_nodes=b, l2_regularization=c) for a in (0.05, 0.1, 0.2) for b in (31, 63) for c in (0.0, 1.0)],
         "mlp": [dict(hidden_layer_sizes=a, activation=b, alpha=c) for a in ((128,) * 4, (256, 128), (64, 64)) for b in ("relu", "tanh") for c in (1e-4, 1e-2)],
         "svm": [dict(C=a, g=b) for a in (1, 10, 100) for b in (0.5, 1, 2, 4)],  # follow-up E6: RBF SVM on one-hot, gamma = g / (mean non-zeros per row)
         "resnet": [dict(depth=a, rate=b, penalty=c) for a in (8, 20, 56) for b in (1e-3, 3e-4) for c in (1e-4, 1e-3)]}  # experiment C: the authors' ResNet (linear head, no indicators); penalty = Keras l2() on the convolution kernels

def fit_predict(kind, cfg, Fa, Ya, Fb, seed, threads):
    """probabilities (n, ops) of one classical model family; cfg = one grid entry."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    if Ya.shape[1] == 1 and kind == "rf": return RandomForestClassifier(random_state=seed, n_jobs=threads, **cfg).fit(Fa, Ya.ravel()).predict_proba(Fb)[:, 1:]  # single-operation data (amazon1): 1-d target, (n, 2) probabilities
    if Ya.shape[1] == 1 and kind == "mlp": return MLPClassifier(random_state=seed, **cfg).fit(Fa, Ya.ravel()).predict_proba(Fb)[:, 1:]
    if kind == "rf": m = RandomForestClassifier(random_state=seed, n_jobs=threads, **cfg).fit(Fa, Ya); return np.stack([p[:, -1] if p.shape[1] > 1 else np.zeros(len(Fb)) for p in m.predict_proba(Fb)], 1)
    if kind == "gb": return np.stack([HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=seed, **cfg).fit(Fa, Ya[:, o]).predict_proba(Fb)[:, -1] for o in range(Ya.shape[1])], 1)
    if kind == "svm":  # sparse one-hot (+eq) rows have 16-80 non-zeros, so libsvm's cost follows the non-zeros, not the 5k+ columns; hard 0/1 decisions, as for svm_theirs
        from sklearn.svm import SVC
        gam = cfg["g"] / (Fa.nnz / Fa.shape[0])
        return np.stack([SVC(C=cfg["C"], gamma=gam).fit(Fa, Ya[:, o]).predict(Fb) for o in range(Ya.shape[1])], 1).astype(float)
    return MLPClassifier(random_state=seed, **cfg).fit(Fa, Ya).predict_proba(Fb)

def tuned(kind, Fa, Ya, Fb, seed, threads, tiny):
    grid = GRIDS[kind][:2] if tiny else GRIDS[kind]; idx = np.random.default_rng(seed).permutation(Fa.shape[0]); k = len(idx) // 5; va, tr = idx[:k], idx[k:]  # 20% validation split of train, then refit on all of train
    sc = [D.metrics(fit_predict(kind, g, Fa[tr], Ya[tr], Fa[va], seed, threads), Ya[va])["f1"] for g in grid]; best = grid[int(np.argmax(sc))]
    return fit_predict(kind, best, Fa, Ya, Fb, seed, threads), {"best": {k_: (list(v) if isinstance(v, tuple) else v) for k_, v in best.items()}, "val_f1": [round(float(s), 4) for s in sc]}

def train_models(group, ds, seed, Xtr, Ytr, Etr, Xte, Ete, a):
    """returns {model name: (probabilities on the test rows, extra info)} for one group."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    out = {}; t0 = time.time(); EQS = (False,) if ds.startswith("amazon") else (True,) if a.eq_subset else (False, True)  # amazon1 has one resource field, so user-resource equality indicators are not defined there
    eqx, tag = eqf, "_eq"  # the indicators of theirs_eq, tuned and svm, and the end of their model names
    if a.eq_subset: cols = eq_cols(ds, a.eq_subset); eqx, tag = (lambda X: eqf(X)[:, cols]), "_eq" + a.eq_subset
    if group in ("resnet", "resnet_eq", "resnet_head", "resnet_eq_head", "resnet_linhead"):  # *_head (follow-up E5): output layer = Linear(64 + 64 eq, 128) - ReLU - Linear, with or without the indicators; resnet_linhead: the same without the ReLU, no indicators
        eq = group.startswith("resnet_eq"); depth = 8 if (a.tiny or ds in D.SYNTHETIC[:2] or ds.startswith("amazon")) else 56  # released rule: depth 8 when no metadata are hidden
        if eq and ds.startswith("amazon"): raise SystemExit("equality indicators are not defined for amazon (one resource field)")
        net, hist = D.train_resnet(Etr, Ytr, Ete, depth, seed, a.device, 2 if a.tiny else None, tf_same=True, ex_tr=eqf(Xtr) if eq else None, ex_te=eqf(Xte) if eq else None, hidden=128 if group.endswith("head") else 0, linear=group == "resnet_linhead")
        out[group] = (D.predict(net, Ete, a.device, ex=eqf(Xte) if eq else None), {"depth": depth, "epochs": len(hist), "final_train_loss": hist[-1]["train_loss"], "seconds": round(time.time() - t0)})
    elif group == "resnet_tuned":  # experiment C: refit, on all training rows, the configuration with the best validation F1 among the search cells a.search/{ds}_cfg{k}.json (seed 0); np.argmax returns the first maximum, so a tie goes to the lowest k
        fs = []
        for k in range(2 if a.tiny else len(GRIDS["resnet"])):
            f = f"{a.search}/{ds}_cfg{k}.json"
            if not os.path.exists(f): raise SystemExit(f"resnet_tuned: search cell {f} is missing (run jobs/resnet_search_gpu.txt first)")
            fs.append(json.load(open(f))["models"][f"resnet_cfg{k}"]["f1"])
        best = int(np.argmax(fs)); c = GRIDS["resnet"][best]
        net, hist = D.train_resnet(Etr, Ytr, Ete, 8 if a.tiny else c["depth"], seed, a.device, 2 if a.tiny else None, tf_same=True, rate=c["rate"], l2=c["penalty"])
        out[group] = (D.predict(net, Ete, a.device), dict(c, cfg=best, val_f1=fs, epochs=len(hist), final_train_loss=hist[-1]["train_loss"], seconds=round(time.time() - t0)))
    elif group in ("theirs", "theirs_eq"):  # the paper's baselines in their configuration; theirs_eq appends the 64 indicators to the integer codes
        sfx = tag if group == "theirs_eq" else ""
        if sfx: Xtr, Xte = np.hstack([Xtr, eqx(Xtr)]), np.hstack([Xte, eqx(Xte)])
        one = Ytr.shape[1] == 1; Yf = Ytr.ravel() if one else Ytr  # single-operation data (amazon1): sklearn wants a 1-d target and returns (n, 2) probabilities
        pr = RandomForestClassifier(random_state=seed, n_jobs=a.threads).fit(Xtr, Yf).predict_proba(Xte)
        out["rf_theirs" + sfx] = (pr[:, 1:] if one else np.stack([p[:, -1] if p.shape[1] > 1 else np.zeros(len(Xte)) for p in pr], 1), {})
        sc = StandardScaler().fit(Xtr); out["svm_theirs" + sfx] = (np.stack([SVC().fit(sc.transform(Xtr), Ytr[:, o]).predict(sc.transform(Xte)) for o in range(Ytr.shape[1])], 1).astype(float), {})
        pm = MLPClassifier((128,) * 4, random_state=seed).fit(Xtr, Yf).predict_proba(Xte); out["mlp_raw_theirs" + sfx] = (pm[:, 1:] if one else pm, {})
    elif group == "theirs_onehot":  # follow-up (docs/plan_followups.md, experiment A): the paper's default MLP and SVM, untuned, on the one-hot grid instead of integer codes; the SVM reads the sparse form, no standardisation (inputs are 0/1); _eq appends the 64 indicators
        import scipy.sparse as sp
        for eq in EQS:
            Fa, Fb = (np.hstack([flat(Etr), eqf(Xtr)]), np.hstack([flat(Ete), eqf(Xte)])) if eq else (flat(Etr), flat(Ete)); sfx = "_eq" if eq else ""
            out["mlp_onehot_theirs" + sfx] = (MLPClassifier((128,) * 4, random_state=seed).fit(Fa, Ytr).predict_proba(Fb), {"seconds": round(time.time() - t0)})
            Sa, Sb = sp.csr_matrix(Fa), sp.csr_matrix(Fb); out["svm_onehot_theirs" + sfx] = (np.stack([SVC().fit(Sa, Ytr[:, o]).predict(Sb) for o in range(Ytr.shape[1])], 1).astype(float), {"seconds": round(time.time() - t0)})
    elif group == "tuned":
        for kind in ("rf", "gb", "mlp"):
            for eq in EQS:
                Fa, Fb = (flat(Etr), flat(Ete)) if kind == "mlp" else (Xtr, Xte)
                if eq: Fa, Fb = np.hstack([Fa, eqx(Xtr)]), np.hstack([Fb, eqx(Xte)])
                P, info = tuned(kind, Fa, Ytr, Fb, seed, a.threads, a.tiny); info["seconds"] = round(time.time() - t0); out[f"{kind}_tuned" + (tag if eq else "")] = (P, info)
    elif group == "svm":  # follow-up E6: tuned RBF SVM on one-hot input, without and with the 64 indicators
        import scipy.sparse as sp
        for eq in EQS:
            Fa, Fb = sp.csr_matrix(flat(Etr)), sp.csr_matrix(flat(Ete))
            if eq: Fa, Fb = sp.hstack([Fa, sp.csr_matrix(eqx(Xtr))], "csr"), sp.hstack([Fb, sp.csr_matrix(eqx(Xte))], "csr")
            P, info = tuned("svm", Fa, Ytr, Fb, seed, a.threads, a.tiny); info["seconds"] = round(time.time() - t0); out["svm_tuned" + (tag if eq else "")] = (P, info)
    elif group == "mlp_probe":  # follow-up (docs/plan_followups.md, 9 Dec 2026): which settings reproduce the published MLP? A four-layer MLP with the Keras defaults (Glorot-uniform weights, zero biases, sigmoid outputs + binary cross-entropy, Adam 1e-3 eps 1e-7, batches of 16) on the unscaled integer codes; one training of 60 epochs per width, scored after epochs 10, 30 and 60 (tiny: width 16, epochs 1 and 2)
        import torch; nn = torch.nn; ep = (1, 2) if a.tiny else (10, 30, 60); Xa, Ya, Xb = (torch.tensor(x, dtype=torch.float32) for x in (Xtr, Ytr, Xte))
        for w in (16,) if a.tiny else (16, 32, 64, 128):
            torch.manual_seed(seed); rng = np.random.default_rng(seed); dims = [Xtr.shape[1]] + [w] * 4; net = nn.Sequential(*[l for i, o in zip(dims, dims[1:]) for l in (nn.Linear(i, o), nn.ReLU())], nn.Linear(w, Ytr.shape[1]))
            for m in net:
                if isinstance(m, nn.Linear): nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-7)
            for e in range(1, max(ep) + 1):
                pm = rng.permutation(len(Xtr)); tot = 0.
                for i in range(0, len(pm), 16):
                    j = torch.from_numpy(pm[i:i + 16]); opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xa[j]), Ya[j]); loss.backward(); opt.step(); tot += loss.item() * len(j)
                if e in ep:
                    with torch.no_grad(): P = torch.sigmoid(net(Xb)).numpy()
                    out[f"mlp_probe_w{w}_e{e}"] = (P, {"width": w, "epochs": e, "train_loss": tot / len(pm), "seconds": round(time.time() - t0)})  # train_loss = mean over the rows of that epoch
    else: raise SystemExit(f"unknown group {group}")
    return out

def save(path, meta, Y, outs, sets=None):
    """json: metrics per model (per test set when `sets` is given); npz: per-decision probabilities and predictions."""
    from sklearn.metrics import roc_auc_score
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True); res = dict(meta); res["models"] = {}; arrs = {"Y": Y.astype(np.uint8)}
    if sets is not None: arrs["set_id"] = sets["id"].astype(np.int8)
    for name, (P, info) in outs.items():
        arrs[name + "__prob"] = np.asarray(P, np.float32); arrs[name + "__pred"] = (np.asarray(P) >= .5).astype(np.uint8)
        if sets is None: res["models"][name] = dict(D.metrics(P, Y), **info, **({"auc": float(roc_auc_score(Y.ravel(), np.asarray(P).ravel()))} if Y.shape[1] == 1 and len(np.unique(P)) > 2 else {}))  # AUC only for single-operation data (amazon1) and for models that output probabilities
        else: res["models"][name] = dict(info, per_set={nm: (D.metrics(P[sets["id"] == i], Y[sets["id"] == i]) if sets["ok"][i] else None) for i, nm in enumerate(sets["names"])})
    np.savez_compressed(path[:-5] + ".npz", **arrs); tmp = path + ".tmp"; json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, path)  # json written last and atomically: jobqueue.py treats an existing --out file as 'job finished', so a half-written file must never exist
    for name, v in res["models"].items(): print(name, {k: round(x, 4) for k, x in v.items() if k in ("f1", "fpr", "tpr", "auc")} if sets is None else {s: (round(m["f1"], 4) if m else None) for s, m in v["per_set"].items()}, flush=True)

def cold_split(seed, uid, rid):
    """E3: hold out 20% of user ids and 20% of resource ids; train on tuples with neither held out minus a 15% warm test; test sets warm / user-cold / resource-cold / both-cold."""
    rng = np.random.default_rng(seed); uh = rng.choice(np.unique(uid), int(round(.2 * len(np.unique(uid)))), replace=False); rh = rng.choice(np.unique(rid), int(round(.2 * len(np.unique(rid)))), replace=False)
    u_h, r_h = np.isin(uid, uh), np.isin(rid, rh); pool = np.flatnonzero(~u_h & ~r_h); perm = rng.permutation(pool); nw = int(round(.15 * len(pool)))
    warm, train = perm[:nw], perm[nw:]; uc, rc, bc = np.flatnonzero(u_h & ~r_h), np.flatnonzero(~u_h & r_h), np.flatnonzero(u_h & r_h)
    assert not (set(uid[train]) & set(uid[np.r_[uc, bc]])) and not (set(rid[train]) & set(rid[np.r_[rc, bc]])), "held-out entity leaked into training"
    assert len(set(train) | set(warm) | set(uc) | set(rc) | set(bc)) == len(train) + len(warm) + len(uc) + len(rc) + len(bc), "split overlap"
    return train, [("warm", warm), ("user_cold", uc), ("resource_cold", rc), ("both_cold", bc)]

def check_value_split(X, train, tests, codes, side):
    """the invariants of value_split, recomputed from X: no training row holds a drawn code on a held-out side; train and the test sets are disjoint and cover every row."""
    hu, hr = np.isin(X[:, :M], codes).any(1), np.isin(X[:, M:], codes).any(1); idx = np.concatenate([train] + [i for _, i in tests])
    assert not {"both": hu | hr, "user": hu, "resource": hr}[side][train].any(), "held-out value leaked into training"
    assert len(idx) == len(X) == len(np.unique(idx)), "split overlap or gap"

def value_split(seed, X, Y, h, side):
    """Experiment B: hold h attribute values (codes found in a user and in a resource field of X, the pooled visible codes) out of training. The draw is repeated (at most 1000 times) until at least half of all rows hold none of the codes and each of the user-only / resource-only / both-sides sets has >= 50 rows and both labels; the codes depend on (seed, h) only, never on `side`.
    both: train on rows without a drawn code, tests user_value / resource_value / both_value. user (resource): train on rows without a drawn code on the user (resource) side, test = all rows with one on that side. A random 15% of the training pool is the warm test set.
    Returns train rows, [(test set name, rows)] with warm first, and what the json stores (codes, draws, eligible, clean = share of rows with no drawn code)."""
    eligible = np.intersect1d(np.unique(X[:, :M]), np.unique(X[:, M:])); rng = np.random.default_rng([seed, h])
    for draws in range(1, 1001):
        codes = rng.choice(eligible, h, replace=False); hu, hr = np.isin(X[:, :M], codes).any(1), np.isin(X[:, M:], codes).any(1)
        if (~hu & ~hr).mean() >= .5 and all(m.sum() >= 50 and 0 < Y[m].mean() < 1 for m in (hu & ~hr, ~hu & hr, hu & hr)): break
    else: raise SystemExit(f"value_split: no acceptable draw of {h} codes in 1000 tries (seed {seed}, {len(eligible)} eligible codes)")
    pool, tests = {"both": (~hu & ~hr, [("user_value", hu & ~hr), ("resource_value", ~hu & hr), ("both_value", hu & hr)]), "user": (~hu, [("user_side", hu)]), "resource": (~hr, [("resource_side", hr)])}[side]
    perm = rng.permutation(np.flatnonzero(pool)); nw = int(round(.15 * len(perm))); train, tests = perm[nw:], [("warm", perm[:nw])] + [(n, np.flatnonzero(m)) for n, m in tests]
    check_value_split(X, train, tests, codes, side)
    return train, tests, dict(codes=sorted(int(c) for c in codes), draws=draws, eligible=len(eligible), clean=float((~hu & ~hr).mean()))

def permute(E, cond, seed):
    """E4: permutations of the one-hot grid E (N, 16, V): none | same (one value-column permutation for every row) | user (independent permutations for user rows and resource rows) | fields (one permutation of the 16 field rows)."""
    rng = np.random.default_rng(10_000 + seed); V = E.shape[2]
    if cond == "none": return E
    if cond == "same": return E[:, :, rng.permutation(V)]
    if cond == "user":
        pu = rng.permutation(V); pr = rng.permutation(V)
        while (pu == pr).all(): pr = rng.permutation(V)
        return np.concatenate([E[:, :M][:, :, pu], E[:, M:][:, :, pr]], 1)
    if cond == "fields": return E[:, rng.permutation(E.shape[1]), :]
    raise SystemExit(f"unknown cond {cond}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("exp", choices=["main", "cold", "layout", "values", "search"]); p.add_argument("--ds", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group", default="resnet"); p.add_argument("--cond", default="none"); p.add_argument("--model", default="resnet"); p.add_argument("--h", type=int, default=2); p.add_argument("--side", choices=["both", "user", "resource"], default="both"); p.add_argument("--cfg", type=int, choices=range(len(GRIDS["resnet"]))); p.add_argument("--search", default="results/m0"); p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=1); p.add_argument("--device", default="cpu", help="the stored results were produced with mps; cpu and cuda are untested for the full runs"); p.add_argument("--tiny", action="store_true", help="smoke test: 400 training rows, 2 epochs, 2 grid entries, depth 8")
    p.add_argument("--expose-all", action="store_true", help="diagnostic (11 Dec 2026 follow-up): show the model ALL metadata fields instead of the released code's 8 + 8; main with groups resnet, resnet_head, resnet_linhead, theirs only")
    p.add_argument("--eq-subset", choices=["same", "other"], help="post hoc (12 Dec 2026): only the indicators that compare one attribute on both sides, or all the others, and no fit without indicators; main with group theirs_eq, tuned or svm"); a = p.parse_args()
    if a.eq_subset and (a.exp != "main" or a.group not in ("theirs_eq", "tuned", "svm") or a.ds.startswith("amazon")): raise SystemExit("--eq-subset: only `main` with group theirs_eq, tuned or svm, on the synthetic datasets")
    if a.expose_all and (a.exp != "main" or a.group not in ("resnet", "resnet_head", "resnet_linhead", "theirs")): raise SystemExit("--expose-all: only `main` with group resnet, resnet_head, resnet_linhead or theirs (the equality indicators and the other baseline groups assume 8 + 8 visible fields)")
    import torch; torch.set_num_threads(a.threads)
    Xtr, Ytr, Xte, Yte, kind = D.load(a.ds, a.expose_all); meta = dict(exp=a.exp, ds=a.ds, seed=a.seed, group=a.group, tiny=a.tiny, protocol="all metadata exposed (diagnostic)" if a.expose_all else "paper (released-code columns)", torch=torch.__version__)
    if a.eq_subset: meta["eq_subset"] = a.eq_subset
    if a.exp == "main":
        if a.tiny: Xtr, Ytr, Xte, Yte = Xtr[:400], Ytr[:400], Xte[:200], Yte[:200]
        Etr, Ete = D.encode(Xtr, Xte, kind); outs = train_models(a.group, a.ds, a.seed, Xtr, Ytr, Etr, Xte, Ete, a); meta.update(n_train=len(Xtr), n_test=len(Xte)); save(a.out, meta, Yte, outs)
    elif a.exp == "cold":
        tr_, te_ = D.rd(f"{D.ROOT}/synthetic/{a.ds}/train_{a.ds}.sample"), D.rd(f"{D.ROOT}/synthetic/{a.ds}/test_{a.ds}.sample")
        X, Y = np.vstack([Xtr, Xte]), np.vstack([Ytr, Yte]); uid, rid = np.r_[tr_[:, 0], te_[:, 0]], np.r_[tr_[:, 1], te_[:, 1]]
        train, tests = cold_split(a.seed, uid, rid)
        if a.tiny: train = train[:400]; tests = [(n, i[:60]) for n, i in tests]
        ti = np.concatenate([i for _, i in tests]); sid = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(tests)])
        Etr, Ete = D.encode(X[train], X[ti], kind); outs = train_models(a.group, a.ds, a.seed, X[train], Y[train], Etr, X[ti], Ete, a)
        ok = [(sid == k).sum() >= 50 and 0 < Y[ti][sid == k].mean() < 1 for k in range(len(tests))]; meta.update(n_train=len(train), set_sizes={n: int(len(i)) for n, i in tests}, set_ok=[bool(o) for o in ok])
        save(a.out, meta, Y[ti], outs, sets={"id": sid, "names": [n for n, _ in tests], "ok": ok})
    elif a.exp == "values":
        X, Y = np.vstack([Xtr, Xte]), np.vstack([Ytr, Yte]); train, tests, info = value_split(a.seed, X, Y, a.h, a.side)
        if a.tiny: train = train[:400]; tests = [(n, i[:60]) for n, i in tests]
        ti = np.concatenate([i for _, i in tests]); sid = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(tests)])
        Etr, Ete = D.encode(X[train], X[ti], kind); outs = train_models(a.group, a.ds, a.seed, X[train], Y[train], Etr, X[ti], Ete, a)  # one-hot grid over train and test rows together: a held-out code keeps its (all-zero in training) column
        ok = [(sid == k).sum() >= 50 and 0 < Y[ti][sid == k].mean() < 1 for k in range(len(tests))]
        meta.update(h=a.h, side=a.side, codes=info["codes"], draws=info["draws"], eligible=info["eligible"], clean_share=info["clean"], n_train=len(train), set_sizes={n: int(len(i)) for n, i in tests}, set_ok=[bool(o) for o in ok])
        save(a.out, meta, Y[ti], outs, sets={"id": sid, "names": [n for n, _ in tests], "ok": ok})
    elif a.exp == "search":  # experiment C: the validation rows are drawn as tuned() draws them; Yte is never read here and Xte only gives the width of the one-hot grid, as in main
        if a.seed or a.cfg is None: raise SystemExit("search: seed 0 only, and --cfg is required")
        if a.tiny: Xtr, Ytr, Xte = Xtr[:400], Ytr[:400], Xte[:200]
        c = GRIDS["resnet"][a.cfg]; Etr, _ = D.encode(Xtr, Xte, kind); idx = np.random.default_rng(a.seed).permutation(len(Xtr)); k = len(idx) // 5; va, tr = idx[:k], idx[k:]; t0 = time.time()
        net, hist = D.train_resnet(Etr[tr], Ytr[tr], None, 8 if a.tiny else c["depth"], a.seed, a.device, 2 if a.tiny else None, tf_same=True, rate=c["rate"], l2=c["penalty"])
        meta.update(group="search", cfg=a.cfg, n_train=len(tr), n_val=len(va)); save(a.out, meta, Ytr[va], {f"resnet_cfg{a.cfg}": (D.predict(net, Etr[va], a.device), dict(c, epochs=len(hist), final_train_loss=hist[-1]["train_loss"], seconds=round(time.time() - t0)))})
    else:
        if a.tiny: Xtr, Ytr, Xte, Yte = Xtr[:400], Ytr[:400], Xte[:200], Yte[:200]
        Etr, Ete = D.encode(Xtr, Xte, kind); Etr, Ete = permute(Etr, a.cond, a.seed), permute(Ete, a.cond, a.seed); meta.update(cond=a.cond, model=a.model, n_train=len(Xtr), n_test=len(Xte))
        if a.model == "resnet":
            net, hist = D.train_resnet(Etr, Ytr, Ete, 8, a.seed, a.device, 2 if a.tiny else None, tf_same=True); outs = {"resnet8": (D.predict(net, Ete, a.device), {"depth": 8, "epochs": len(hist), "final_train_loss": hist[-1]["train_loss"]})}
        else:
            from sklearn.neural_network import MLPClassifier
            outs = {"mlp_onehot": (MLPClassifier((128,) * 4, random_state=a.seed).fit(flat(Etr), Ytr).predict_proba(flat(Ete)), {})}
        save(a.out, meta, Yte, outs)
