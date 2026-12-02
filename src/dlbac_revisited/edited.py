"""Edited-request tests (protocol: docs/plan_edited_requests.md). One job = one (dataset, seed, group). It trains the model of a stored cell again with the same call,
compares its test outputs with the stored ones, and scores copies of test requests that were edited so that the data's own rule says deny.
  groups: resnet | resnet_head   the call of run_cell.train_models (stored cells: results/e1 and results/f1)
          gb_tuned_eq            one fit with the tuned setting stored in results/e1/<ds>_s<seed>_tuned.json (no new search)
The rule: in every synthetic dataset a tuple that grants any operation has at least k attributes on which the user and the resource hold the same value (k = 2 or 3,
counted over ALL metadata; `structure` asserts that there is no exception). The released code shows a model only user attributes 0-7 and the LAST 8 resource attributes,
so with nm > 8 metadata per side only attributes nm-8..7 are visible on both sides. The edits change only those.
Writes <out>.json and <out>.npz in run_cell.save format (the tests are under models.<group>.edited) and, for the ResNets, <out>.pt (weights; not in git).
usage: python -I src/dlbac_revisited/edited.py --ds u4k-r4k-auth11k --seed 0 --group resnet --device mps --out results/i1/u4k-r4k-auth11k_s0_resnet.json
       env DLBAC_STORED = folder of the stored results (default results): the confusion counts are always compared, the per-decision arrays (*.npz) when present."""
import argparse, json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")  # before numpy/sklearn load, as in run_cell.py
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dlbac as D, run_cell as R
M = R.M; STORED = os.environ.get("DLBAC_STORED", "results")
SOURCE = {"resnet": ("e1", "resnet"), "resnet_head": ("f1", "resnet_head"), "gb_tuned_eq": ("e1", "tuned")}  # group -> (stored folder, stored cell name)
visible = lambda nm: np.arange(nm - M, M)  # the attributes a model sees on both sides (all 8 when nm = 8)
expose = lambda XA, nm: np.c_[XA[:, :M], XA[:, 2 * nm - M:]]  # full rows (nm user + nm resource attributes) -> the 16 columns the released code shows a model (dlbac.load)


def structure(XAtr, Ytr, XAte, Yte, nm):
    """k = the fewest same-attribute matches among the granting training tuples; no granting tuple of either file may have fewer."""
    s_tr, s_te = XAtr[:, :nm] == XAtr[:, nm:], XAte[:, :nm] == XAte[:, nm:]; k = int(s_tr.sum(1)[Ytr.any(1)].min())
    assert not Ytr[s_tr.sum(1) < k].any() and not Yte[s_te.sum(1) < k].any(), "a tuple with fewer than k matches grants an operation"
    return k, s_tr, s_te


def edits(XAtr, XAte, Yte, s_te, nm, k, seed):
    """Edited copies of test requests, as full rows: name -> (test row numbers, edited rows).
    match     : requests that grant something, have exactly k matches and at least one visible; the resource's value of ONE visible matching attribute becomes another training value (k-1 matches: the rule says deny)
    reference : the same requests; one visible attribute that does NOT match is overwritten and still does not match (k matches; the true label is unknown)
    swap      : requests that grant something; the user becomes a random training user; kept when fewer than k matches remain (the rule says deny)"""
    rng = np.random.default_rng(10_000 + seed); vis = visible(nm); grants = Yte.any(1)
    rows = np.flatnonzero(grants & (s_te.sum(1) == k) & s_te[:, vis].any(1)); E, F = XAte[rows].copy(), XAte[rows].copy(); has = np.zeros(len(rows), bool)
    for n, i in enumerate(rows):
        a = rng.choice(vis[s_te[i, vis]]); pool = XAtr[:, nm + a]; E[n, nm + a] = rng.choice(pool[pool != XAte[i, a]])
        free = vis[~s_te[i, vis]]
        if len(free):
            b = rng.choice(free); pool = XAtr[:, nm + b]; pool = pool[(pool != XAte[i, b]) & (pool != XAte[i, nm + b])]
            if len(pool): F[n, nm + b] = rng.choice(pool); has[n] = True
    assert ((E[:, :nm] == E[:, nm:]).sum(1) == k - 1).all() and ((F[has][:, :nm] == F[has][:, nm:]).sum(1) == k).all()
    g = np.flatnonzero(grants); S = XAte[g].copy(); S[:, :nm] = XAtr[rng.integers(0, len(XAtr), len(g)), :nm]; keep = (S[:, :nm] == S[:, nm:]).sum(1) < k
    return {"match": (rows, E), "reference": (rows[has], F[has]), "swap": (g[keep], S[keep])}


def kept(before, after):
    """Among the (request, operation) pairs granted before the edit, the share still granted after it; and both plain shares."""
    b, a = np.asarray(before) >= .5, np.asarray(after) >= .5
    return dict(cases=int(len(b)), granted_before=float(b.mean()), granted_after=float(a.mean()), kept=float(a[b].mean()) if b.any() else None)


def veto(P, Ytr, Yte, s_tr, s_te, nm):
    """Lookup veto from the training labels: a grant is withdrawn when no training tuple with the same pattern of visible matches grants that operation. An unseen pattern withdraws nothing."""
    vis = visible(nm); w = 2 ** np.arange(len(vis)); c_tr, c_te = s_tr[:, vis] @ w, s_te[:, vis] @ w
    seen = {int(c): Ytr[c_tr == c].any(0) for c in np.unique(c_tr)}
    v = np.array([~seen[int(c)] if int(c) in seen else np.zeros(Yte.shape[1], bool) for c in c_te]); pick = lambda m: {q: m[q] for q in ("f1", "fpr", "tpr", "precision")}
    return dict(before=pick(D.metrics(P, Yte)), after=pick(D.metrics(np.where(v, 0., P), Yte)), withdrawn=int(((np.asarray(P) >= .5) & v).sum()), unseen_pattern_rows=int(sum(int(c) not in seen for c in c_te)))


def repro(group, ds, seed, P, Yte):
    """Does the model trained again give the outputs of the stored cell? Confusion counts from the stored json; the probabilities too when the stored npz is present."""
    folder, cell = SOURCE[group]; base = f"{STORED}/{folder}/{ds}_s{seed}_{cell}"; old, now = json.load(open(base + ".json"))["models"][group], D.metrics(P, Yte)
    out = {"counts_equal": all(old[q] == now[q] for q in ("tn", "fp", "fn", "tp")), "prob_identical": None, "max_abs_diff": None}
    if os.path.exists(base + ".npz"):
        a, b = np.load(base + ".npz")[group + "__prob"], np.asarray(P, np.float32); out.update(prob_identical=bool(np.array_equal(a, b)), max_abs_diff=float(np.abs(a - b).max()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--ds", required=True, choices=D.SYNTHETIC); p.add_argument("--seed", type=int, default=0); p.add_argument("--group", required=True, choices=list(SOURCE))
    p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=1); p.add_argument("--out", required=True)
    p.add_argument("--tiny", action="store_true", help="smoke test: 400 training rows, 2 epochs, depth 8; the test rows and the edits stay complete"); a = p.parse_args()
    import torch; torch.set_num_threads(a.threads); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    Xtr, Ytr, Xte, Yte, kind = D.load(a.ds); XAtr, _, XAte, _, _ = D.load(a.ds, expose_all=True); nm = XAtr.shape[1] // 2
    assert np.array_equal(expose(XAtr, nm), Xtr) and np.array_equal(expose(XAte, nm), Xte), "the full rows and the exposed columns disagree"
    k, s_tr, s_te = structure(XAtr, Ytr, XAte, Yte, nm); ed = edits(XAtr, XAte, Yte, s_te, nm, k, a.seed); fit = slice(0, 400) if a.tiny else slice(None); t0 = time.time()
    if a.group == "gb_tuned_eq":
        best = json.load(open(f"{STORED}/e1/{a.ds}_s{a.seed}_tuned.json"))["models"]["gb_tuned_eq"]["best"]; feat = lambda X: np.hstack([X, R.eqf(X)])
        blocks = [Xte] + [expose(E, nm) for _, E in ed.values()]  # one fit; the test rows and every edited row are scored together
        P, *parts = np.split(R.fit_predict("gb", best, feat(Xtr[fit]), Ytr[fit], feat(np.vstack(blocks)), a.seed, a.threads), np.cumsum([len(b) for b in blocks])[:-1]); info = {"best": best}
    else:
        Etr, Ete = D.encode(Xtr, Xte, kind); eye = np.eye(Etr.shape[2], dtype=np.uint8); depth = 8 if (a.tiny or a.ds in D.SYNTHETIC[:2]) else 56  # the depth rule of run_cell.train_models
        net, hist = D.train_resnet(Etr[fit], Ytr[fit], Ete, depth, a.seed, a.device, 2 if a.tiny else None, tf_same=True, hidden=128 if a.group == "resnet_head" else 0)
        P = D.predict(net, Ete, a.device); parts = [D.predict(net, eye[expose(E, nm)], a.device) for _, E in ed.values()]  # the test rows first and alone, exactly as the stored cell scored them
        info = {"depth": depth, "epochs": len(hist), "final_train_loss": hist[-1]["train_loss"]}; torch.save(net.state_dict(), a.out[:-5] + ".pt")
    tests = {name: kept(P[rows], Pe) for (name, (rows, _)), Pe in zip(ed.items(), parts)}; low = s_te.sum(1) < k
    tests.update(k=k, metadata_per_side=nm, visible_attributes=int(len(visible(nm))), natural_below_k=dict(cases=int(low.sum()), granted=float((P[low] >= .5).mean())), veto=veto(P, Ytr, Yte, s_tr, s_te, nm))
    info.update(edited=tests, seconds=round(time.time() - t0))
    if not a.tiny: info["repro"] = repro(a.group, a.ds, a.seed, P, Yte)
    R.save(a.out, dict(exp="edited", ds=a.ds, seed=a.seed, group=a.group, tiny=a.tiny, protocol="paper (released-code columns)", torch=torch.__version__, n_train=len(Xtr[fit]), n_test=len(Xte)), Yte, {a.group: (P, info)})
