"""Self-check of the edited-request tests (src/dlbac_revisited/edited.py) on planted data; needs no dataset and trains nothing.
A toy world with nm metadata per side and a planted rule "grant if and only if at least k attributes match" is built for nm = 8, 10 and 13, k = 2 and 3.
usage: python -I tests/test_edited.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import edited as E

assert list(E.visible(8)) == list(range(8)) and list(E.visible(10)) == [2, 3, 4, 5, 6, 7] and list(E.visible(13)) == [5, 6, 7]


def world(nm, k, n, rng):
    X = rng.integers(0, 4, (n, 2 * nm)); m = (X[:, :nm] == X[:, nm:]).sum(1)
    Y = np.zeros((n, 4), int); Y[m >= k, 0] = 1; Y[m >= k + 1, 1] = 1  # operation 0 needs k matches, operation 1 needs k + 1
    return X, Y


for nm in (8, 10, 13):
    for k in (2, 3):
        rng = np.random.default_rng(nm * 10 + k); XAtr, Ytr = world(nm, k, 3000, rng); XAte, Yte = world(nm, k, 1500, rng); vis = E.visible(nm)
        # expose(): attribute a of the user is exposed column a, attribute a of the resource is exposed column 8 + a - (nm - 8)
        X = E.expose(XAte, nm); assert X.shape[1] == 16 and all((X[:, a] == XAte[:, a]).all() and (X[:, 16 + a - nm] == XAte[:, nm + a]).all() for a in vis)
        kk, s_tr, s_te = E.structure(XAtr, Ytr, XAte, Yte, nm); assert kk == k
        ed = E.edits(XAtr, XAte, Yte, s_te, nm, k, seed=0)
        rows, M_ = ed["match"]; base = XAte[rows]; diff = M_ != base
        assert len(rows) > 20 and (Yte[rows].any(1)).all() and (s_te[rows].sum(1) == k).all()
        assert (diff.sum(1) == 1).all() and not diff[:, :nm].any()  # exactly one value changed, on the resource side
        col = diff[:, nm:].argmax(1); assert np.isin(col, vis).all() and s_te[rows, col].all()  # ... of a visible attribute that matched
        assert ((M_[:, :nm] == M_[:, nm:]).sum(1) == k - 1).all()  # so one required match is gone
        assert (E.expose(M_, nm) != E.expose(base, nm)).sum(1).min() == 1  # and the model can see the change
        rows, F_ = ed["reference"]; base = XAte[rows]; diff = F_ != base; col = diff[:, nm:].argmax(1)
        assert (diff.sum(1) == 1).all() and not diff[:, :nm].any() and np.isin(col, vis).all() and not s_te[rows, col].any()  # one visible attribute that did not match
        assert ((F_[:, :nm] == F_[:, nm:]).sum(1) == k).all()  # the matches are untouched
        rows, S_ = ed["swap"]; assert len(rows) > 20 and (S_[:, nm:] == XAte[rows, nm:]).all() and ((S_[:, :nm] == S_[:, nm:]).sum(1) < k).all()  # same resource, another user, the rule now says deny
        again = E.edits(XAtr, XAte, Yte, s_te, nm, k, seed=0); assert all((ed[q][1] == again[q][1]).all() for q in ed)  # the edits depend only on the seed
        # a scorer that follows the planted rule on the VISIBLE attributes loses a grant when a visible match is removed; one that ignores matches keeps everything
        rule = lambda XA: ((E.expose(XA, nm)[:, vis] == E.expose(XA, nm)[:, 16 + vis - nm]).sum(1) >= (s_te[ed["match"][0]][:, vis].sum(1).min()))[:, None] * np.ones((1, 4))
        rows, M_ = ed["match"]; least = s_te[rows][:, vis].sum(1) == s_te[rows][:, vis].sum(1).min()  # the requests with the fewest visible matches
        r = E.kept(rule(XAte[rows][least]), rule(M_[least])); assert r["granted_before"] == 1. and r["granted_after"] == 0. and r["kept"] == 0.
        blind = lambda XA: np.ones((len(XA), 4)); r = E.kept(blind(XAte[rows]), blind(M_)); assert r["kept"] == 1. and r["cases"] == len(rows)
        # veto: a model that grants everything keeps every true grant and loses false grants only (the table is built from the training labels)
        v = E.veto(np.ones(Yte.shape), Ytr, Yte, s_tr, s_te, nm); assert v["after"]["tpr"] == 1. == v["before"]["tpr"] and v["after"]["fpr"] < v["before"]["fpr"] and v["withdrawn"] > 0

assert E.kept(np.array([[.9, .1], [.8, .7]]), np.array([[.6, .9], [.2, .7]])) == dict(cases=2, granted_before=.75, granted_after=.75, kept=2 / 3)
try: E.structure(np.array([[1, 2, 1, 2]]), np.array([[1]]), np.array([[1, 2, 3, 4]]), np.array([[1]]), 2); raise SystemExit("structure() accepted a granting test tuple with fewer matches than k")  # training minimum k = 2, the test tuple has 0 matches and grants
except AssertionError: pass
print("edited selfcheck OK")
