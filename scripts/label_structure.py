"""Structure of the labels in the authors' eight synthetic datasets, from the data files alone (train and test file together; nothing is trained).
For each dataset: k = the fewest attributes on which the user and the resource hold the same value among the tuples that grant an operation, and how many granting tuples have fewer (none);
where the tuples that deny every operation sit; and how much of the rule a model can see (the released code exposes user attributes 0-7 and the last 8 resource attributes).
usage (from the repository root, with the submodule checked out): python -I scripts/label_structure.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import dlbac as D, edited as E
print("dataset            tuples  nm  k  granting  below k | deny-all  on resources (of)   'deny-all iff that resource'  same test on users | visible attrs  granting tuples with < k visible matches | test requests for the match edit")
for ds in D.SYNTHETIC:
    raw = np.vstack([D.rd(f"{D.ROOT}/synthetic/{ds}/train_{ds}.sample"), D.rd(f"{D.ROOT}/synthetic/{ds}/test_{ds}.sample")]); uid, rid = raw[:, 0], raw[:, 1]
    XAtr, Ytr, XAte, Yte, _ = D.load(ds, expose_all=True); nm = XAtr.shape[1] // 2; k, s_tr, s_te = E.structure(XAtr, Ytr, XAte, Yte, nm)
    same, Y = np.vstack([s_tr, s_te]), np.vstack([Ytr, Yte]); grants = Y.any(1); m = same.sum(1); vis = E.visible(nm); deny = ~grants
    r_, u_ = np.unique(rid[deny]), np.unique(uid[deny]); usable = int((Yte.any(1) & (s_te.sum(1) == k) & s_te[:, vis].any(1)).sum()); exact = int((Yte.any(1) & (s_te.sum(1) == k)).sum())
    print(f"{ds:18s} {len(Y):6d} {nm:3d} {k:2d} {grants.sum():9d} {int((grants & (m < k)).sum()):8d} | {deny.sum():8d}  {len(r_):4d} ({len(np.unique(rid)):5d})           {np.mean(np.isin(rid, r_) == deny):6.1%}"
          f"                    {np.mean(np.isin(uid, u_) == deny):6.1%}        | {len(vis):7d}        {int((grants & (same[:, vis].sum(1) < k)).sum()):6d} ({np.mean(same[grants][:, vis].sum(1) < k):5.1%})                       | {usable} of {exact} with exactly k matches")
