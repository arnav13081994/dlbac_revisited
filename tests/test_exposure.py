"""Self-check of the 11 Dec 2026 follow-up (docs/plan_followups.md): the linear head has no ReLU, the hidden head of E5 keeps its ReLU and its state-dict layout, and --expose-all shows 26 columns on 28k (16 with the released code's columns); --eq-subset same (12 Dec 2026) keeps exactly the indicators of the attributes that both sides show.
The column check reads the authors' data (DLBAC_DATA, default external/DlbacAlpha/dataset) and is skipped, with a message, when that folder is absent. usage: python -I tests/test_exposure.py"""
import os, sys
import numpy as np, torch.nn as nn
sys.path.insert(0, "src/dlbac_revisited"); import dlbac as D
lins = lambda net: [(m.in_features, m.out_features) for m in net.out.modules() if isinstance(m, nn.Linear)]; relus = lambda net: sum(isinstance(m, nn.ReLU) for m in net.out.modules())
a, b, c = D.ResNetV1(8, 4), D.ResNetV1(8, 4, hidden=128), D.ResNetV1(8, 4, hidden=128, linear=True)
assert relus(a) == 0 and lins(a) == [(64, 4)] and relus(b) == 1 and lins(b) == [(64, 128), (128, 4)] and relus(c) == 0 and lins(c) == [(64, 128), (128, 4)]
assert list(b.out.state_dict()) == ["0.weight", "0.bias", "2.weight", "2.bias"]  # the E5 head is unchanged, so stored cells still reproduce
net, _ = D.train_resnet(np.zeros((32, 16, 5), np.uint8), np.zeros((32, 4)), None, 8, 0, "cpu", 1, hidden=128, linear=True); assert relus(net) == 0  # train_resnet passes `linear` on
if os.path.isdir(D.ROOT):
    ds = "u4k-r6k-auth28k"; X, Xe = D.load(ds)[0], D.load(ds, expose_all=True)[0]
    assert X.shape[1] == 16 and Xe.shape[1] == 26 and D.load(ds, True)[2].shape[1] == 26  # 13 + 13 metadata fields exposed, against 8 + 8
    assert (Xe[:, :8] == X[:, :8]).all() and (Xe[:, 18:] == X[:, 8:]).all()  # the released columns are user 0-7 and the last 8 resource fields
    import run_cell as R  # experiment H: which attributes both sides show is found here by content, not by the position formula of eq_cols
    for ds, n in (("u4k-r4k-auth11k", 8), ("u4k-r4k-auth21k", 5), ("u4k-r6k-auth28k", 3)):
        X, F = D.load(ds)[0], D.load(ds, expose_all=True)[0]; nm = F.shape[1] // 2
        shown = lambda cols, off: {k for k in range(nm) if any((F[:, off + k] == X[:, c]).all() for c in cols)}
        both = sorted(shown(range(8), 0) & shown(range(8, 16), nm)); same, other = R.eq_cols(ds, "same"), R.eq_cols(ds, "other")
        assert len(same) == len(both) == n and (R.eqf(X)[:, same] == np.stack([F[:, k] == F[:, nm + k] for k in both], 1)).all()
        assert not set(same) & set(other) and sorted(same + other) == list(range(64))
else: print(f"skipped the column check: {D.ROOT} not found (set DLBAC_DATA)")
print("exposure selfcheck OK")
