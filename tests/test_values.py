"""Self-check of the attribute-value hold-out (run_cell.value_split, docs/plan_followups.md experiment B) on planted data; needs no dataset and trains nothing.
Planted world: 20,000 rows, 8 + 8 fields of codes 0-99, plus code 100 that occurs only in a user field and code 101 only in a resource field (neither may ever be drawn).
usage: python -I tests/test_values.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "dlbac_revisited")); import run_cell as C

rng = np.random.default_rng(0); X = rng.integers(0, 100, (20000, 16)); X[:50, 0] = 100; X[50:100, 8] = 101; Y = rng.integers(0, 2, (20000, 4))
for h in (1, 2, 3):
    for seed in (0, 1):
        res = {s: C.value_split(seed, X, Y, h, s) for s in ("both", "user", "resource")}; codes, info = res["both"][2]["codes"], res["both"][2]
        assert len(codes) == h and not {100, 101} & set(codes) and info["eligible"] == 100  # only codes on both sides are eligible
        assert all(r[2] == info for r in res.values())  # the accepted codes, the number of draws and the clean share do not depend on the side
        again = C.value_split(seed, X, Y, h, "both"); assert again[2] == info and (again[0] == res["both"][0]).all()  # same seed and h, same split
        hu, hr = np.isin(X[:, :8], codes).any(1), np.isin(X[:, 8:], codes).any(1); assert abs(info["clean"] - (~hu & ~hr).mean()) < 1e-12 and info["clean"] >= .5
        for side, pool, names, masks in (("both", ~hu & ~hr, ["user_value", "resource_value", "both_value"], [hu & ~hr, ~hu & hr, hu & hr]), ("user", ~hu, ["user_side"], [hu]), ("resource", ~hr, ["resource_side"], [hr])):
            train, tests, _ = res[side]; T = dict(tests); assert [n for n, _ in tests] == ["warm"] + names
            assert len(T["warm"]) == round(.15 * pool.sum()) and len(train) + len(T["warm"]) == pool.sum() and pool[train].all() and pool[T["warm"]].all()  # the 15% warm test comes out of the training pool
            for n, m in zip(names, masks): assert (np.sort(T[n]) == np.flatnonzero(m)).all()
            for k in names: assert len(T[k]) >= 50 and 0 < Y[T[k]].mean() < 1 if side == "both" else len(T[k]) > 0
            C.check_value_split(X, train, tests, codes, side)  # the checks of the function itself pass on its own output
        assert not hu[res["user"][0]].any() and hr[res["user"][0]].any() and not hr[res["resource"][0]].any() and hu[res["resource"][0]].any()  # one-sided: the code is still seen on the other side
        # a deliberately faulty split must be caught: a held-out row in training (leak), then a row twice (overlap)
        for side, leak in (("both", "user_value"), ("user", "user_side"), ("resource", "resource_side")):
            train, tests, _ = res[side]; bad = np.r_[train, dict(tests)[leak][0]]
            try: C.check_value_split(X, bad, tests, codes, side); raise SystemExit(f"a held-out row in training went unnoticed (side {side})")
            except AssertionError as e: assert "leaked" in str(e), e
            try: C.check_value_split(X, np.r_[train, train[0]], tests, codes, side); raise SystemExit("a duplicated row went unnoticed")
            except AssertionError as e: assert "overlap" in str(e), e
try: C.value_split(0, X[:6000], np.ones((6000, 4), int), 2, "both"); raise SystemExit("accepted a draw although no test set holds both labels")  # the label rule rejects every draw
except SystemExit as e: assert "no acceptable draw" in str(e), e
try: C.value_split(0, X, Y, 8, "both"); raise SystemExit("accepted 8 codes although fewer than half of the rows are free of them")  # (1 - 8/100)^16 = 26% of the rows hold none
except SystemExit as e: assert "no acceptable draw" in str(e), e
print("values selfcheck OK")
