"""Writes the job lists: one shell command per line, each ending in `--out <file>.json > <file>.log 2>&1` (jobqueue.py relies on that ending).
  jobs/main_gpu.txt, jobs/main_cpu.txt              E1 (authors' split), E3 (cold splits), E4 (column order): ResNets on the GPU list, classical models on the CPU list
  jobs/followup_gpu.txt, jobs/followup_cpu.txt      E5 (ResNet with a hidden layer in the output head) and E6 (tuned SVM)
  jobs/followup_gpu_cold_head.txt                   E5c: the head-only ResNet on the cold splits
  jobs/default_eq_cpu.txt                           the paper's default baselines with the 64 indicators appended (results/g1)
  jobs/default_onehot_cpu.txt                       the paper's default MLP and SVM on the one-hot grid, untuned, without and with the 64 indicators (results/j1; docs/plan_followups.md, experiment A)
  jobs/amazon_gpu.txt, jobs/amazon_cpu.txt          the authors' real-world amazon1 data, no indicators (results/h1)
  jobs/edited_gpu.txt, jobs/edited_cpu.txt          edited-request tests (src/dlbac_revisited/edited.py, results/i1): the two ResNets on the GPU list, tuned GB + indicators on the CPU list
  jobs/values_pilot_gpu.txt, jobs/values_pilot_cpu.txt   experiment B pilot (docs/plan_followups.md, results/k0): 11k and 12k, seeds 0-2, h = 1, 2, 3 (both sides) and h = 2 (user side only, resource side only); the two ResNets on the GPU list, tuned RF/GB/MLP and tuned SVM on the CPU list
  jobs/resnet_search_gpu.txt                        experiment C (docs/plan_followups.md, results/m0): 12 ResNet configurations (depth 8/20/56 x rate x L2 penalty) on 80% of the training rows of each dataset, seed 0, scored on the other 20%; 96 jobs
  jobs/resnet_tuned_gpu.txt                         experiment C refits (results/m1): group resnet_tuned = the best of the 12 searches of that dataset, all training rows, seeds 0-4; 40 jobs, start only after the 96 searches have finished
  jobs/mlp_probe_cpu.txt                            probe of the published MLP (docs/plan_followups.md, 9 Dec 2026, results/n1): Keras-default four-layer MLP, widths 16-128, scored after 10, 30 and 60 epochs; seed 0, 8 jobs
  jobs/exposure_gpu.txt                             follow-up of 11 Dec 2026 (docs/plan_followups.md): results/o1 = 28k with all metadata exposed (--expose-all, seeds 0-2), o2 = the other five hidden-metadata datasets exposed (seed 0), o3 = the linear-head control (group resnet_linhead, all eight datasets, seed 0); 16 jobs
  jobs/exposure_cpu.txt                             follow-up of 11 Dec 2026, evening (docs/plan_followups.md, results/p1): the paper's default baselines (group theirs: RF, SVM, MLP) with all metadata exposed (--expose-all) on the six hidden-metadata datasets, seeds 0-4; 30 jobs
  jobs/eqsubset_cpu.txt                             experiment H (docs/plan_followups.md, 12 Dec 2026, results/q1): --eq-subset on all eight datasets, seeds 0-4: theirs_eq (same, other), then tuned (same, other), then svm (same); 200 jobs
Seed-major within each phase, so partial results cover all 8 datasets early. The stored results in results/ came from exactly these lines.
usage: python -I src/dlbac_revisited/joblists.py [--python ./.venv/bin/python] [--device mps] [--results results] [--jobs jobs]"""
import argparse, os, re
DS = ["u4k-r4k-auth11k", "u5k-r5k-auth12k", "u5k-r5k-auth19k", "u4k-r4k-auth21k", "u4k-r7k-auth20k", "u4k-r4k-auth22k", "u4k-r6k-auth28k", "u6k-r6k-auth32k"]; DEPTH8 = DS[:2]
p = argparse.ArgumentParser(); p.add_argument("--python", default="./.venv/bin/python"); p.add_argument("--device", default="mps", help="device written into the ResNet job lines (the stored results used mps)")
p.add_argument("--results", default="results"); p.add_argument("--jobs", default="jobs"); a = p.parse_args()

def job(exp, ds, seed, name, extra, gpu):
    out = f"{a.results}/{exp}/{ds}_s{seed}_{name}.json"; os.makedirs(f"{a.results}/{exp}", exist_ok=True)
    return f"env -u VIRTUAL_ENV {a.python} -I src/dlbac_revisited/run_cell.py {extra[0]} --ds {ds} --seed {seed} {extra[1]}" + (f" --device {a.device}" if gpu else " --threads 1") + f" --out {out} > {out[:-5]}.log 2>&1"  # --out MUST be the last argument: jobqueue.py only counts a process whose command line ends with '--out <file>.json'

e1 = lambda seeds, groups, gpu: [job("e1", d, s, g, ("main", f"--group {g}"), gpu) for s in seeds for d in DS for g in groups]
e3 = lambda groups, gpu: [job("e3", d, s, g, ("cold", f"--group {g}"), gpu) for s in range(3) for d in DS for g in groups]
e4 = lambda model, key, gpu: [job("e4", d, s, f"{key}_{c}", ("layout", f"--cond {c} --model {model}"), gpu) for s in range(5) for d in DEPTH8 for c in ("none", "same", "user", "fields")]
f1 = lambda seeds, groups, gpu: [job("f1", d, s, g, ("main", f"--group {g}"), gpu) for s in seeds for d in DS for g in groups]
f3 = lambda seeds, groups, gpu: [job("f3", d, s, g, ("cold", f"--group {g}"), gpu) for s in seeds for d in DS for g in groups]
g1 = lambda: [job("g1", d, s, "theirs_eq", ("main", "--group theirs_eq"), False) for s in range(5) for d in DS]
j1 = lambda: [job("j1", d, s, "theirs_onehot", ("main", "--group theirs_onehot"), False) for s in range(5) for d in DS]
n1 = lambda: [job("n1", d, 0, "mlp_probe", ("main", "--group mlp_probe"), False) for d in DS]
q1 = lambda group, subsets: [job("q1", d, s, f"{group}_{x}", ("main", f"--group {group} --eq-subset {x}"), False) for s in range(5) for d in DS for x in subsets]
h1 = lambda groups, gpu:[job("h1", "amazon1", s, g, ("main", f"--group {g}"), gpu) for s in range(5) for g in groups]
k0 = lambda groups, gpu: [job("k0", d, s, f"{g}_h{h}_{side}", ("values", f"--group {g} --h {h} --side {side}"), gpu) for s in range(3) for d in DEPTH8 for h, side in ((1, "both"), (2, "both"), (3, "both"), (2, "user"), (2, "resource")) for g in groups]
def i1(ds, seed, g, gpu):  # edited.py (not run_cell.py), same ending rule as job(); the two depth-8 datasets come first on the GPU list
    out = f"{a.results}/i1/{ds}_s{seed}_{g}.json"; os.makedirs(f"{a.results}/i1", exist_ok=True)
    return f"env -u VIRTUAL_ENV {a.python} -I src/dlbac_revisited/edited.py --ds {ds} --seed {seed} --group {g}" + (f" --device {a.device}" if gpu else " --threads 1") + f" --out {out} > {out[:-5]}.log 2>&1"
def m0(ds, k):  # run_cell.py search (no --seed: seed 0), same ending rule as job()
    out = f"{a.results}/m0/{ds}_cfg{k}.json"; os.makedirs(f"{a.results}/m0", exist_ok=True)
    return f"env -u VIRTUAL_ENV {a.python} -I src/dlbac_revisited/run_cell.py search --ds {ds} --cfg {k} --device {a.device} --out {out} > {out[:-5]}.log 2>&1"

lists = {
    "main_gpu": e1(range(3), ["resnet", "resnet_eq"], True) + e4("resnet", "resnet8", True) + e3(["resnet", "resnet_eq"], True) + e1(range(3, 5), ["resnet", "resnet_eq"], True),
    "main_cpu": e1(range(3), ["theirs", "tuned"], False) + e4("mlp", "mlp_onehot", False) + e3(["tuned"], False) + e1(range(3, 5), ["theirs", "tuned"], False),
    "followup_gpu": f1(range(3), ["resnet_eq_head"], True) + f1(range(3), ["resnet_head"], True) + f3(range(3), ["resnet_eq_head"], True) + f1(range(3, 5), ["resnet_eq_head", "resnet_head"], True),
    "followup_cpu": f1(range(3), ["svm"], False) + f3(range(3), ["svm"], False) + f1(range(3, 5), ["svm"], False),
    "followup_gpu_cold_head": f3(range(3), ["resnet_head"], True),
    "default_eq_cpu": g1(), "amazon_gpu": h1(["resnet"], True), "amazon_cpu": h1(["theirs", "tuned"], False),
    "edited_gpu": [i1(d, s, g, True) for s in range(5) for d in DEPTH8 for g in ("resnet", "resnet_head")] + [i1(d, s, g, True) for s in range(5) for d in DS[2:] for g in ("resnet", "resnet_head")],
    "edited_cpu": [i1(d, s, "gb_tuned_eq", False) for s in range(5) for d in DS], "default_onehot_cpu": j1(),
    "values_pilot_gpu": k0(["resnet", "resnet_head"], True), "values_pilot_cpu": k0(["tuned", "svm"], False),
    "resnet_search_gpu": [m0(d, k) for d in DS for k in range(12)], "resnet_tuned_gpu": [job("m1", d, s, "resnet_tuned", ("main", "--group resnet_tuned"), True) for s in range(5) for d in DS], "mlp_probe_cpu": n1(),
    "exposure_gpu": [job("o1", "u4k-r6k-auth28k", s, "resnet_all", ("main", "--group resnet --expose-all"), True) for s in range(3)] + [job("o2", d, 0, "resnet_all", ("main", "--group resnet --expose-all"), True) for d in ("u5k-r5k-auth19k", "u4k-r7k-auth20k", "u4k-r4k-auth21k", "u4k-r4k-auth22k", "u6k-r6k-auth32k")] + [job("o3", d, 0, "resnet_linhead", ("main", "--group resnet_linhead"), True) for d in DS],
    "exposure_cpu": [job("p1", d, s, "theirs_all", ("main", "--group theirs --expose-all"), False) for s in range(5) for d in ("u5k-r5k-auth19k", "u4k-r7k-auth20k", "u4k-r4k-auth21k", "u4k-r4k-auth22k", "u4k-r6k-auth28k", "u6k-r6k-auth32k")],
    "eqsubset_cpu": q1("theirs_eq", ("same", "other")) + q1("tuned", ("same", "other")) + q1("svm", ("same",))}
expected = {"main_gpu": 168, "main_cpu": 144, "followup_gpu": 104, "followup_cpu": 64, "followup_gpu_cold_head": 24, "default_eq_cpu": 40, "amazon_gpu": 5, "amazon_cpu": 10, "edited_gpu": 80, "edited_cpu": 40, "default_onehot_cpu": 40, "values_pilot_gpu": 60, "values_pilot_cpu": 60, "resnet_search_gpu": 96, "resnet_tuned_gpu": 40, "mlp_probe_cpu": 8, "exposure_gpu": 16, "exposure_cpu": 30, "eqsubset_cpu": 200}
os.makedirs(a.jobs, exist_ok=True)
for name, L in lists.items():
    assert all(re.search(r" --out \S+\.json > \S+\.log 2>&1$", c) for c in L), "--out must be the last python argument (jobqueue.py live() relies on it)"
    assert len(set(L)) == len(L) == expected[name], (name, len(L), len(set(L)))
    open(f"{a.jobs}/{name}.txt", "w").write("\n".join(L) + "\n"); print(f"{a.jobs}/{name}.txt: {len(L)} jobs")
