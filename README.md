# dlbac_revisited

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25514867.svg)](https://doi.org/10.5281/zenodo.25514867)

Code, stored results and paper source for *Revisiting Deep Learning Based Access Control: Baseline Strength, Relational Features and Generalisation*. It re-examines Nobi, Krishnan, Huang, Shakarami and Sandhu, "Toward Deep Learning Based Access Control" (CODASPY 2022, arXiv:2203.15124) on the authors' own eight synthetic datasets, protocol and metrics (throughout, *the authors* are the authors of DLBAC), and asks whether the ResNet's advantage there reflects the architecture, the baseline configuration, or the structure of the benchmark's labels.

## Get it

```bash
git clone --recurse-submodules https://github.com/arnav13081994/dlbac_revisited.git
cd dlbac_revisited
make setup          # Python 3.12 virtual environment with the pinned packages (.venv)
```

The authors' repository (data, released code, shipped weights) comes in as the git submodule `external/DlbacAlpha`, pinned to the commit the results were produced with. None of its files are copied here, and the copy we used carries no licence file. One part of their data is redistributed outside git: the score arrays in the GitHub release `stored-arrays-v1` hold the labels from their datasets for the rows each run was tested on (`Y`), so that a metric can be recomputed from an array alone. Our own files are released under the MIT licence (`LICENSE`), which covers only them and not those labels.

## What you can reproduce

| Level | Command | What it does | Cost |
| --- | --- | --- | --- |
| L0 | `make report` | Rebuilds every report, table and number in the paper from the stored result files in `results/`. | seconds, CPU |
| L0 cache | `DLBAC_STORED=<folder with e1 f1 g1> python -I scripts/false_grants.py` | Rewrites `paper/generated/false_grants.csv`, which `make report` reads instead of the per-decision arrays; needs the stored `.npz` arrays (GitHub release `stored-arrays-v1`). | seconds, CPU |
| L1 | `make test smoke e2` | Self-checks of the analysis and the job queue; every model group once on a tiny slice; the port check (our PyTorch ResNet with the authors' shipped weights must give their confusion counts 4746, 87, 50, 3885). | about a minute, CPU |
| L2 | one line of `jobs/*.txt` | One cell of the experiment, for example `u4k-r4k-auth11k`, seed 0. | about 6 minutes for the ResNet cell when run alone (the stored runs, several at a time, recorded about 16 minutes); the tuned classical models took about 80 minutes recorded |
| L3 | all of `jobs/*.txt` | The full experiments: 1229 result cells. | hundreds of hours of job time in total (the stored runs ran several jobs at a time) |

`jobs/*.txt` hold one shell command per cell; `src/dlbac_revisited/jobqueue.py` runs such a list with at most N load units at once (`python -I src/dlbac_revisited/jobqueue.py jobs/main_cpu.txt 4`; it skips cells whose result file exists, so it can be stopped and restarted). `make joblists` rewrites them, for example with `--device cuda` or `--device cpu`.

The stored results used the PyTorch `mps` backend for the ResNets. Other devices have not been used for the full runs. Re-running one stored cell (`u4k-r4k-auth11k`, seed 0, `resnet`) on the same backend gave identical predictions and probabilities (largest difference 0.0); other cells and other devices were not compared. The small result arrays (`results/**/*.npz`) are not in git; they are not needed by `make report`.

## Layout

```
paper/                 LaTeX source; paper/generated/ is written by `make report` (tables, numbers.tex, csv behind the figure)
docs/                  analysis_plan.md (plan fixed before the runs), plan_edited_requests.md (protocol of results/i1), plan_followups.md (protocol of results/j1, the value hold-out, the ResNet search and the MLP probe results/n1), claims_audit.md (statements examined), gotchas.md
src/dlbac_revisited/   dlbac.py (data, one-hot grid, ResNet), run_cell.py (one result cell), analyze.py (reports),
                       edited.py (edited-request tests), port_check.py, joblists.py, jobqueue.py
scripts/               make_tables.py, entity_overlap.py, edited_report.py, label_structure.py, check_quotes.py
tests/                 test_analyze.py, test_edited.py, test_values.py, test_jobqueue.py, fixtures/ (the pre-fix queue the test must reject)
results/               e1 e3 e4 f1 f3 g1 h1 i1 j1 k0 m0 m1 (one json per cell), REPORT_e1..e6.txt, REPORT_i1.txt, e2_port_results*.json, ENVIRONMENT.txt
jobs/                  the job lists
data/paper_targets.json  F1 values read off the DLBAC paper's figures (about +-0.015), used for the reproduction table
external/DlbacAlpha    the authors' repository (git submodule)
```

Experiment folders in `results/`: `e1` the authors' split (seeds 0-4); `e3` entity hold-out splits (split seeds 0-2); `e4` column-order check (stored, not discussed in the paper); `f1` and `f3` the ResNet with a hidden layer in its output head and the tuned SVM, on the authors' split and on the hold-out splits; `g1` the paper's default baselines with the 64 equality indicators appended (40 cells); `h1` the authors' real-world `amazon1` data as a control without equality structure (15 cells); `i1` the edited-request tests (120 cells: three models, five seeds, eight datasets; `jobs/edited_*.txt`, report `results/REPORT_i1.txt`; stored, not discussed in the paper); `j1` the paper's default MLP and SVM on one-hot input, untuned, without and with the indicators (group `theirs_onehot`, 40 cells, `jobs/default_onehot_cpu.txt`; protocol `docs/plan_followups.md`); `k0` the pilot of the attribute-value hold-out (120 cells on `u4k-r4k-auth11k` and `u5k-r5k-auth12k`, `jobs/values_pilot_*.txt`), which was stopped after its pilot (stored, not discussed in the paper; see the note at the end of `docs/plan_followups.md`); `m0` and `m1` experiment C, the ResNet with a 12-configuration search (96 `search` cells scored on 20% of the training rows, then 40 `resnet_tuned` refits on the authors' split; `jobs/resnet_search_gpu.txt`, `jobs/resnet_tuned_gpu.txt`; protocol `docs/plan_followups.md`); `n1` the MLP probe (group `mlp_probe`: 12 width and epoch settings of a Keras-default MLP on each of the eight datasets, seed 0, CPU, 8 cells; `jobs/mlp_probe_cpu.txt`; protocol `docs/plan_followups.md`). `o1`, `o2` and `o3` the follow-up of 11 December 2026 (16 cells: `o1` 28k with all metadata exposed, flag `--expose-all`, seeds 0-2; `o2` the five other datasets with hidden metadata exposed, seed 0; `o3` the linear control of the hidden layer, group `resnet_linhead`, all eight datasets, seed 0; `jobs/exposure_gpu.txt`; protocol `docs/plan_followups.md`). `p1` the evening follow-up of 11 December 2026: the paper's default baselines (group `theirs`) with all metadata exposed (flag `--expose-all`, which now also works for this group), the six datasets with hidden metadata, seeds 0-4, CPU (30 cells; `jobs/exposure_cpu.txt`; protocol `docs/plan_followups.md`). `q1` the follow-up of 12 December 2026, post hoc: which of the 64 equality indicators carry the gain (flag `--eq-subset same|other`: only the pairs that compare one attribute on both sides, or all the others), the default and tuned classical models on all eight datasets, seeds 0-4, the tuned SVM with `same` only, CPU (200 cells; `jobs/eqsubset_cpu.txt`; protocol `docs/plan_followups.md`). The experiment definitions are in `docs/analysis_plan.md`, `docs/plan_edited_requests.md` and `docs/plan_followups.md`.

## Using an LLM assistant

`CLAUDE.md` is written for that: it gives the commands, the expected outputs, what not to touch and how to read the reports.

## Citing

The paper is published on Zenodo: Arnav Choudhury, *Revisiting Deep Learning Based Access Control: Baseline Strength, Relational Features and Generalisation*, 2026, DOI [10.5281/zenodo.25514867](https://doi.org/10.5281/zenodo.25514867). That DOI is the version of 22 December 2026; the git tag `paper-v1` marks the code and results it was built from. [10.5281/zenodo.25514866](https://doi.org/10.5281/zenodo.25514866) always resolves to the latest version. See also `CITATION.cff`.
