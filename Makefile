# Everything is run from the repository root. Levels: L0 = make report, L1 = make smoke e2 test, L2/L3 = see README.md.
PY = env -u VIRTUAL_ENV ./.venv/bin/python -I
DS = u4k-r4k-auth11k
SMOKE = results/_smoke

.PHONY: setup report e2 smoke test joblists paper

setup:  ## virtual environment + pinned packages (h5py only for e2); the authors repository must be checked out: git submodule update --init
	python3.12 -m venv .venv && env -u VIRTUAL_ENV ./.venv/bin/python -m pip install -r requirements-port.txt

report:  ## L0: every report, table and number in the paper from the stored results (about 10 s, CPU only; needs the submodule for the overlap and label-structure statistics)
	$(PY) src/dlbac_revisited/analyze.py --exp all
	$(PY) scripts/make_tables.py
	$(PY) scripts/entity_overlap.py
	$(PY) scripts/label_structure.py
	$(PY) scripts/edited_report.py

e2:  ## port check: our PyTorch network with the authors shipped 11k weights must give their confusion counts 4746,87,50,3885
	mkdir -p $(SMOKE) && $(PY) src/dlbac_revisited/port_check.py --weights external/DlbacAlpha/neural_network_training/results/dlbac_alpha.hdf5 --dataset $(DS) --depth 8 --expect 4746,87,50,3885 --out $(SMOKE)/e2.json

smoke:  ## every model group (and the three edited-request groups) once on a tiny slice of the smallest dataset: checks that the code runs, not the results
	mkdir -p $(SMOKE) && for g in resnet resnet_eq resnet_head resnet_eq_head resnet_linhead theirs theirs_onehot tuned svm mlp_probe; do $(PY) src/dlbac_revisited/run_cell.py main --ds $(DS) --seed 0 --group $$g --tiny --out $(SMOKE)/$$g.json || exit 1; done
	$(PY) src/dlbac_revisited/run_cell.py cold --ds $(DS) --seed 0 --group tuned --tiny --out $(SMOKE)/cold_tuned.json
	$(PY) src/dlbac_revisited/run_cell.py values --ds $(DS) --seed 0 --group tuned --h 2 --side both --tiny --out $(SMOKE)/values_tuned.json
	$(PY) src/dlbac_revisited/run_cell.py main --ds $(DS) --seed 0 --group theirs_eq --tiny --out $(SMOKE)/theirs_eq.json
	for g in theirs_eq tuned svm; do for s in same other; do $(PY) src/dlbac_revisited/run_cell.py main --ds $(DS) --seed 0 --group $$g --eq-subset $$s --tiny --out $(SMOKE)/$${g}_$$s.json || exit 1; done; done
	$(PY) src/dlbac_revisited/run_cell.py main --ds u4k-r6k-auth28k --seed 0 --group resnet --expose-all --tiny --out $(SMOKE)/expose_all_28k.json
	$(PY) src/dlbac_revisited/run_cell.py main --ds u4k-r6k-auth28k --seed 0 --group theirs --expose-all --tiny --out $(SMOKE)/expose_all_28k_theirs.json
	for g in resnet theirs tuned; do $(PY) src/dlbac_revisited/run_cell.py main --ds amazon1 --seed 0 --group $$g --tiny --out $(SMOKE)/amazon1_$$g.json || exit 1; done
	for g in resnet resnet_head gb_tuned_eq; do $(PY) src/dlbac_revisited/edited.py --ds $(DS) --seed 0 --group $$g --tiny --out $(SMOKE)/edited_$$g.json || exit 1; done
	for k in 0 1; do $(PY) src/dlbac_revisited/run_cell.py search --ds $(DS) --cfg $$k --tiny --out $(SMOKE)/$(DS)_cfg$$k.json || exit 1; done
	$(PY) src/dlbac_revisited/run_cell.py main --ds $(DS) --seed 0 --group resnet_tuned --tiny --search $(SMOKE) --out $(SMOKE)/resnet_tuned.json

test:  ## self-checks of the analysis, of the edited-request tests, of the value hold-out, of the linear head, --expose-all and --eq-subset (the column checks need DLBAC_DATA), of the false-grant threshold and of the job queue; the pre-fix queue must fail the last one
	$(PY) tests/test_analyze.py
	$(PY) tests/test_edited.py
	$(PY) tests/test_values.py
	$(PY) tests/test_exposure.py
	$(PY) tests/test_false_grants.py
	$(PY) tests/test_jobqueue.py
	! $(PY) tests/test_jobqueue.py tests/fixtures/cpu_queue_prefix.py

joblists:  ## rewrite jobs/*.txt (one shell command per cell; the full run is these lines, see README.md)
	$(PY) src/dlbac_revisited/joblists.py

paper:  ## paper/main.pdf (needs tectonic or any LaTeX with pgfplots)
	cd paper && tectonic main.tex
