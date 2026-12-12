# Plan for two follow-up experiments (fixed before the runs)

Written on 8 December 2026, after the paper's other experiments. When this file was committed, none of the code for these two experiments existed, and no model had been trained or scored for them. This file is separate from `analysis_plan.md` and `plan_edited_requests.md`, which are not changed.

Both experiments answer questions that a reader of the draft asked.

- **Experiment A** asks how much of the gap between the ResNet and the paper's default MLP and SVM is the input encoding alone.
- **Experiment B** holds attribute values out of training, where the paper so far holds out user and resource ids.

Experiment A is fixed in full here. Experiment B is fixed as far as it can be before a pilot. Its open points are listed, and an amendment to this file will fix them before any model is run on the six larger datasets.

## Experiment A: the default baselines with one-hot input

### Question

In the paper, the default MLP and SVM take integer codes, and the tuned MLP and SVM take one-hot input and a search over 12 configurations. Two things change together. How much of the gain is the encoding alone?

A reader also asked for a comparison in which no model is tuned. The published comparison is one, but its inputs differ: the ResNet reads a one-hot grid and, as far as we can reconstruct, the default MLP and SVM read integer codes. This experiment gives every model the same one-hot input and tunes none.

### Models and cells

One new group, `theirs_onehot`, on the authors' split, eight datasets, seeds 0 to 4: 40 cells of four models each.

| Model | What it is |
|---|---|
| `mlp_onehot_theirs` | scikit-learn `MLPClassifier`, four hidden layers of 128 units, every other setting at the library default, on the flattened one-hot grid |
| `svm_onehot_theirs` | scikit-learn `SVC` at the library defaults, one model per operation, on the one-hot grid |
| `mlp_onehot_theirs_eq`, `svm_onehot_theirs_eq` | the same two with the 64 equality indicators appended |

The one-hot inputs are not standardised, because every input is 0 or 1. The random forest is not run again: it takes integer codes in the default and in the tuned configuration, so its encoding does not change.

The ResNet and all other models are the stored ones. Nothing else is retrained.

### What was known when this was written

- **Two datasets are already seen for the MLP.** The stored column-order runs (`results/e4`, condition `none`) used this MLP on one-hot input for 11k and 12k. Its F1 is 0.9860 and 0.9971, against 0.9818 and 0.9882 for the depth-8 ResNet. The new cells for these two datasets must reproduce those values exactly.
- **The tuned MLP's search contains this configuration.** One of its 12 configurations is four layers of 128 with the library's default activation and penalty. The stored cells hold its validation F1 for every dataset. We have not looked at those values.
- **Means over the eight datasets, from the paper:** ResNet 0.9398; default MLP 0.8283 and default SVM 0.7729 on integer codes; tuned MLP 0.9380 and tuned SVM 0.9338 on one-hot input.
- The default `SVC` on one-hot input has not been run on any dataset.

### Measures and rules

For each of the two models without indicators we compute the ResNet's lead: the ResNet's F1 minus the model's F1, as the mean over the eight datasets, each dataset's value being the mean over five seeds. The test is the paper's: a paired *t*-test over the eight datasets, two-sided, not adjusted.

- **Rule A1, per model.** *The encoding alone removes the lead* if the lead is below 0.01 (the paper's margin) and either is negative or has *p* ≥ 0.05. Otherwise *tuning matters as well*.
- **Reported without a rule:** the share of the gain from the default to the tuned model that the encoding alone gives, which is (one-hot default minus integer default) divided by (tuned minus integer default); and the same comparisons for the two models with indicators.

Every result is reported, whichever way it falls.

### What follows from the result

The paper compares tuned baselines with a ResNet that is not tuned. Whether the ResNet is also given a 12-configuration search is the author's decision after these results. The suggestion recorded here beforehand: run it if *tuning matters as well* for either model, because the paper's first result then rests on the search.

### Cost

Forty cells on the CPU. No GPU.

## Experiment B: attribute values held out of training

### Question

The original paper says that a model with a higher F1 "can make more accurate access control decisions on users and resources with attributes not explicitly seen during the mining (or training) process" (its Section 5.1). Our hold-out removes ids: a held-out user can still share every attribute value with training users. What happens when a value itself is absent from training?

### What was known when this was written

All of this is from the data files alone. No model has been trained or scored on any split of this kind.

- **The authors' split holds no unseen value.** In each of the eight datasets, every value of every visible field in the test file also occurs in that field in the training file (0 of 2,192 test tuples for 11k, up to 0 of 6,511 for 32k).
- **Values are few.** A dataset has 50 to 68 distinct value codes in its 16 visible fields, and a field has 6 to 18.
- **Holding out codes shrinks the training set quickly.** With one random code held out, 76% to 81% of the tuples hold none of it on average over 200 draws; with two, 57% to 67%; with three, 40% to 53%. Single draws range from 9% to 99%.

### Definitions

- A **value** is a code in one of the 16 fields that the released code shows a model (user fields 0 to 7 and the last 8 resource fields). The codes are one shared vocabulary, so a held-out code is held out in every visible field.
- A **draw** picks *h* codes at random from the codes that occur in at least one visible user field and in at least one visible resource field. The authors' train and test files are pooled first, as in the id hold-out.
- **Design 1, one training set.** Train on the tuples that hold no held-out code in any visible field, less a random 15% of them as a warm test set. The other tuples form three test sets: the held-out code is on the user side only, on the resource side only, or on both sides.
- **Design 2, one-sided hold-outs.** Two further training sets. In the first, only tuples with a held-out code on the user side are removed, so training still shows the code on the resource side. The second mirrors it. Each is tested on the tuples it removed.

### Fixed now

- Three split seeds, which are also the model seeds.
- The ten models of the paper's id hold-out table: the authors' ResNet, the ResNet with a hidden layer, and tuned RF, GB, MLP and SVM, each classical family without and with the 64 indicators.
- Each tuned model searches its 12 configurations on a validation split of the training rows only, so the search never sees a held-out value.
- The one-hot grid keeps its full width, so a held-out code has a column that is zero in every training row.
- F1 at threshold 0.5 over the four operations, as everywhere in the paper. A dataset's value is the mean over the three seeds.
- A test set counts for a cell only if it has at least 50 tuples and both label values, the rule of the id hold-out.

### The pilot

The pilot runs on 11k and 12k only, with depth-8 networks. These two datasets are then reported as explored. It tries *h* = 1, 2 and 3 under design 1, and design 2 at one *h*.

The pilot may settle only these points:

1. *h*.
2. Whether the full run uses design 1 alone or both designs.
3. The rule that redraws the codes when too few tuples are left for training or for a test set, and its thresholds.

An amendment to this file will state the choices, and the pilot's numbers, before any model is trained or scored on 19k, 21k, 20k, 22k, 28k or 32k. The six larger datasets decide every rule.

### Decision rules (draft; the amendment fixes them)

All on the six larger datasets, on the test set in which the held-out code is on both sides. Tests are paired *t*-tests over the six datasets, two-sided, not adjusted.

- **Rule B1.** The authors' ResNet *has an advantage on unseen values* if its F1 is above that of each of the four tuned models without indicators on at least 5 of the 6 datasets, with *p* < 0.05 for each. It *has none* if it is not above at least two of the four on at least 5 of 6. Otherwise the result is *mixed*.
- **Rule B2.** The equality-aware models *keep their lead* if each of the four tuned models with indicators is above the authors' ResNet on at least 5 of the 6 datasets, with *p* < 0.05 for each.
- The hidden-layer ResNet and the two one-sided test sets are reported with the same comparisons and without a rule.

Every result is reported, whichever way it falls. That includes a result in which the ResNet is ahead.

### What we expect

Stated before any run, so that the result can be held against it.

- Models with the indicators lose least, because an indicator is computed from the two values and needs no value to have been seen.
- The one-hot MLP and SVM without indicators lose most, because the weights of an unseen column are never trained.
- A convolution applies the same weights to every column. The ResNet may therefore carry what it learned about equal values over to an unseen value. Whether that puts it ahead of the models without indicators is the open question of this experiment.

### Limits known in advance

- A rule of the benchmark that names a specific value cannot be learned for a value that no training tuple holds. Every model will score lower on these test sets, so models are compared within a test set, not across them.
- A code may mean different things in different fields. We hold it out in all of them.
- On the six larger datasets a model sees 8 of the 10 to 13 attributes per side. A held-out code can still occur in a hidden attribute of a training tuple, where no model sees it.
- The training sets are smaller than in the other experiments. Their sizes are reported.
- With six datasets the tests have little power.
- Bui and Panda also hold attribute values out of training, with word embeddings of the values and other data. We do not repeat their setup.

### Cost

The pilot uses depth-8 networks of about five minutes each. A full run under design 1 has 36 depth-56 networks (two networks, six datasets, three seeds) at about an hour each when several run together, and the classical searches on the CPU. Design 2 adds two training sets per seed and so roughly triples the networks.

## Addition of 8 December 2026. Experiment C: the ResNet with a 12-configuration search

This section was added after the results of Experiment A were read. It is post hoc in motivation, because it responds to a result. When it was committed, no model had been trained or scored for it.

### Why

The paper compares baselines that were given a search over 12 configurations with a ResNet that was given none. Experiment A found that for the SVM *tuning matters as well*: with one-hot input and no search, the ResNet's lead over the default SVM is 0.0140 (*p* = 0.034), and it is the search that closes it. By the suggestion recorded above, and by the author's decision of 8 December 2026, the ResNet now gets the same budget.

### The search

The network is the authors' ResNet with its linear output layer. It has no hidden layer in the head and no indicators.

| Setting | Values |
|---|---|
| Depth | 8, 20, 56 |
| Initial learning rate | 0.001, 0.0003 |
| L2 penalty on the convolution kernels | 0.0001, 0.001 |

That is 3 × 2 × 2 = 12 configurations. Everything else is the released recipe: Adam, batches of 16, and the epochs and step schedule that the released code attaches to a depth (depth 8: 60 epochs, the rate divided by ten after epochs 20 and 40; any greater depth: 30 epochs, divided by ten after epochs 10 and 20). The authors' own configuration is one of the twelve for every dataset: depth 8 for 11k and 12k, depth 56 for the other six, rate 0.001, penalty 0.0001.

- **Selection.** Once per dataset, with seed 0. The validation rows are a random 20% of the training file, drawn by the rule the baselines' search uses. Each configuration is trained on the other 80% and scored by pooled F1 at threshold 0.5 on the validation rows. The highest score wins; a tie goes to the configuration that comes first in the order depth, rate, penalty. The test file is not used.
- **Refit.** The chosen configuration is trained on the whole training file with seeds 0 to 4 and evaluated on the authors' test file. The model is called `resnet_tuned`.
- **One difference from the baselines.** Their search is repeated for each of the five seeds. The ResNet's is done once per dataset, because one fit costs far more. The budget is 12 configurations for both.

Cells: 96 search fits and 40 refits.

### What was known when this was written

- The authors' recipe gives a mean F1 of 0.9398 on the authors' split. That is a test score of one of the twelve configurations per dataset. It plays no part in the selection.
- One hidden layer in the output head raises that by 0.0101. So the network as released is not at its best.
- As far as the project's log shows, the ResNet has been trained on these data only at the authors' depths, rate and penalty. No run with depth 20, rate 0.0003 or penalty 0.001 exists.
- The tuned models without indicators score 0.9380 (MLP), 0.9364 (GB), 0.9338 (SVM) and 0.9196 (RF); with indicators 0.9475 (MLP), 0.9545 (GB), 0.9541 (SVM) and 0.9489 (RF).

### Rules

All on the authors' split, on the mean over the eight datasets of the five-seed means, with the paper's paired *t*-test over the datasets (two-sided, not adjusted).

- **Rule C1.** The paper states that the ResNet is not significantly different from the tuned MLP, SVM and GB. The statement *holds under equal tuning* if the tuned ResNet's lead over each of the three has *p* ≥ 0.05. If any lead has *p* < 0.05, the statement is replaced by what this comparison shows.
- **Rule C2.** The paper states that every tuned family with indicators is above the ResNet. The statement *holds under equal tuning* if each of the four is above the tuned ResNet with *p* < 0.05. Otherwise it is restated with the tuned ResNet as the reference.
- **Reported without a rule:** the tuned ResNet against the authors' ResNet, against the hidden-layer ResNet and against the tuned RF; the chosen configuration of every dataset; and all twelve validation scores.

Every result is reported, whichever way it falls.

### What we expect

The tuned ResNet scores above the authors' recipe, and above the tuned models without indicators. Whether it reaches the models with indicators is open.

### Limits known in advance

- Only the authors' split. The id hold-out and the value hold-out are not repeated with the tuned ResNet.
- One selection seed per dataset.
- The check of our port against the authors' weights covers depth 8 only.
- The selection can pick a configuration that scores lower on the test file than the authors' own.

### Cost

Thirty-two fits at each of the three depths for the search, on 80% of the training rows, and 40 refits. About half a day to a day when six run together.

## Note of 8 December 2026. Experiment B was stopped after its pilot

The pilot of Experiment B was run as described above: 11k and 12k, three seeds, one, two and three held-out codes under design 1, and design 2 with two codes. Its 120 cells are in `results/k0`.

After the pilot the author decided not to continue. No model was trained or scored on 19k, 21k, 20k, 22k, 28k or 32k for this experiment, no rule was fixed or evaluated, and the paper does not report it.

Two things came up in the review that led to this decision.

- **Scope.** The paper asks where the published advantage on the authors' split comes from. That split holds no unseen value, so this experiment cannot bear on it.
- **The definition.** This file defines a value as a code that is held out in every visible field. The codes are reused across attributes, so that is not a value of one attribute: one held-out code touches 21% to 30% of all tuples. The experiment would have needed a new definition and a new pilot.

The pilot's numbers are recorded here so that the stopped experiment is not left unreported. They are F1 values, the mean of 11k and 12k over three seeds, with two held-out codes. "Without" and "with" are the best of the four tuned classical models without and with the indicators.

| Test set | ResNet | ResNet, hidden layer | Without | With |
|---|---|---|---|---|
| Code unseen in training, on both sides of the request | 0.917 | 0.934 | 0.941 | 0.989 |
| Code unseen in training, on the user side only | 0.954 | 0.970 | 0.962 | 0.993 |
| Code unseen in training, on the resource side only | 0.951 | 0.971 | 0.946 | 0.995 |
| Design 2: unseen on the user side, seen on the resource side | 0.936 | 0.954 | 0.930 | 0.986 |
| Design 2: unseen on the resource side, seen on the user side | 0.945 | 0.958 | 0.926 | 0.992 |

One expectation stated above was not borne out. The one-hot MLP and SVM without indicators did not lose most; the tree models on integer codes did. These are two explored datasets with a spread of 0.01 to 0.07 between seeds, and no conclusion is drawn from them.

## Addition of 9 December 2026. A probe: which settings reproduce the published MLP?

This is not a comparison of models. It asks why one of our reproduced baselines does not match its published figure. It was written before the probe was coded or run.

### Why

Our default MLP (scikit-learn, four hidden layers of 128 units, integer codes) scores above the published MLP on 7 of the 8 datasets, by 0.040 F1 on average. Our RF and SVM are within 0.003 of their published values, so the split and the metric are not the cause. The original paper says only that its MLP has four hidden layers and is written in Keras, and its release holds no code for the baselines.

### The probe

A four-layer MLP that follows the Keras defaults: Glorot-uniform weights, zero biases, ReLU in the hidden layers, sigmoid outputs and binary cross-entropy. It reads the integer codes, as our default MLP does, and trains with Adam at 0.001 in batches of 16, as the authors' ResNet script does. Twelve settings: width 16, 32, 64 or 128, and 10, 30 or 60 epochs. Eight datasets, the authors' split, seed 0, on the CPU.

### Rule

A setting *reproduces the published MLP* if its F1 is within 0.03 of the published value, the tolerance of the paper's reproduction table, on at least 7 of the 8 datasets. For every setting we report the number of datasets within the tolerance and the mean absolute difference. If no setting meets the rule, the paper says that the published MLP could not be reproduced with these settings.

### What it can and cannot show

It can show that a narrower or more briefly trained network gives the published values. It cannot show that the authors used that setting. Not varied: input scaling, batch size, learning rate, early stopping and the seed. The published values are read off charts, with a resolution of about 0.015.

### Cost

Thirty-two training runs of a small network on the CPU: one per width and dataset, scored after 10, 30 and 60 epochs.

## Addition of 11 December 2026. Hidden metadata exposed, and a linear control for the hidden layer

Three small experiments follow a review of the paper. They are about two open points: why our ResNet is far below the published value on 28k, and what the hidden layer of Experiment E5 adds. This note was written before any code or run of these experiments.

### Why

On the six datasets with more than 8 metadata fields per side, the released code hides some of the fields from the network (`docs/gotchas.md`, item 1). We follow the code. On 28k our ResNet reaches F1 0.882 (five seeds, E1), while the published value is 0.957. The DLBAC paper says that every algorithm gets worse as more metadata are hidden, except on 28k (Sec. 5.2.1). An earlier diagnostic outside this repository found F1 0.959 on 28k with all 13 metadata exposed at depth 56. No stored result here backs it. We also do not know whether the same holds on the other five datasets, where our ResNet differs from the published value by up to 1.5 points.

The hidden layer of E5 raised F1 by 0.0101 over the authors' network. It adds depth, parameters and a non-linearity at once. A linear control separates the non-linearity from the extra depth and parameters.

### The runs

All runs use the authors' own train and test files, the released recipe (depth 8 on 11k and 12k, depth 56 otherwise) and the GPU.

- **D, 28k with all metadata.** Group `resnet`, all 13 metadata fields per side visible (`--expose-all`), depth 56, seeds 0, 1 and 2. Results in `results/o1`.
- **E, the other five datasets with hidden metadata.** The same on 19k, 20k, 21k, 22k and 32k, seed 0. Results in `results/o2`.
- **F, linear control.** The output layer is Linear(64, 128) followed by Linear(128, 4), without a ReLU (group `resnet_linhead`). Everything else as the authors' ResNet, with the released-code columns. All eight datasets, seed 0. Results in `results/o3`. If the rule below gives no verdict, seeds 1 and 2 are added for all eight datasets.

### Rules, fixed before the runs

- **D.** The published 28k ResNet (F1 0.957) is reproduced by an exposed network if the mean F1 over seeds 0 to 2 is within 0.01 of 0.957. If not, exposure alone does not reproduce it, and the paper says so. We also report the change from the stored five-seed mean with hidden metadata (0.882).
- **E.** For each dataset, the published ResNet is consistent with a network that saw all metadata if the exposed F1 is within 0.01 of the published value (19k 0.953, 20k 0.915, 21k 0.968, 22k 0.897, 32k 0.970). If the exposed F1 is more than 0.01 above it, the published network did not see all metadata on that dataset. If it is more than 0.01 below it, exposure does not explain the dataset. We also report the gain over the stored E1 value of the same seed. Our expectation, written before the run: gains below one point on 19k and 32k, and gains of two to four points on 21k and 22k that put the exposed network above the published value.
- **F.** Let g be the mean over the eight datasets of the F1 of the E5 hidden layer (`resnet_head`) minus the F1 of the linear control, and l the mean of the linear control minus the authors' ResNet, all at the same seed. If l < 0.005 and g >= 0.005, the gain of the hidden layer is due to its non-linearity. If l >= 0.005 and g < 0.005, extra parameters or depth explain it. In every other case the result is open and seeds 1 and 2 are added. If the three-seed means still give no verdict, the paper calls the control inconclusive.

### What it can and cannot show

D and E can show whether the published ResNets are consistent with networks that saw all metadata. They cannot show what the authors did. F separates the non-linearity from extra parameters and depth in the output layer only. The seed spread of the ResNet is about 0.001 F1 (E1), so one seed is enough for differences of 0.005 or more.

### Cost

Sixteen GPU fits (3 + 5 + 8), at most six at a time. An estimate from the stored timings is about four hours. Extra seeds for F would add sixteen fits.

## Addition of 11 December 2026 (evening). The default baselines with all metadata exposed

One experiment follows a second review of the paper. This note was written before any code or run of it.

### Why

On the six datasets with more than 8 metadata fields per side, the released code shows the network only 8 of them, and our default RF, SVM and MLP read the same columns. With those columns they reproduce the published baselines closely (the RF to within about 0.003). In Experiments D and E (11 December) the ResNet with all metadata reproduced the published value on 28k and came within 0.01 of it on 19k, 21k and 32k. So the published ResNet may have seen more columns than the published baselines did. If the baselines also see all columns, part of the published gap between the ResNet and a baseline would disappear. The published gap between the ResNet and the random forest on 28k is 9.5 points.

### The runs

**G, default baselines with all metadata.** The paper's default baselines (group `theirs`: RF, SVM and MLP on integer codes, library defaults, as in E1) with every metadata field of both sides visible (`--expose-all`), on 19k, 20k, 21k, 22k, 28k and 32k, seeds 0 to 4, on the CPU. Results in `results/p1`. Thirty cells.

### Rules, fixed before the runs

For each dataset and baseline, the gain is the mean F1 over the five seeds with all metadata minus the stored E1 mean with the released columns.

- **G1.** The extra columns matter to a baseline on a dataset if its gain is at least 0.005.
- **G2.** The published gap between the ResNet and the random forest on 28k (9.5 points) is partly a column effect if the RF gain on 28k is at least 0.02. The paper then reports that gain in points and as a share of the published gap.
- Our expectation, written before the run: RF gains of 3 to 5 points on 28k, about 1 to 2 points on 21k and 22k, and under 0.5 points on 19k, 20k and 32k. We have no expectation for the SVM and the MLP.

### What it can and cannot show

It shows how much the default baselines gain from the extra columns. It cannot show what the authors gave their baselines or their ResNet.

### Cost

Thirty CPU jobs, eight at a time. An estimate is about one hour; the stored cells of these baselines do not record timings.

## Addition of 11 December 2026 (night). The false-grant table is post hoc

The table of wrong grants at 95% and 99% of the correct grants (`scripts/false_grants.py`, paper Table 8) was added after the results of Experiments A to F were known. It was not part of the protocol. It uses only the stored score arrays. The two thresholds are cross-fitted: each is chosen on one half of the test set and applied to the other half. No rule decides its outcome, and the paper reports it as an observation. The SVM models are left out because their scores are hard labels.

## Addition of 12 December 2026. Which equality indicators carry the gain

This note was written before any code or run of the experiment below. It is post hoc. A reviewer had already run the default random forest with only some of the 64 indicators and reported the result. The author then repeated that check in memory, on 3 seeds, before writing this note. No file from either check is stored or cited. So nothing here is a prediction for the default random forest.

### Why

The 64 indicators compare every visible user field with every visible resource field. The released code shows both sides of only some attributes: all 8 on 11k and 12k, and 3 to 6 on the other six datasets. The rule in the authors' example compares the same attribute on both sides (department = department). The paper says that classical models with the indicators draw level with the ResNet or pass it. A reader needs to know whether this rests on the same-attribute pairs.

### The runs

**H, two subsets of the 64 indicators**, on all eight datasets, seeds 0 to 4, on the released columns, on the CPU.

- **same:** the pairs that compare one attribute on both sides (the user field of attribute a with the resource field of attribute a, for every attribute a that is visible on both sides).
- **other:** all the remaining pairs.

Models, each with the configuration or the search of the stored runs:

- default RF, SVM and MLP (group `theirs`), subsets same and other;
- tuned RF, gradient boosting and MLP (group `tuned`: the same grids and the same 20% validation split), subsets same and other;
- tuned SVM (group `svm`: the same grid), subset same only.

Results in `results/q1`.

### How the results are read

For each model, the gain of a subset is the mean F1 over the eight datasets with that subset, minus the mean without indicators. It is set against the gain from all 64. Each model with the subset same is compared with the authors' ResNet by the paper's tests (paired t-test over the eight dataset means, and the equivalence test with a margin of 0.01). There is no decision rule: the paper reports the numbers whatever they show. If a tuned model with only the same-attribute pairs does not stand to the ResNet as the paper says it does with all 64, the paper says so.

### Cost

By the stored run times, about 13 hours with eight jobs at a time, most of it in the tuned SVM.
