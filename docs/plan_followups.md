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
