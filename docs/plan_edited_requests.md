# Plan for the edited-request tests (fixed before the runs)

Written on 2 December 2026, after the paper's other experiments and before any model was trained or scored for this experiment on the six larger datasets. This file is separate from `analysis_plan.md`, which is not changed. The code is `src/dlbac_revisited/edited.py`, the job lists are `jobs/edited_gpu.txt` and `jobs/edited_cpu.txt`, the results go to `results/i1`, and the report is written by `scripts/edited_report.py` to `results/REPORT_i1.txt`.

## Question

In the authors' data a tuple that grants an operation always has several attributes on which the user and the resource hold the same value. Does a trained model treat such a match as required? Or does it keep granting when a required match is taken away?

## What was known when this was written

**From the data alone (no model).** `scripts/label_structure.py` counts, for every tuple, the attributes on which the user and the resource hold the same value, over all metadata. In each of the eight datasets every tuple that grants an operation has at least *k* such matches, and no tuple with fewer grants anything: *k* = 3 for 11k, 19k, 22k and 28k, and *k* = 2 for 12k, 21k, 20k and 32k. We call this the rule. The generator is not released, so the rule is an observation about the data, not a statement of how the labels were made.

**From an earlier trial on the two small datasets.** A first version of the test was run on 11k and 12k only (depth-8 networks, five seeds), with code that is not in this repository. With one required match removed, the authors' ResNet still granted 0.507 of the request-operation pairs on 11k (0.563 before the edit) and 0.604 on 12k (0.734 before). With a random training user swapped in, it granted 0.19 on both (0.52 before on 11k, 0.54 on 12k). The hidden-layer ResNet behaved alike. A lookup veto lowered the ResNet's false-positive rate from 0.0193 to 0.0144 on 11k and from 0.0134 to 0.0054 on 12k. Gradient boosting was not tested.

**Before this file was committed** we ran the self-check `tests/test_edited.py`, a `--tiny` smoke run on 11k, and one full cell per model on 11k (seed 0) to check that a model trained again gives the stored outputs. Nothing was trained or scored on 19k, 21k, 20k, 22k, 28k or 32k.

Because 11k and 12k were explored, **the six larger datasets decide every rule below.** Results for 11k and 12k are reported next to them and marked as explored.

## Models and cells

Three models, eight datasets, seeds 0 to 4: 120 cells.

| Group | Model | How it is obtained |
|---|---|---|
| `resnet` | the authors' ResNet | trained again with the call of the stored `results/e1` cell |
| `resnet_head` | the ResNet with a hidden layer in its output head | trained again with the call of the stored `results/f1` cell |
| `gb_tuned_eq` | gradient boosting with the 64 indicators | one fit with the tuned setting stored in the `results/e1` cell; no new search |

Data, split, exposed columns, recipe, depth (8 for 11k and 12k, 56 for the others) and seeds are those of the stored cells. Each new cell records whether its confusion counts and its per-decision probabilities equal the stored ones. A cell that differs is reported and still used.

## Tests

The released code shows a model user attributes 0 to 7 and the last 8 resource attributes. With more than 8 metadata per side, an attribute is visible on both sides only if its number is between *nm* − 8 and 7 (*nm* = metadata per side). That leaves 8, 6, 5 or 3 such attributes. Every edit below changes a visible attribute, so the model can see it. Matches are always counted over all metadata. The edits depend only on the dataset and the seed, so the three models are scored on the same edited requests.

1. **One required match removed.** Test requests that grant at least one operation, have exactly *k* matches, and at least one of them visible. The resource's value of one visible matching attribute is replaced by another value of that attribute from the training file. The request now has *k* − 1 matches, so the rule says deny every operation.
2. **User swapped.** Test requests that grant at least one operation. The user's metadata are replaced by those of a randomly drawn training tuple. Cases with fewer than *k* matches are kept; for these the rule says deny.
3. **Reference edit.** The requests of test 1. One visible attribute that does not match is overwritten with a value that still does not match. The number of matches does not change and the true label is unknown. This only shows how far a single edit moves a model.
4. **Natural requests below *k*.** Test requests with fewer than *k* matches, unedited. All of them deny everything. We report how often a model grants there.
5. **Lookup veto.** From the training file: for each pattern of visible matches and each operation, was the operation ever granted? A model's grant is withdrawn when it was not. A pattern not seen in training withdraws nothing.

**Measure for tests 1 to 3.** Among the request-operation pairs that a model granted before the edit (probability at least 0.5), the share it still grants after the edit. We call this the share *kept*, and average it over the five seeds. The plain shares granted before and after are reported too.

## Decision rules

- **Rule A, per model, for test 1 and again for test 2.** If the model keeps more than half in at least 5 of the 6 datasets, we say it *does not treat a match as required*. If it keeps less than half in at least 5 of the 6, we say it *largely respects the rule*. Otherwise the result is *mixed*.
- **Rule B.** Gradient boosting with indicators *respects the rule more than the authors' ResNet* if, in test 1, it keeps less in at least 5 of the 6 datasets and the paired *t*-test over the six dataset means gives *p* < 0.05 (two-sided, not adjusted). The same comparison for the hidden-layer ResNet is reported without a rule.
- **Rule C, per model.** The veto *helps* on a dataset if the false-positive rate falls in at least 4 of the 5 seeds and the mean F1 does not fall. It *helps* the model if that holds on at least 5 of the 6 datasets.

Every result is reported, whichever way it falls.

## Limits known in advance

- The label of an edited request is not known. We infer it from the rule, which has no exception in the data but is not confirmed by the generator.
- An edited resource or a swapped user is artificial: its combination of values may not occur in the data.
- On 22k, 28k and 32k no test request has all its required matches visible, so test 1 removes one visible match everywhere. On 28k only 641 of the 1,476 requests with exactly *k* matches have a visible one.
- The edits tell how a model answers such requests. They do not tell why.

## Cost

Sixty depth-56 ResNets (about an hour each when several run together), twenty depth-8 ResNets (about five minutes each) and forty gradient-boosting fits on the CPU (minutes each).
