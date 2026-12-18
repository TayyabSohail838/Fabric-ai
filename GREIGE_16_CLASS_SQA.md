# SQA: 16-class greige experiment

Audit date: 2026-12-16. Candidate: `experiments/greige_15_afid_continued/model.pt`.

## Verdict

Experimental only. The checkpoint is usable for archive-image exploration, but the reported 94.0% real-photo test accuracy is not a clean estimate of performance on independent greige fabric or a mill camera.

## Checks and findings

| Check | Result |
| --- | --- |
| Class count and model output | 16 labels in `classes.json`; the saved model has a 16-output classifier. |
| Real train/validation/test separation within the original `data/manifest.csv` | Pass: no source group appears in multiple splits (2,876 groups). |
| Real separation within `data/greige_real_extra/manifest.csv` | Pass: no source group appears in multiple assigned splits (134 groups). |
| Synthetic background source | Pass: all 3,200 generated examples cite `data/train/defect_free`, not validation or test backgrounds. |
| Cross-dataset separation | **Fail:** 96 oil-stain validation crops (40 source groups) and 58 of 74 oil-stain test crops (23 source groups) share source groups with `data/manifest.csv` training images labeled `stain`. The 16-class model was initialized from a fabric-trained backbone, so independence of those examples cannot be established. Exclude them from independent validation/test claims. |
| AFID clean split | 100 train crops from five source groups, 20 validation crops from one, and 20 test crops from one. The 20/20 result is one held-out source series, not 20 independent fabric sources. |
| Real class coverage | Eight labels have some real validation and test data. `slub`, `double_weft`, `foreign_fibre`, `weft_bar`, `reed_mark`, `snag`, `float`, and `thin_place` have synthetic-only evaluation. |
| Rare classes | Test contains one each of broken end, broken pick, neps, and crease mark; two knots. Per-class percentages for these are unstable. |
| Target mill data | No mill images in `real_greige_samples/`; target-mill performance remains unmeasured. |

## Corrected reading of the existing test

The original report has 331/352 correct (94.0%), macro F1 0.628. Removing the 58 overlapping oil-stain crops leaves **273/294 correct (92.9%)**. This filtered set is still a public archive proxy, and it has only 16 remaining oil-stain crops. It is not a new model-selection score.

The main error among the full 352 images is hole versus broken end: 16 holes were predicted as broken ends. Broken pick and neps were each missed in their single held-out image.

`tools/extract_greige_real_extra.py` now inherits the original dataset's split when the same source group appears in both archives. This prevents the same cross-dataset conflict in a future rebuilt split. It does not retroactively change the existing checkpoint or its reports.

## Release recommendation

Keep this checkpoint isolated from the live app. Before claiming greige accuracy, obtain operator-verified camera images from multiple rolls and fabric articles; reserve whole rolls for test; de-duplicate against every training source and pretrained backbone dataset; then evaluate class recall, false alarms per metre, and accuracy by roll. Rebuild the archive holdout with a single source-group assignment shared across all archives.
