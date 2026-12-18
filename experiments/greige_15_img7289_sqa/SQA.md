# IMG_7289 SQA and retraining — 18 December 2026

## Result

The video-derived data integrity audit passed. The retrained checkpoint did not pass a model promotion gate because it scores below the original checkpoint on overlap-filtered real-photo validation. The current deployed model was not changed.

## Data and split checks

- `tools/sqa_img7289.py` verified 384 readable 256 × 256 RGB images, 24 in each of 16 classes, with no duplicate file hashes, valid source crops, and one recorded clip group. Its output is `data/synthetic_img7289/sqa.json`.
- Source patches come from 16 sampled frames of the same 15.958-second video. They are training-only; no video frame is used as a validation or test image.
- The large circular opening is **unverified** as a defect. Neither the original frames nor the opening were given real defect labels. Only generated overlays have synthetic labels.
- The pre-existing extra archive has 96 validation and 58 test crops whose source groups overlap the base training archive. `--exclude-overlap` now removes these before model selection and test. Comparison uses 404 validation and 294 test images.
- The source patch darkness check rejected large dark openings and hardware (`minimum_source_patch_1pct_gray`: 87; cutoff: 65). It cannot prove that subtle real defects are absent from the patches.

## Retraining

Initialized from `experiments/greige_15_img7289/model.pt`. Trained two epochs with a frozen backbone, learning rate `0.00005`, real-photo sampling weight 3, and the 384 video-derived synthetic images. Epoch 1 was selected using validation only. Saved checkpoint: `model.pt` in this directory.

| Checkpoint | Filtered validation accuracy | Filtered validation macro F1 | Filtered test accuracy | Filtered test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Original `greige_15_afid_continued` | 0.9629 | 0.7804 | 0.9286 | 0.6193 |
| First video experiment `greige_15_img7289` | 0.9084 | 0.7379 | 0.9456 | 0.6280 |
| This SQA retraining | 0.9158 | 0.7467 | 0.9354 | 0.6228 |

Full like-for-like matrices and per-class scores: `experiments/img7289_sqa_comparison.json`. The tiny test macro F1 differences are not strong evidence of generalization: four classes have one test source each, and eight classes have no real test examples. This test set is archive photos, not independent footage from the target mill. The same held-out set has been viewed across experiments, so it should not guide additional tuning.

## Promotion decision

Keep this checkpoint as a research artifact. A release requires operator verification of the circular opening and independent, labeled clips from other rolls or fabric articles, held out as complete source groups. Measure real defect recall and false alarms on those clips before deploying.
