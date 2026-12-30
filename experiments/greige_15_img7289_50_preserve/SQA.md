# Greige classifier SQA · 18 December 2026

**Decision — Hold for research.** The local browser regression tests passed
after fixes. The training and evaluation data overlap, and the new classifier
does not show a reliable improvement over the original. Keep the IMG_7289
model optional. The audit did not change weights, auto-stop settings or the
six-class verdict model.

## What changed in the evaluation

The earlier 274/294 (93.2%) archive test result is reproducible but includes
training duplicates. The original group filter had removed 96 validation and
58 test rows. Comparing the decoded RGB pixels and dimensions found additional
duplicates with different group IDs.

| Finding | Validation | Test |
| --- | ---: | ---: |
| Archive photos after original group filter | 404 | 294 |
| Distinct images also in training | 3 | 101 |
| Rows matching training, including repeats | 3 | 110 |
| Other rows from affected source groups | 1 | 59 |
| Remaining archive photos | 400 | 125 |

The test exclusions all belong to the hole group `seg:holeh4`.
This removes 169 of the 189 hole photos, including all 15 holes mistaken
for broken ends. That change in class mix explains why the percentage rose.
The validation exclusions remove one hole and all three knots. There were
also 223 repeated entries by pixel content within the 6,406 training rows.
The original images and splits were left intact for reproducibility.

| Remaining subset | Original correct | IMG_7289 correct | Original macro F1 | IMG_7289 macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 385/400 | 384/400 | 0.749 | 0.727 |
| Test | 120/125 | 120/125 | 0.733 | 0.733 |

These are retrospective checks on a reused archive. Validation influenced
checkpoint selection. Pixel matching cannot exclude near-duplicates or unknown
relationships between rolls. The 125 photos do not establish mill accuracy.
Macro F1 averages only classes with labels in the corresponding subset.

## Defect coverage and errors

| True label | IMG_7289 correct on remaining test | Wrong predictions |
| --- | ---: | --- |
| Clean | 80/83 | 3 oil stains |
| Hole | 20/20 | — |
| Broken end | 1/1 | — |
| Broken pick | 0/1 | 1 clean |
| Knot | 2/2 | — |
| Oil stain | 16/16 | — |
| Neps | 0/1 | 1 hole |
| Crease mark | 1/1 | — |

All four validation broken picks were also called clean. Slub, double weft,
foreign fibre, weft bar, reed mark, snag, float and thin place have no real
archive test examples. The AFID clean test scored 20/20 on one source series.

The new batch passed checks on labels, SHA-256, JPEG decoding, dimensions,
source bounds and disjoint tiles within each frame. It has 50 images for each
of 15 defects from 28 frames of **one** clip. The model correctly classified
582/750 of these training examples, including only 14/50 crease marks and
15/50 thin places. It flagged 16/24 earlier clean-labeled training crops
(8 holes, 4 broken ends, 3 broken picks and 1 knot). These controls have
unverified labels. This is a warning about false alarms, not a measured mill
false alarm rate. Synthetic validation reproduced 611/618 and macro F1 0.989.

## Software checks

**Export comparison.** The saved checkpoint and ONNX Runtime CPU inference
agreed on the highest-scoring label across all 2,130 input rows checked
(404 + 294 archive, 40 AFID, 618 synthetic validation, 750 new training and
24 clip controls). All six previously recorded confusion matrices matched.
The stricter raw logit check failed on archive and synthetic inputs. Maximum
absolute drift was 0.000149, above the exporter's 0.00005 probe limit.
Maximum absolute probability difference was below 0.000010. The original
three random probes missed this. The audit keeps the failure visible.

**Browser regression.** Headless Edge reproduced stale scores after changing
Full frame. The app now rescans the open file for Full frame and Locate 3×3,
discards superseded results and refreshes detection overlays. The image and
reticle now fit the complete file in Full frame without including letterbox
pixels. The camera keeps its existing geometry.

The automated retest passed on desktop and mobile viewport sizes. It covered
all 16 scores and class order, center/full toggles, grid visibility, portrait
and square framing, model switching, simulated model load failure and recovery,
unchanged main scores during switching, zero captures and zero page errors.
The 16 sample predictions matched 11 labels after fixes versus 9 before.
The remaining wrong labels were clean, snag, float, thin place and crease mark.
These were training examples. The test disabled camera access and cloud logging.
No live roll, physical stop, sound, cloud upload or detector accuracy was tested.

| Frame 020 browser input | IMG_7289 top prediction |
| --- | --- |
| Original portrait frame | Hole 90.0% |
| Large opening crop | Oil stain 100.0% |
| Edge of opening | Oil stain 93.3% |
| Plain-looking fabric crop | Clean 98.2% |

The opening may be intentional. These inconsistent scores show sensitivity
to framing without establishing a ground-truth defect.

## Before promotion

Group duplicate pixels and their related sources before future training and
model selection. Obtain operator-labeled rolls from other articles, including
clean fabric and the eight missing defect types. Reserve whole rolls and
measure per-defect recall and false alarms per metre on the target camera.

## Evidence and rerun

[Audit results and model hashes](sqa.json) · [Excluded files and matching training paths](sqa_exclusions.csv) · [Incorrect predictions by subset](sqa_errors.csv)

From the project root, the audit writes its results and exits nonzero for the
known data overlap and raw score differences. The browser check uses the
existing local frame crops and returns zero on success.

```powershell
.\.venv\Scripts\python.exe tools\sqa_greige_50.py
node .playwright-test\greige.mjs --clip
```
