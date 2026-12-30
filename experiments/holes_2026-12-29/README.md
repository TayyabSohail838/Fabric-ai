# December 29 hole retraining

The reviewed source photos and video frames are recorded in the [annotation manifest](../../real_greige_samples/holes_2026-12-29/annotations.csv). The coordinates mark the center of an opening or of a clean fabric patch, as fractions of image width and height. Sources are grouped by visual similarity and capture sequence. The two related clips IMG_7791 and IMG_7792 are held out together. IMG_7762 supplies training frames. The fabric roll IDs are unknown.

The [dataset manifest](dataset/manifest.csv) lists every generated JPG and its source, view, split, and label. Training uses 118 real hole views at several scales, 40 real clean crops, and 600 synthetic images. The synthetic set contains 240 holes, 120 oil stains, 120 weft bars, and 120 clean controls. All synthetic backgrounds come from reviewed training patches. The 25 held-out annotated hole locations produce 50 detail and wide views, with an additional 17 full frames and 17 clean crops. These views include repeats of the same physical defects.

The training script starts from each existing MobileNetV3 Small checkpoint, reuses previous training data, and fine-tunes the Hole score. The six-class model uses the existing Stain and Weft bar class indices for the synthetic controls. The 16-class greige model uses Oil stain and Weft bar. The ONNX export checks batched logits against PyTorch.

## Held-out results

| Measure | Previous | Retrained |
| --- | ---: | ---: |
| Main model, hole crops with default flip averaging | 23/50 | 49/50 |
| Main model, full frames with holes and default flip averaging | 7/17 | 16/17 |
| Greige model, hole crops | 11/50 | 45/50 |
| Greige model, full frames with holes | 4/17 | 12/17 |
| Main model, correct clean crops with default flip averaging | 17/17 | 16/17 |
| Greige model, correct clean crops | 17/17 | 16/17 |

With flip averaging, the main baseline called 22 hole crops Stain and four Weft bar. The retrained main model called one crop Clean and the rest Hole. Both retrained models called one clean crop Hole. On the archive subset after filtering source overlap and exact decoded-pixel duplicates, the main model went from 198/222 to 199/222 and greige went from 228/242 to 230/242. Archive checks used a single view. The December results describe this capture set. Performance on other fabric rolls is unmeasured.

The local app loads the retrained main model and selects **Greige · Hole retraining (Dec 29)** by default. The browser smoke test loaded both models and classified nine held-out hole crops and four clean crops without recording captures. The main model scored 9/9 holes and greige scored 7/9. Both got all four clean crops right. The previous main weights and export are available in `baseline_main/`.

[Main model metrics](main/metrics.json) · [Main model with flip averaging](main/flip_average_test.json) · [Greige model metrics](greige/metrics.json)

The [extra synthetic data trial](../holes_2026-12-29_synthetic/README.md) adds 720 matched-texture examples and compares the resulting checkpoints with this run.

## Reproduction

Decode the HEIC photos to same-named JPGs. Sample the MOVs at one frame per second with FFmpeg, scale the long side to 1280, and save numbering from 01, such as `IMG_7762_01.jpg`. Place these JPGs in `tmp/holes_drive`. Use a fresh output directory to repeat the run.

```powershell
.\.venv\Scripts\python.exe tools\prepare_hole_refresh.py --out tmp\holes_repeat_dataset
.\.venv\Scripts\python.exe tools\train_hole_refresh.py --dataset tmp\holes_repeat_dataset --out experiments\holes_repeat --model main --init experiments\holes_2026-12-29\baseline_main\model.pt
.\.venv\Scripts\python.exe tools\train_hole_refresh.py --dataset tmp\holes_repeat_dataset --out experiments\holes_repeat --model greige
```
