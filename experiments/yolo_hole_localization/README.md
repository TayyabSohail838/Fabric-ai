# YOLO hole localization

The original browser detector was evaluated against [hand-marked opening edges](../../real_greige_samples/holes_2026-12-29/yolo_review_boxes.csv) from the mill photos and video. The ground truth covers the opening and its immediately frayed edge. One earlier point annotation with an unverified hole location was omitted. Validation and test use complete source groups held out from training.

At the browser's 40% confidence cutoff, the original YOLO placed a Hole box with at least 50% intersection over union on 1 of 30 detail targets, 2 of 35 wider targets, and 3 of 30 full-frame targets. None of the 17 clean controls received a Hole box. The browser also returned zero boxes for the four representative uploaded views in the [Playwright check](browser_before/summary.json).

The fine-tuning dataset uses 162 views from 27 manually boxed real hole annotations, 160 synthetic boxed holes, 40 clean mill patches, and 160 replay examples from the previous five-class YOLO training split. The same physical hole can appear in multiple capture frames and crop widths. The separate classification models do not supply boxes.

## Local update

The browser runs the fine-tuned checkpoint as a second, Hole-only pass at 55% confidence. The original detector supplies the standard boxes. The new pass adds a Hole box only when an original Hole box does not already cover the same opening. If a newly added Hole box overlaps a Stain or Weft bar box by at least 75% IoU, the browser displays the single Hole box for that location.

| Held-out view | Original boxes at IoU ≥ 0.50 | Combined boxes at IoU ≥ 0.50 |
| --- | ---: | ---: |
| Detail | 1/30 | 11/30 |
| Wider crop | 2/35 | 12/35 |
| Full frame | 3/30 | 3/30 |

Some full-frame boxes did overlap the correct opening without reaching the 50% criterion. That count rose from 10 to 17 of 30. Both versions flagged zero of 17 mill clean views as Hole. Both localized 9 of 11 archived stain targets and produced zero boxes on the 18 archived clean controls sampled for this check. [Original benchmark](baseline.json) · [Combined benchmark](hybrid.json)

Playwright confirmed a [single Hole box on a close-up](browser_evidence/0.png) that initially had overlapping Stain and Hole labels during integration. A wider frayed opening also received a Hole box. The four original browser miss cases still produced no boxes. [Final browser measurements](browser_final/summary.json)

## Reproduction

The source images use the same decoded filenames as the [December classification experiment](../holes_2026-12-29/README.md). Place them in `tmp/holes_drive`.

```powershell
.\.venv\Scripts\python.exe tools\yolo_hole_localization.py build
.\.venv\Scripts\python.exe tools\yolo_hole_localization.py audit
.\.venv\Scripts\python.exe tools\yolo_hole_localization.py train
```
