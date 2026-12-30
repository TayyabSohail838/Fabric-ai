# Small holes and neps — local inspection results

On December 30, 2026, Playwright MCP ran 160 file inspections in isolated Edge
with Full frame, Defect boxes and Pinhole review enabled. The app displayed all
three correct boxes on 24 of the 40 three-hole frames. Fifteen of those frames
had exactly three detections. The other nine included extra marks.

## Browser checks

| View | Images | Holes matched | Unmatched hole boxes | Images with every hole matched and no extra boxes |
| --- | ---: | ---: | ---: | ---: |
| Real close crops | 30 | 21/30 | 1 | 20 |
| Real wider crops | 30 | 28/35 | 1 | 22 |
| Real full frames | 22 | 18/30 | 16 | 6 |
| Real clean crops | 17 | — | 0 | 17 |
| Real nep | 1 | — | 0 | 1 |
| Synthetic three-hole frames with nep distractors | 40 | 99/120 | 30 | 15 |
| Synthetic nep-only frames | 20 | — | 12 | 9 |

Each prediction can match one reference box. The browser check counts at least
25% intersection over union as a location match. Unmatched boxes include
duplicates, off-center detections and possible unannotated openings. On the
same real full frames, YOLO alone found 11/30 with nine unmatched boxes.
The optional high-resolution pass trades additional marks for fewer misses.
The 22 frames include related clips, and multiple crops can show the same
physical defect. These samples were used to investigate earlier errors.
Independent performance on new rolls and on real neps remains uncertain.

The browser test measured a 305 ms median and 472 ms 95th percentile from file
selection to the classifier and box overlays being ready, excluding the first
image. These timings apply to opened images on this laptop. A separate camera
replay used a recorded frame as a simulated video source, checked the review
toggle and produced no saved captures. With only pinhole review active, four
of six audit frames had a first marker within 12 detector pixels of the
annotation. None of the six clean controls triggered a marker.

The three-hole regression case checks for all three locations, the capture
thumbnail, removal of a competing Neps box, the exported count and clearing
the overlays when detection is disabled. The test server disables Supabase.
The CSV contains local coordinates relative to the inspected area. The
six-class verdict and Auto-stop use their own classifier, so they can
disagree with the location marks.

[Browser measurements](browser-pins.json) · [YOLO without pinhole review](browser.json) · [Camera replay](../peak_filter/browser.json)

## Training and checkpoint selection

- The first greige-only experiment generated 2,700 matched images. Its
  validation checks failed, so the app uses the existing greige classifier.
- YOLO started from the December hole checkpoint. The first pass used 661
  images over four epochs. The three-epoch follow-up used 1,121 images,
  including 360 new multi-defect or control frames and 100 archive examples.
  The new detector contributes Hole boxes. The original workers still cover
  the other defect types.
- The selected local patch classifier learned from 10,450 training views in
  its final pass, including 4,800 patches from multi-defect scenes. A separate
  peak filter learned from real training-frame candidates and 4,500 matched
  synthetic patches. The app runs the peak filter on demand. When both
  detection modes are active, only images larger than the 416-pixel detector
  input need the high-resolution pass.
- Public images came from Islam et al., *Fabric Defect*, version 1,
  [Mendeley Data](https://doi.org/10.17632/y62b4pfyz2.1), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The downloaded
  archive matched the source SHA-256. Grouping by filename before the Roboflow
  suffix retained 159 training, 48 validation and 25 test images with Hole
  annotations. The pipeline converted the boxes and extracted local crops.
  No matching source names appeared in the four local ZIP archives. This
  check cannot rule out renamed copies.

In the offline ONNX comparison the earlier detector found 88/120 synthetic
holes with 37 extra boxes. The new detector and local checker found 99/120
with 30 extras. At the stricter 50% overlap threshold, matches rose from
77 to 88. On public garment images the new pipeline matched 9/26 at 25%
overlap and 5/26 at 50%, with ten extra boxes. Browser resizing and ONNX
preprocessing can produce different scores on the smallest openings.

[Per-box comparison](refined/sqa.json) · [Patch classifier](../spot_scales/metrics.json) · [First greige experiment](../neps_holes/metrics.json)

## Repeat the checks

Run these commands from the project root with local weights and fixtures.

```powershell
node .playwright-test\multi-holes.mjs
node .playwright-test\multi-holes.mjs --pins
node .playwright-test\pinhole.mjs
node .playwright-test\greige.mjs
.\.venv\Scripts\python.exe tools\sqa_multi_holes.py --folder experiments\multi_holes\refined --review experiments\spot_scales\review.onnx
```
