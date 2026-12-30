# Lighting and garment checks

The browser samples brightness within the inspection region and excludes the
padding added for YOLO. Dim inputs receive a bounded gain of up to 3.5×.
The high-resolution pinhole detector retains the original pixels on high-contrast
surfaces to avoid amplifying seams. The main classifier compensates only on
high-contrast dim inputs. The greige classifiers and model weights are unchanged.

## Paired low-light test

Playwright MCP ran the original app script from `c55874c` and the updated
script on the same 114 inputs. Each source photograph was darkened from 19%
brightness on the left to 36% on the right, offset by two pixel levels, and
JPEG encoded at quality 0.92. The app used full frame, defect boxes, pinhole
review and the default 60% verdict threshold. Each predicted hole or pinhole
could match one annotation at 25% intersection over union.

| Source | Images | Annotated holes | Before | After | Extra marks before → after |
|---|---:|---:|---:|---:|---:|
| Full mill frames | 22 | 30 | 9 | 12 | 7 → 16 |
| Mill close crops | 30 | 30 | 23 | 22 | 2 → 0 |
| Finished garments with holes | 25 | 26 | 5 | 10 | 23 → 19 |
| Clean mill and archive crops | 37 | 0 | 0 | 0 | 0 → 0 |
| Total | 114 | 86 | 37 | 44 | 32 → 35 |

At the stricter 50% overlap threshold matches rose from 25 to 28.
With pinhole review off, the primary boxes matched 37 before and 40 after.
The main classifier labeled 54 of 77 hole images as holes before and 58
after. It flagged two of the 37 dimmed clean samples as defective after the
change. A classifier verdict is separate from the location boxes.

The test used related frames, repeated close crops and previously reviewed
photos. These are development checks. They do not establish performance on
new rolls, physical low-light camera noise or motion blur. A separate live
camera replay used a recorded frame at 28% brightness, verified a pinhole
marker and the lighting notice, then switched pinhole review off.

## Original images

On 222 archive images, the main classifier labeled 74 of 79 hole samples
correctly and passed 77 of 83 clean samples in both runs. With pinhole review
enabled, 32 clean images had at least one hole or pinhole mark. On 103 garment
images, the primary detector matched 9 of 26 holes with 92 unmatched boxes.
Pinhole review raised this to 10 matches with 649 unmatched boxes. These
garment counts were unchanged by the update. Keep pinhole review off for
stitched garments and verify any marks visually.

## Repeat locally

Use the local weights, source archives, existing test manifests and the
project's Python and Playwright environments. The garment source is Islam
et al., [Fabric Defect v1](https://doi.org/10.17632/y62b4pfyz2.1), CC BY 4.0.
The archive sources are listed in the [project README](../../README.md).
Known training groups and exact duplicate images are excluded where available.
Some garment images are augmented variants. Button and sewing defects are
outside the six main classifier labels. The archive uses image-level labels.

```powershell
python tools/prepare_fabric_check.py
node .playwright-test/fabric-check.mjs --baseline
node .playwright-test/fabric-check.mjs
node .playwright-test/fabric-check.mjs --dim --baseline
node .playwright-test/fabric-check.mjs --dim
node .playwright-test/pinhole.mjs --dim
python tools/sqa_fabric_check.py
```

Open `data/fabric_check/review.html` to browse the original photos and
predicted boxes. All photos and per-image results stay in the ignored data directory.
