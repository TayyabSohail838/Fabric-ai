# Pinhole training and evaluation

The local inspection app has an opt-in **Pinhole review**. It scans the aperture at up to 768 pixels along the long edge, then asks the greige classifier to check a crop around each of the strongest candidates. A dashed box marks the spot to inspect.

## Training data

The training split contains 5,760 synthetic patches. Each camera and lighting combination has 120 holes paired with 120 clean or hard-negative controls. The renderer varies opening shape, size, backing, white balance, exposure, directional lighting, optics, sensor noise, sampling, and JPEG compression. The validation and test textures come from different capture groups. The soft-camera test profile was absent from training.

| Simulated camera profile | Holes localized | Controls flagged |
| --- | ---: | ---: |
| Sharp phone | 49/72 | 3/72 |
| Webcam | 40/72 | 0/72 |
| USB scope | 42/72 | 2/72 |
| Compressed camera | 31/72 | 0/72 |
| Held-out soft camera | 117/240 | 0/240 |

On the held-out camera profile, the detector localized 24/40 in neutral light, 16/40 in warm light, 22/40 in cool light, 15/40 in low light, 19/40 in side light, and 21/40 in bright light. These synthetic figures score the standalone detector at its validation-selected threshold of 0.96. The app uses the separately validated two-stage review.

## Recorded fabric frames

The same raw images went through both existing classifiers and the two-stage review in ONNX Runtime. A review counted as localized if its strongest confirmed mark was within 12 detector pixels of a hand annotation. The six audit frames come from two held-out clips, so multiple frames can show the same physical hole.

| Set | Main Hole calls | Greige Hole calls | Review flags | Correctly located review marks | Clean crops flagged by review |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test | 13/17 | 11/17 | 16/17 | 12/17 | 0/17 |
| Audit | 1/6 | 2/6 | 6/6 | 5/6 | 0/6 |

On the audit, four of the five correct review marks came from frames the main classifier missed. The replay candidate added 324 annotated hole patches and 1,836 scene controls to training. With close-crop confirmation it localized 6/6 audit frames and 11/17 test frames, and flagged 1/17 clean test crops. The app uses the synthetic-only candidate because it localized more of the larger test set with fewer clean false positives. Both candidates passed the PyTorch-to-ONNX parity check.

Edge correctly located five of the six holes when the audit frames were opened as files. It flagged none of the six clean file crops. The main verdict in Edge called two of the six full frames Hole. The live check replayed one previously missed hole through a simulated camera and confirmed that the marker appeared and cleared when Pinhole review was switched off. See the [browser audit](browser.json).

Pinhole review is an operator aid. The existing main classifier continues to supply the verdict, capture label, and Auto-stop signal. The screenshot from the live camera was supplied as a screenshot, so the underlying camera frame is outside this benchmark.

## Artifacts

- [Training images](train.npz) and [training manifest](train.csv). Load the `images` array as RGB8 patches, indexed in the order of the CSV rows.
- [Selected ONNX model](pinhole.onnx) and [training metrics](metrics.json).
- [Matched real-image predictions](comparison.json).
- [Replay training metrics](../pinhole_camera_replay/metrics.json) and [replay comparison](../pinhole_camera_replay/comparison.json).
