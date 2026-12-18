# IMG_7289 video-derived training experiment

Source: [IMG_7289.mov](https://drive.google.com/file/d/1hwLOx6Dej2XCTh4-torSiTXalAuOo06h/view), 15.958 seconds, 4K portrait, 120 fps.

The 32 existing frames sampled at 2 fps were reviewed. A large circular opening is visible roughly from 4.5 to 12.5 seconds. The previous classifier predicted `hole` on 17 of 20 frames with a detected dark opening; this experimental model predicted `hole` on 15 of 20. These are candidate detections, not verified defects. The opening may be an intentional cut. See `experiments/img7289_baseline/opening_review.csv` and `experiments/img7289_trained/opening_review.csv`.

`tools/synth_img7289.py` made 384 training images (24 per class across 16 classes) by adding synthetic defects to 256-pixel patches of the actual video texture. The source opening and dark hardware were rejected when sampling patches. A reviewed contact sheet is in `data/synthetic_img7289/preview.jpg`. These examples have generated labels; no frame from the clip was assigned a real defect label. All 32 frames belong to one source group and were excluded from validation and test.

The classifier was initialized from `experiments/greige_15_afid_continued/model.pt`, trained for two epochs with the backbone frozen, and saved here. Epoch 1 was selected from validation results. The deployed model was not changed.

| Measure | Previous model | This experiment |
| --- | ---: | ---: |
| Held-out real-photo accuracy (352 images) | 0.9403 | 0.9545 |
| Held-out real-photo macro F1 (8 available classes) | 0.6275 | 0.6362 |
| Real-photo validation macro F1 | 0.7852 | 0.743 (selected epoch) |
| AFID clean validation accuracy | 1.000 | 1.000 |

The held-out real-photo set is from other textile sources, not this mill video; several classes have very few independent source photos. Improvement is small and validation declined. Do not promote this checkpoint without operator confirmation of the opening and independent target-mill test clips. Synthetic defects on one short clip cannot establish real defect sensitivity.
