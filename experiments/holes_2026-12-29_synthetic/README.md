# Extra synthetic fabric defects

The [720-image ZIP](synthetic_fabric_holes.zip) contains 180 openings, 180 small oil stains, 180 weft bars, and 180 clean fabric controls. It includes labels, source groups, and a [preview](synthetic_preview.jpg). The openings vary in size, contrast, rim lighting, and loose yarn. The stains and weft bars change the surface colour or brightness while preserving the weave. Each set of four uses the same training texture, lighting range, and blur.

Both models started from the [first December retraining](../holes_2026-12-29/README.md) and saw these 720 images in addition to the original December training set and archive replay. The new batch uses only training textures. The real validation and test splits are identical to the first run.

With the app’s default flip averaging, both main checkpoints found 49 of 50 hole crops and 16 of 17 full frames with holes. Both called one of 17 clean crops a hole. The earlier checkpoint scored 199/222 on the single-view archive test, compared with 198/222 for the extra-synthetic checkpoint. The app keeps the earlier main checkpoint. [Flip-average results](main/flip_average_test.json) · [Main model metrics](main/metrics.json)

Greige improved from 45/50 to 46/50 on hole crops. Both checkpoints found 12/17 full frames with holes and called one of 17 clean test crops a hole. The extra-synthetic checkpoint also called an additional clean validation crop a hole and scored 229/242 on the archive test, compared with 230/242 for the earlier checkpoint. The app keeps the earlier greige checkpoint. [Greige model metrics](greige/metrics.json)

```powershell
.\.venv\Scripts\python.exe tools\prepare_hole_refresh.py --out tmp\holes_hard_dataset --hard-examples
.\.venv\Scripts\python.exe tools\train_hole_refresh.py --dataset tmp\holes_hard_dataset --out experiments\holes_hard_repeat --model main --init experiments\holes_2026-12-29\main\model.pt
.\.venv\Scripts\python.exe tools\train_hole_refresh.py --dataset tmp\holes_hard_dataset --out experiments\holes_hard_repeat --model greige --init experiments\holes_2026-12-29\greige\model.pt
```
