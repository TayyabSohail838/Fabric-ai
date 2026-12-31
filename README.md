# Fabric Inspection

A browser-based fabric defect detector. Point a camera at cloth, get a classification per
frame — live or one capture at a time — with a session log you can export.

**The model runs on the device, in the browser.** Live video never leaves the machine.

**Manual captures can leave the machine.** If Supabase is set up (`static/supabase-config.js`), each
manual capture sends its image, result, settings, time, any "Cloth is" label, and random IDs for the
browser and session. The page says so above the capture log. Without Supabase, captures stay
in the page.

**Alarm photos stay in the tab on Vercel.** On the local Python server, when Auto-stop triggers a defect
alarm, the app saves the frozen frame to `data/alarm-captures.sqlite3`. Open the app at
`http://localhost:8000/` and look under **Captures → Alarm photos** to review it in a later
session. Click a thumbnail to open the full frame. This requires the local Python server.
The **Test alarm** and **Clear** buttons leave the saved history intact.

Replaces the OpenCV desktop window in `webcam_demo.py`, which is kept as-is for reference.

## Print a fabric roll

In **Captures → Print fabric roll**, choose **Start roll** before inspection.
Use **Full frame** for coverage across the image. The roll records live frames
at the detector's pace, plus still images and manual captures. The main live
classifier continues while boxes are processing. Each report uses the recorded
frame's score and numbered locations even if **Defect boxes** is off on screen.
Each caption names the third of the photo across and down containing the
center of the numbered box, such as **Top left corner** or **Middle right**.
A dashed outline shows a smaller inspection area. If the detector misses a
frame, a previous mark can remain while the scene and marked pixels match.
Retained marks are identified in the report. A classifier flag alone does
not establish an exact location.

Choose **Pause roll**, select 4 inches, 3 inches or 80 mm, then **Print roll**.
The preview opens in another tab, which can pause live scanning. Use **Print /
Save PDF** at 100% with matching paper and no browser headers or footers.
Long jobs use multiple pages up to 2.5 m each. Disable cuts between pages if
your printer supports continuous feeding. Resume scanning when you return.

For estimated metre positions, enter the measured line speed in m/min and
the starting metre before starting the roll. Leave speed blank to skip
tracking. Distance accumulates only while both live scanning and recording
are on. Pause the roll when the fabric stops. To change speed, pause, enter
the new speed and resume. If fabric moves during a pause, start a new roll
at the corrected metre. Clear roll resets the starting metre to zero.

The defect index lists flagged frames and frames with location marks.
Every mark in a frame shares the estimated position at image acquisition.
Uploaded photos have no metre position. The report counts frames and marks,
so a defect can appear more than once. Paper length depends on frame count
and aspect ratio. This estimate has no encoder feedback and cannot detect
slip, reverse movement or changes in actual line speed.
The roll stays in tab memory and pauses at about 192 MiB of compressed images
or a backlog of 16 frames. Print and clear it before reloading the page.

## Run it locally

Copy the trained `fabric_model.pt` to the project root and the ONNX exports to
`static/` from your local model files. The app expects `fabric_model.onnx`,
`fabric_yolo.onnx`, `fabric_yolo_holes.onnx`, `greige_16.onnx`,
`greige_holes_20261229.onnx`, `greige_img7289_50.onnx`, `greige_yolo_13.onnx`,
`fabric_yolo_multi.onnx`, `spot_review.onnx`, `pinhole_camera.onnx` and
`pinhole_peak.onnx` there. Git ignores the checkpoints and exports.

```bash
pip install -r requirements.txt
python app.py
```

Use a virtual environment for this: `requirements.txt` needs Pillow 13 or newer (older
versions have known security holes), and some packages, such as Streamlit 1.58, need an
older one. With the project's `.venv` on Windows, run `.venv\Scripts\python.exe app.py`.

Opens `http://localhost:8000/`. `app.py` serves the page and the alarm photo history.

Useful flags:

| Flag | What it does |
| --- | --- |
| `--port 8000` | Port to serve on. |
| `--host 0.0.0.0` | Serve to other devices on the network. |
| `--https` | Self-signed TLS, so phones and tablets can use their camera. |
| `--no-open` | Don't launch a browser. |
| `--mill-setup` | Print the observed mill frame layout and pilot camera checklist, then exit. |

The mill setup brief is based on the two site photos in
`output/pdf/assets/`. They show moving fabric over an illuminated,
angled inspection frame, operators beside the cloth, guide bars, and
nearby controls. Use the brief when planning camera position and capture
tests. The photos are layout references, not labeled defect examples or
proof that the current model works on this line.

The pilot acceptance target is inspection at **more than 50 m/min** with
full usable fabric width covered and verified defects recorded at the correct
roll position. This is a target to test on the mill line, not a measured
capability of the current app or model.

Browsers only hand over a camera on `localhost` or over HTTPS. To inspect with a phone:

```bash
python app.py --host 0.0.0.0 --https
```

then open the printed `https://<your-ip>:8000/` address and accept the certificate warning.

## Deploy

Vercel runs `node build.js`. The inspector loads the 11 approved ONNX exports
automatically, just like localhost. These weights are publicly downloadable.
Keep other models and training data out of the deployment. Run
`node .playwright-test/live-check.mjs` to check production.

For local file-picker tests, run `node build.js --private` followed by
`node .playwright-test/multi-holes.mjs --private --quick --pins`.
Run `node build.js` again to restore the public build.

**Do not let Vercel build `app.py`.** Vercel auto-detects FastAPI and will try to bundle it
into a serverless function, which pulls in PyTorch and its CUDA wheels — about 5.3 GB against
a 250 MB function limit, so the build fails. `.vercelignore` keeps the Python files out of
the upload to stop that detection. The same static output works on Netlify, Cloudflare Pages
or GitHub Pages.

If you ever do want the Python API deployed, it needs a container host (Render, Railway,
Fly.io, Hugging Face Spaces) — not a serverless function platform.

## Using it

**Low light.** The browser checks the brightness of the inspected region.
When the low-light notice appears, the detector automatically compensates on
its input pixels. Original images and saved captures keep their original exposure.
Use even illumination, especially on dark fabric. Lost detail cannot be recovered
from a black frame. Keep **Defect boxes** enabled. **Pinhole review** can help on
flat cloth, but folds and seams can trigger extra marks.

See the [lighting and garment checks](experiments/multi_holes/LIGHTING.md) for
the measured limitations and local review gallery instructions.

- **Scan live** — starts automatically when the camera is ready and smooths results over time
  so the verdict doesn't flicker. Press `L` or **Hold** to pause; press `L` again to resume.
- **Capture** — one frame, always flip-averaged, added to the log. Press `Space`.
- **Locate 3×3** — also scores nine tiles of the aperture so you can see *where* in the
  window the defect reads. Press `G`.
- **Flip average** — averages the prediction over horizontal and vertical mirrors. Slower,
  steadier, and appropriate for woven fabric where a defect looks the same mirrored.
- **Defect boxes** — on by default. A second model (YOLO11n) draws a box around each defect it
  finds, with its type and confidence. The boxes are only a guide: see
  [Defect boxes (YOLO)](#defect-boxes-yolo).
- **Full frame** — on by default. Switch it off to inspect only the centre aperture.
- **How sure the AI must be** — the score Defect or Clean must reach before the app gives
  that verdict. If neither does, it says "Not sure". At 50% or lower, it never says "Not sure".

- **Auto-stop** — on by default. Set a limit (80% to start) and a time (1 second to start).
  If the live defect score stays above the limit for that long, over at least three readings,
  scanning stops on that frame. A siren, a spoken alert and a red signal run until someone
  presses **Clear alarm** or `Esc`. Capture saves the held frame. Scanning can't restart until
  the alarm is cleared, and then only with **Scan live**. Settings are saved in the browser.

Auto-stop uses the whole aperture's defect score (100% minus Clean), not the 3×3 tiles. It's
separate from **How sure the AI must be**: if its limit is lower, it can stop on cloth the app
calls "Not sure". Use **Test alarm** before each shift to check the speakers. The spoken alert
needs an English voice installed on the device; without one, only the siren sounds. Scanning
and Auto-stop don't run while the page is in a hidden tab.

The aperture reticle is not decoration: it is exactly the crop fed to the model. What falls
outside it is not looked at.

Measured on a laptop CPU through WebAssembly, single-threaded:

| Mode | Latency | Rate |
| --- | --- | --- |
| Plain | 21 ms | capped at 30/s (camera rate) |
| Flip average | 38 ms | ~18/s |
| Flip average + 3×3 locating | 127 ms | ~7.5/s |

The masthead shows `CPU` or `GPU` depending on whether WebGPU was available.

Each capture is recorded as `defect`, `pass` or `uncertain` (shown as "Not sure"), matching
the verdict on screen. `uncertain` captures name their closest defect class and don't count
towards the defect rate. If your Supabase table predates `uncertain`, run
`supabase/captures.sql` again, or those captures won't be saved there.

"Cloth is" labels one capture, then goes back to "Not labelled" so it can't mislabel the
next cloth. If a capture isn't fully saved online, it's marked in the log and a warning
appears above it.

Captures export to CSV with the full probability vector per row, for auditing.

## The model

### Experimental greige scores

The experimental section below the six live classes shows all 15 greige defects
and clean fabric. Use the selector under **All classes → Experimental model**
to try **Greige · IMG_7289 (50 per defect)** on a camera frame or an open image.
The [SQA report](experiments/greige_15_img7289_50_preserve/SQA.md) documents
duplicate test images, the corrected comparison and browser regression checks.
Both models scored 120/125 on the remaining archive subset. Eight defect
types lack real test photos.
**Greige · Hole retraining (Dec 29)** is the default on a fresh page load.
**Greige · Original** loads the original checkpoint's export, `static/greige_16.onnx`.
The [December hole retraining report](experiments/holes_2026-12-29/README.md)
covers the current main and greige models, the dataset, and held-out results.

Enable **Pinhole review** in the inspection controls to scan for small fabric
openings on live video or an open image. Dashed boxes mark additional candidates
at up to 768 pixels along the long edge. The local capture card and CSV include
these candidates in the hole count. The CSV marks them with `pinhole: true`.

The IMG_7289 export is `static/greige_img7289_50.onnx`, and
`static/greige-worker.js` scores camera frames in a worker. These percentages
are probabilities among the experimental model's 16 labels; they are not
directly comparable with the six scores above them. The six-class model still
controls the verdict, auto-stop, capture log, and cloud records. YOLO still
only draws boxes. A failure to load the greige model shows `Unavailable` and
does not stop inspection.

The new scores are for exploration. [The 16-class audit](GREIGE_16_CLASS_SQA.md)
found that eight classes lack real-image evaluation, so these percentages
should not be used as mill acceptance criteria. To replace the checkpoint,
retrain and re-run `python tools/export_greige_onnx.py`, then bump the version
in `static/greige-worker.js` and the worker URL in `static/app.js`.

`fabric_model.pt` is a MobileNetV3-small, fine-tuned from ImageNet weights on six classes,
`['defect_free', 'hole', 'horizontal', 'lines', 'stain', 'verticle']` (order is fixed).
Version 3 fine-tunes the Hole score with December photos, video frames, and synthetic
controls. The historical v2 results below use only real
images, and the split keeps crops from one source photo together. **There was some overlap:**
26 clean AFID photos in the scored sets (18 validation, 8 test) were also in the pool used for
synthetic training backgrounds, so the `defect_free` scores may be too high. Scores that depend
on those photos, including the averages and accuracy, may be affected too.

| F1 score | Validation (474 images) | Test (333 images) |
| --- | --- | --- |
| `defect_free` | 0.97 | 0.98 |
| `hole` | 0.79 | 0.98 |
| `horizontal` | 0.56 | 0.25 |
| `lines` | 0.75 | 0.67 |
| `stain` | 0.93 | 0.94 |
| `verticle` | 0.64 | 0.00 |
| **Macro-F1 (class average)** | **0.771** | **0.636** |
| **Accuracy** | **89.2%** | **92.8%** |

The best epoch was chosen using the validation score, so that score may be slightly high.
Accuracy looks better than macro-F1 because most images are in the stronger classes. The test
set has only 5 `horizontal` and 5 `verticle` images. The model got 2 and 0 of them right, so
those two scores are very uncertain. They also pull down the test macro-F1. `horizontal` and
`verticle` are the weakest classes in both sets. More real-camera photos of them would improve
training and make the scores more reliable.

`app.py` and the browser both run an untrained-weights check at startup (logit spread across
flat and striped test plates must exceed 0.15) and show a banner if it fails.

### Defect boxes (YOLO)

The original five-class detector runs from `static/fabric_yolo.onnx`.
The local multi-hole detector adds openings from `static/fabric_yolo_multi.onnx`.
An additional classifier checks each proposed opening against nearby texture
and neps. Both YOLO passes use the same frame. When Hole and Neps overlap
by at least half of the smaller box, the confirmed Hole box takes priority.
A second, isolated detector in `static/greige_yolo_13.onnx` supplies blue boxes
for the 13 additional greige defects. `static/greige-yolo-worker.js` runs it
without changing the six-class verdict or Auto-stop. Both detectors use the
**Defect boxes** switch. The extra detector is experimental: seven of its
classes have only synthetic box annotations, and the real holdout for the
other classes is small. Its boxes are visual suggestions, not verified defect
locations for mill acceptance.

`tools/build_greige_yolo.py` creates its isolated dataset from synthetic
pixel changes and exact-match public COCO boxes. `tools/train_greige_yolo.py`
starts from the original trained YOLO backbone, changes the detection head to
13 classes, trains on CPU, scores real holdouts, and exports ONNX. The
original five-class weights and dataset are not overwritten.

Each manual capture has one row in the local CSV. The `hole_count` field counts
marked openings, and `detections` contains the class, score and normalized
left, top, right and bottom coordinates for each box. The frame classifier
provides the verdict, alarm signal and session totals. See the
[multi-hole evaluation](experiments/multi_holes/SQA.md).

It was trained on 2,758 images, 2,100 of them synthetic. Synthetic images score much higher
than real photos:

| mAP50 | Validation | Test |
| --- | --- | --- |
| **Real photos** | **0.405** | **0.587** |
| Synthetic images | 0.971 | 0.922 |

At the app's fixed 40% confidence, with real validation and test photos combined, YOLO found
61 of 119 defects (51%): `stain` 36/43, `hole` 21/47, `lines` 4/17, `horizontal` 0/5 and
`verticle` 0/7. To count, a box needed the right type and an IoU of at least 0.5. It gave false
alarms on 2 of 143 clean photos. The validation photos helped choose the best epoch, so these
results may be a little too high. **No box doesn't mean the cloth is clean.** It hasn't been
tested on real mill cloth.

`yolo/build_dataset.py` builds its dataset, and `yolo/train.py` trains and exports it to
`yolo/fabric_yolo.onnx`. After retraining, copy that file to `static/`, then increase the `?v=`
number for `fabric_yolo.onnx` in `static/yolo-worker.js`. Whenever the worker changes, also
increase its `?v=` number in `static/app.js`. `yolo/app.py` is a separate local test page. It uses
clean photos from the Mendeley dataset and photos from both Roboflow datasets in
[Dataset credits](#dataset-credits).

YOLO11n comes from [Ultralytics](https://github.com/ultralytics/ultralytics), whose code and
models are licensed under AGPL-3.0 unless you have their commercial licence. Check which terms
apply before you publish this app or use it commercially.

### Retraining

The dataset archives go in the repo root; the generated crops go in `data/` (gitignored).

1. `python tools/build_dataset.py --out data/_all` crops every mapped box or polygon.
2. `python tools/split_dataset.py --src data/_all --out data` splits 80/15/5 by source photo.
3. Add synthetic training images. First put the 140 clean AFID images (see
   [Dataset credits](#dataset-credits)) in `data/afid_clean/`, then run:

   ```bash
   python tools/synth_defects.py --remove
   python tools/synth_defects.py --clean data/train/defect_free data/afid_clean --per-class 1500
   ```

   The first command deletes old synthetic images, so none are left over from an earlier run.
   The second adds 1,500 per class (9,000 in total) to `data/train/` only, so validation and
   test scores still use only real images. Leave out any AFID photos that are also in
   `data/val/` or `data/test/`; v2 didn't, so some of its scored photos overlapped. To check samples first, add `--preview preview.png`
   to the second command. That saves a sample sheet without adding any training images. Then
   run the command again without it.
4. `python tools/train.py --arch mobilenet_v3_small --classes defect_free hole horizontal lines stain verticle --epochs 15 --lr 5e-4`
   keeps the epoch with the best val macro-F1 in `data/fabric_model.pt`. Copy it over
   `fabric_model.pt`.
5. `python export_onnx.py` regenerates `static/fabric_model.onnx` and refuses to write a
   graph that drifts from PyTorch by more than 1e-5.
6. Every time the model changes, increase the number after `?v=` in `static/app.js`. For
   example, change `fabric_model.onnx?v=2` to `fabric_model.onnx?v=3`. Deploy `app.js` and the
   new model together. `vercel.json` lets browsers keep the model for a year, so without a new
   number, returning visitors may keep using the old one.

These steps use v2's training method, but the new model won't be identical. v2's training was
interrupted and resumed, and bad crops were removed from its data.

### Using captures from the app

Run `supabase/captures.sql` in Supabase's SQL Editor. Visitors can then add captures but not
read them. The result should show `true` in the first five columns, with `other_policies_to_check`
empty.

To download captures, create a secret key in Supabase (Settings > API Keys) and add it to a
`.env` file in the project folder:

```
SUPABASE_SECRET_KEY=sb_secret_...
```

Git and Vercel ignore `.env`. The key can read and change everything in the project, so never
put it in `static/` or Vercel's settings, and never share it.

```bash
python tools/sync_from_supabase.py
```

This saves to `data/captures/`. **Anyone can send captures, including photos with the wrong
label, so check every image and label before training.** `--merge-into-train` skips that
check, so don't use it until you've reviewed everything in Supabase.

## Dataset credits

The deployed model (v2) was trained on 2,959 real images and 9,000 synthetic ones. Thanks to
the authors of these datasets:

| Dataset | Creator | Used for | Licence |
| --- | --- | --- | --- |
| [Fabric Defects Dataset, version 3](https://doi.org/10.17632/663j22s43c.3) (Mendeley Data, 2024) | Saima Saleem | All six classes | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Fabric Defect Detection](https://universe.roboflow.com/datasetannot/fabric-defect-detection-lfyix) (Roboflow Universe) | datasetannot | `hole`, `horizontal`, `lines`, `verticle` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Fabric-Defects (Roboflow export v1, 26 September 2026) | Publisher not identified | Some `hole` and `stain` images | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), according to the export; see below |
| [AITEX Fabric Image Database (AFID)](https://www.aitex.es/afid/) | Silvestre-Blanes et al. | 140 clean images, as some of the synthetic backgrounds | Not stated by AITEX |

The Mendeley and first Roboflow downloads were identified after the fact. The Mendeley dataset
has the same image count as our copy in every class; the Roboflow dataset's ID and class names
match our export. The AFID files match the official set's image count and file names.

**Original sources:**

- **Fabric Defects Dataset** lists these sources:
  - [Fabric Defect Dataset](https://www.kaggle.com/datasets/rmshashi/fabric-defect-dataset)
    (Ranathunga, 2020).
  - [Fabric Stain Dataset](https://www.kaggle.com/datasets/priemshpathirana/fabric-stain-dataset)
    (Pathirana, 2020), made for a project at the Intelligence Lab, University of Moratuwa.
  - AFID (Silvestre-Blanes et al., 2019).
  - Clean images from Peng et al. (2020), "Automatic fabric defect detection method using
    PRAN-Net", used there with Troy Peng's consent.
- **Fabric-Defects** combines several datasets. We used only two groups of its images:
  - Images whose filenames match the naming pattern of
    [TILDA](https://lmb.informatik.uni-freiburg.de/resources/datasets/tilda.en.html)
    (version 1.0, 1996), used for holes and stains. TILDA was developed by the Texture Analysis
    working group of a DFG research programme and is hosted by the University of Freiburg.
    Its page doesn't state a licence.
  - Images named `Hole_*`, whose original source is unknown.

AITEX asks users to cite this paper: J. Silvestre-Blanes, T. Albero-Albero, I. Miralles,
R. Pérez-Llorens and J. Moreno, "A Public Fabric Database for Defect Detection Methods and
Results", *AUTEX Research Journal* 19(4), 363–374, 2019.
[doi:10.2478/aut-2019-0035](https://doi.org/10.2478/aut-2019-0035)

**Changes we made:** we selected and renamed classes, cropped labelled areas, shrank and
re-saved images as JPEG, removed bad crops, and split the images into training, validation and
test sets. `tools/synth_defects.py` drew synthetic defects on clean images from the Fabric
Defects Dataset and AFID, and also made altered clean copies. Training added random image
changes. The dataset authors don't endorse this project.

**Before publishing the images or using the model commercially,** check the original sources'
terms. A combined dataset's CC BY 4.0 label may not cover everything in it, and the terms for
AFID, TILDA and the `Hole_*` images haven't been confirmed.

The Roboflow "DataSet AITEX" export was downloaded, but wasn't used to train the deployed
model. App captures weren't used either.

## Optional: the Python API

The browser no longer needs it, but `app.py` still exposes the model over HTTP for scripting
and batch work:

`POST /api/predict?tta=0|1&grid=0|1` — body is raw JPEG or PNG bytes:

```json
{
  "frame": { "index": 3, "name": "lines", "label": "Streaks",
             "prob": 0.188, "defect": 0.842, "probs": [...] },
  "tiles": [ { "row": 0, "col": 0, "...": "same shape as frame" } ],
  "ms": 21.2
}
```

Images can be up to 10 MB and 16 megapixels. Anything bigger gets a `413`, and other formats
get a `400`. Uploads that take over 15 seconds get a `408`. At most 8 requests are handled
at once; extra ones get a `503` and can be retried.

`GET /api/meta` — class list, input size, and the startup health check.

## Layout

```
static/index.html        page
static/styles.css        design tokens and layout
static/app.js            camera, inference, readout, capture log
static/fabric_model.onnx the local browser model (v3, 6.1 MB)
static/yolo-worker.js    finds defect boxes in the background
static/fabric_yolo.onnx  the YOLO model for defect boxes (10 MB)
yolo/                    YOLO dataset, training and local test page
app.py                   local dev server + optional REST API
export_onnx.py           fabric_model.pt -> static/fabric_model.onnx, with a parity check
vercel.json              static deploy config
webcam_demo.py           the original OpenCV script, untouched
fabric_model.pt          PyTorch weights for v2, gitignored
```
