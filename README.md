# Fabric Inspection

A browser-based fabric defect detector. Point a camera at cloth, get a classification per
frame — live or one capture at a time — with a session log you can export.

**The model runs on the device, in the browser.** Live video never leaves the machine and
there is no inference server, so the whole thing deploys as static files.

**Captures can leave the machine.** If Supabase is set up (`static/supabase-config.js`), each
capture sends its image, result, settings, time, any "Cloth is" label, and random IDs for the
browser and session. The page says so above the capture log. Without Supabase, captures stay
in the page.

Replaces the OpenCV desktop window in `webcam_demo.py`, which is kept as-is for reference.

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Use a virtual environment for this: `requirements.txt` needs Pillow 13 or newer (older
versions have known security holes), and some packages, such as Streamlit 1.58, need an
older one. With the project's `.venv` on Windows, run `.venv\Scripts\python.exe app.py`.

Opens `http://localhost:8000/`. `app.py` serves `static/` at the root, which is the same
layout a static host sees, so local and deployed behave identically.

Useful flags:

| Flag | What it does |
| --- | --- |
| `--port 8000` | Port to serve on. |
| `--host 0.0.0.0` | Serve to other devices on the network. |
| `--https` | Self-signed TLS, so phones and tablets can use their camera. |
| `--no-open` | Don't launch a browser. |

Browsers only hand over a camera on `localhost` or over HTTPS. To inspect with a phone:

```bash
python app.py --host 0.0.0.0 --https
```

then open the printed `https://<your-ip>:8000/` address and accept the certificate warning.

## Deploy

The site is static — `static/` is the whole deployment. On Vercel it is already configured
by `vercel.json` (`outputDirectory: static`, no build step); push and it deploys.

**Do not let Vercel build `app.py`.** Vercel auto-detects FastAPI and will try to bundle it
into a serverless function, which pulls in PyTorch and its CUDA wheels — about 5.3 GB against
a 250 MB function limit, so the build fails. `.vercelignore` keeps the Python files out of
the upload to stop that detection. The same static output works on Netlify, Cloudflare Pages
or GitHub Pages.

If you ever do want the Python API deployed, it needs a container host (Render, Railway,
Fly.io, Hugging Face Spaces) — not a serverless function platform.

## Using it

- **Scan live** — runs continuously, smoothing results over time so the verdict doesn't
  flicker. Press `L`.
- **Capture** — one frame, always flip-averaged, added to the log. Press `Space`.
- **Locate 3×3** — also scores nine tiles of the aperture so you can see *where* in the
  window the defect reads. Press `G`.
- **Flip average** — averages the prediction over horizontal and vertical mirrors. Slower,
  steadier, and appropriate for woven fabric where a defect looks the same mirrored.
- **Full frame** — sends the whole visible frame instead of the centre aperture.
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

`fabric_model.pt` is a MobileNetV3-small, fine-tuned from ImageNet weights on six classes,
`['defect_free', 'hole', 'horizontal', 'lines', 'stain', 'verticle']` (order is fixed).
The current version, v2, was also trained on synthetic images, but these scores use only real
images from source photos kept out of training:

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

### Retraining

The dataset archives go in the repo root; the generated crops go in `data/` (gitignored).

1. `python tools/build_dataset.py --out data/_all` crops every mapped box or polygon.
2. `python tools/split_dataset.py --src data/_all --out data` splits 80/15/5 by source photo.
3. `python tools/train.py --arch mobilenet_v3_small --classes defect_free hole horizontal lines stain verticle --epochs 15 --lr 5e-4`
   keeps the epoch with the best val macro-F1 in `data/fabric_model.pt`. Copy it over
   `fabric_model.pt`.
4. `python export_onnx.py` regenerates `static/fabric_model.onnx` and refuses to write a
   graph that drifts from PyTorch by more than 1e-5.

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
static/fabric_model.onnx the deployed model (v2, 6.1 MB)
app.py                   local dev server + optional REST API
export_onnx.py           fabric_model.pt -> static/fabric_model.onnx, with a parity check
vercel.json              static deploy config
webcam_demo.py           the original OpenCV script, untouched
fabric_model.pt          PyTorch weights for v2, gitignored
```
