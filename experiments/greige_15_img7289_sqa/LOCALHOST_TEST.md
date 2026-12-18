# Visible localhost browser test — 18 December 2026

Browser test used the official `@playwright/mcp` server with a headed Microsoft Edge window. The local six-class app ran at `http://localhost:8000/`. The separate retrained 16-class checkpoint preview ran at `http://localhost:8002/` with `GREIGE_RUN=experiments/greige_15_img7289_sqa`.

## App on port 8000

- Page title `Fabric Inspection` loaded.
- Main and experimental ONNX assets returned HTTP 200. Experimental model reached `ready`.
- `Locate 3×3` and `Full frame` changed to checked when clicked through visible labels.
- Browser console reported zero errors and zero warnings after the control test.
- No live camera frame was available in the automated browser. No capture was made or uploaded.
- This app still serves `static/greige_16.onnx`, the earlier experimental model; it does not serve the new SQA checkpoint.

## Retrained checkpoint preview on port 8002

The visible page accepted three JPEGs made from the shared `IMG_7289` frame at 9.5 seconds. Each browser upload sent `POST /predict` and received HTTP 200. After adding an inline favicon, the console reported zero errors and warnings.

| Input | Visible content | Top prediction |
| --- | --- | --- |
| `opening_frame020.jpg` | 1300 × 1300 crop containing the large opening | **oil stain, 100.0%** |
| `opening_edge_frame020.jpg` | 256 × 256 crop across the opening edge | **oil stain, 96.9%** |
| `plain_frame020.jpg` | 1300 × 1300 plain-looking fabric crop | defect free, 70.1% |

The opening's meaning remains unconfirmed: it may be a deliberate cut. Regardless, these results show that this checkpoint does not reliably identify a visible opening as a hole in the browser preview. Do not deploy it for hole detection. The browser test checks that the page and API function and exposes this model error; it is not an accuracy estimate from independently labeled fabric rolls.
