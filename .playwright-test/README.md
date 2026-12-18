# Local browser checks

These scripts use the official Playwright MCP server and a headed Microsoft Edge window.

1. Install the test dependencies: `npm install --prefix .playwright-test`.
2. Start the main app: `.venv\Scripts\python.exe app.py --no-open --port 8000`.
3. Run `node .playwright-test\run.mjs` to check the main UI.
4. For the retrained checkpoint, set `GREIGE_RUN=experiments/greige_15_img7289_sqa`, start `tools/greige_preview_server.py --port 8002`, run `.venv\Scripts\python.exe .playwright-test\make_crops.py`, then `node .playwright-test\preview.mjs`.

Set `HEADLESS=1` to hide the browser or `SHOW_FOR_MS=60000` to leave it open for one minute after the checks. The preview intentionally reports the model's predictions without asserting that the circular opening is a true defect.
