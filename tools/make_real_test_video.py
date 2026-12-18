"""Create a visual review of real held-out model predictions."""

import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "experiments/greige_15_afid_continued"
OUT = ROOT / "output/real_test_video_frames"
OUT.mkdir(parents=True, exist_ok=True)
rows = list(csv.DictReader((RUN / "real_test_predictions.csv").open(encoding="utf-8")))
wrong = [r for r in rows if r["truth"] != r["prediction"]]
correct = [r for r in rows if r["truth"] == r["prediction"]]
pick = [next(r for r in correct if r["truth"] == label) for label in ("defect_free", "hole", "oil_stain", "knot")]
pick += [next(r for r in wrong if r["truth"] == label) for label in ("hole", "defect_free", "broken_pick", "neps")]
font_path = "C:/Windows/Fonts/arial.ttf"
bold_path = "C:/Windows/Fonts/arialbd.ttf"
title_font = ImageFont.truetype(bold_path, 44)
body_font = ImageFont.truetype(font_path, 29)
small_font = ImageFont.truetype(font_path, 23)


def base():
    im = Image.new("RGB", (1280, 720), "#101725")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1280, 12), fill="#53b7bd")
    return im, d


def save(im, n):
    im.save(OUT / f"frame_{n:02d}.png")


im, d = base()
d.text((70, 85), "Real textile image test", font=title_font, fill="white")
d.text((70, 175), "Latest 16-class greige model", font=body_font, fill="#c9d6e5")
d.text((70, 290), "352 held-out real photos", font=title_font, fill="#53b7bd")
d.text((70, 370), "331 correct  |  21 incorrect  |  94.0% accuracy", font=body_font, fill="white")
d.text((70, 600), "Archive images; no target-mill camera footage", font=small_font, fill="#a7b6c8")
save(im, 0)

for n, row in enumerate(pick, 1):
    im, d = base()
    source = Image.open(row["path"]).convert("RGB")
    source.thumbnail((650, 580))
    x, y = (680 - source.width) // 2 + 20, (720 - source.height) // 2
    im.paste(source, (x, y))
    d.rectangle((720, 75, 1215, 645), outline="#30465a", width=2)
    d.text((760, 110), "Model prediction", font=body_font, fill="#a7b6c8")
    good = row["truth"] == row["prediction"]
    d.text((760, 175), row["prediction"].replace("_", " ").title(), font=title_font,
           fill="#63d6a1" if good else "#ff998c")
    d.text((760, 285), "Actual label", font=body_font, fill="#a7b6c8")
    d.text((760, 345), row["truth"].replace("_", " ").title(), font=title_font, fill="white")
    d.text((760, 480), f"Confidence: {float(row['confidence']):.1%}", font=body_font, fill="#c9d6e5")
    d.text((760, 560), "Correct" if good else "Incorrect", font=body_font,
           fill="#63d6a1" if good else "#ff998c")
    d.text((32, 675), f"Example {n} of {len(pick)}  |  Held-out archive crop", font=small_font, fill="#a7b6c8")
    save(im, n)

im, d = base()
d.text((70, 80), "What the test tells us", font=title_font, fill="white")
for i, line in enumerate(("Hole: 173 / 189 correct", "Clean: 80 / 83 correct", "Oil stain: 74 / 74 correct",
                          "Broken pick and neps: 0 / 1 each", "16 holes were called broken ends")):
    d.text((80, 175 + i * 75), line, font=body_font, fill="#c9d6e5")
d.text((70, 610), "One or two examples cannot establish class reliability.", font=small_font, fill="#ffbf80")
save(im, len(pick) + 1)
print(f"Created {len(pick) + 2} frames in {OUT}")
