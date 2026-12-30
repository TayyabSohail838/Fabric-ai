"""Check whether magnified views help localize small openings in full frames."""
import json

import cv2

from compare_pinhole import open_model
from sqa_multi_holes import OUT, ROOT, DATASET, predict, read_image, review_candidates, summarize


def check():
    folder = OUT / "refined"
    detector = open_model(folder / "weights/best.onnx")
    review = open_model(ROOT / "static/spot_review.onnx")
    report = json.loads((folder / "sqa.json").read_text())
    for split in ("val", "test"):
        rows = [r for r in report[split]["predictions"] if r["kind"] == "full"]
        for row in rows:
            image = read_image(DATASET / "images" / split / row["file"])
            height,width = image.shape[:2]
            for y in (0,.44):
                for x in (0,.44):
                    tile = image[round(y*height):round((y+.56)*height),round(x*width):round((x+.56)*width)]
                    found = predict(detector,tile)
                    scores = review_candidates(review,cv2.resize(tile,(416,416)),[b for _,b in found])
                    for (conf,(a,b,c,d)), score in zip(found,scores):
                        row["new"].append([conf,[x+a*.56,y+b*.56,x+c*.56,y+d*.56]])
                        row["new_review"].append(score)
        if split == "val":
            options = []
            for cut in (.08,.12,.16,.22,.3):
                for minimum in (.35,.5,.65,.8):
                    counts = summarize(rows,"new",cut,minimum)["full"]
                    options.append((counts["found"]-counts["extra"]+.5*counts["matched50"],cut,minimum))
            _,cut,minimum = max(options)
        print(split,cut,minimum,summarize(rows,"new",cut,minimum),flush=True)
    (folder / "tiles.json").write_text(json.dumps(report))


if __name__ == "__main__":
    check()
