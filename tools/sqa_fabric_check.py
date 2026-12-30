"""Summarize the two browser checks without equating a defect verdict to a matched box."""
import json
from html import escape
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / 'data/fabric_check'


def match(row, threshold, pins=True):
    pending = row.get("holes", []).copy()
    matches = extra = 0
    for item in row["boxes"]:
        if item["label"] != "Hole" and not (pins and item["label"] == "Pinhole"):
            continue
        a,b,c,d = item["box"]
        def iou(box):
            x,y,u,v = box
            overlap = max(0, min(c,u)-max(a,x))*max(0, min(d,v)-max(b,y))
            return overlap / max(1e-10,(u-x)*(v-y)+(c-a)*(d-b)-overlap)
        nearest = max(pending, key=iou, default=None)
        if nearest and iou(nearest) >= threshold:
            matches += 1
            pending.remove(nearest)
        else:
            extra += 1
    return matches, extra


def gallery(rows):
    """Local report. Reference photos stay in the ignored dataset directories."""
    cards = []
    for r in rows:
        label = r["labels"][0].lower()
        group = "garment" if r["source"] == "garment" else "archive"
        name = escape(label.replace("_", " "))
        verdict = escape(r["verdict"].replace("_", " "))
        image = escape(r["image"])
        marks = [b for b in r["boxes"] if b["label"] in ("Hole","Pinhole")]
        def rectangle(box, style):
            a,b,c,d = box
            return (f'<i class="{style}" style="left:{100*a:.3f}%;top:{100*b:.3f}%;'
                    f'width:{100*(c-a):.3f}%;height:{100*(d-b):.3f}%"></i>')
        overlay = "".join(rectangle(b["box"], b["label"]) for b in marks)
        truth = "".join(rectangle(b, "truth") for b in r.get("holes", []))
        missed = group == "garment" and match(r,.25)[0] < len(r["holes"])
        clean = label == "defect_free"
        filters = [group]
        if missed:
            filters.append("missed")
        if clean and marks:
            filters.append("extra")
        if label == "hole":
            filters.append("hole")
        cards.append(f'''<article class="{' '.join(filters)}">
        <a href="../../{image}"><div><img loading="lazy" alt="{name}" src="../../{image}">{overlay}{truth}</div></a>
        <h2>{group} #{r['index']} · {name}</h2>
        <p>Main verdict &nbsp; <strong>{verdict}</strong></p>
        <p>{len(marks)} hole or pinhole marks</p></article>''')
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Fabric inspection review</title>
<style>
body{font:16px system-ui;background:#f4f3ef;color:#142b40;margin:4vw auto;width:min(94%,1200px)}
h1{letter-spacing:-.04em}h2{font-size:16px;text-transform:capitalize}
select{font:inherit;padding:8px}main{margin-top:22px;display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr))}
article{padding:14px;background:white;border:1px solid #ddd;border-radius:8px}article p{margin:.35em 0}
a{display:grid;place-items:center;height:255px;background:#182531}div{position:relative}
img{display:block;max-height:255px;max-width:100%}i{position:absolute;box-sizing:border-box;outline:2px solid #ff5555}
i.truth{outline:3px solid #00efac}i.Pinhole{outline:2px dashed #ffe256}
body:has(#hide:checked) i:not(.truth){display:none}
</style><h1>Fabric inspection review</h1>
<p>Original photos with the updated detector. Green outlines show annotated garment holes.
Red shows hole detections and dashed yellow shows optional pinhole marks. Archive crops have class labels only.</p>
<p>Button and sewing defects are outside the main classifier's six classes. Click an image to open the original.</p>
<select aria-label="Filter photos"><option value="all">All samples</option><option value="garment">Garments</option>
<option value="archive">Fabric archive</option><option value="hole">Labeled holes</option>
<option value="missed">Garments with missed holes</option><option value="extra">Clean fabric with hole marks</option></select>
 &nbsp; <label><input type="checkbox" id="hide"> Hide predictions</label> &nbsp; <output></output>
<main>""" + "".join(cards) + """</main>
<p>Garments from Islam et al., Fabric Defect v1, CC BY 4.0, doi:10.17632/y62b4pfyz2.1.
Archive sources are listed in the project README. Local evaluation only.</p>
<script>const filter=document.querySelector('select');
function update(){let count=0;for(const card of document.querySelectorAll('article')){
card.hidden=filter.value!=='all'&&!card.classList.contains(filter.value);if(!card.hidden)count++}
document.querySelector('output').textContent=count+' photos'}
filter.onchange=update;update()</script></html>"""
    (folder / "review.html").write_text(page,encoding="utf-8")


def summarize(rows):
    for source in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == source]
        print(source,len(group),"adjusted",sum(r.get("corrected",False) for r in group))
        if source != "archive":
            for pins in (False, True):
                at25 = [match(r,.25,pins) for r in group]
                print("  pins",pins,"matched",sum(m for m,e in at25),"/",sum(len(r["holes"]) for r in group),
                      "extra",sum(e for m,e in at25),"at50",sum(match(r,.5,pins)[0] for r in group))
        for label in sorted({r["labels"][0] for r in group}):
            subset = [r for r in group if r["labels"][0]==label]
            if source == "garment" and label != "Hole":
                continue
            print(" ",label,len(subset),"exact",sum(r["verdict"]==label.lower() for r in subset),
                  "defect",sum(r["state"]=="defect" for r in subset),
                  "unsure",sum(r["state"]=="uncertain" for r in subset),
                  "hole marks on",sum(sum(match(r,.25))>0 for r in subset))


if __name__ == "__main__":
    sets = {}
    for name in ("browser-baseline","browser","dim-baseline","dim"):
        path = folder/(name+".json")
        if path.exists():
            rows = json.loads(path.read_text())
            sets[name] = rows
            print(name,len(rows))
            summarize(rows)
    for name in ("dim","browser"):
        if name in sets and name+"-baseline" in sets:
            assert [r["image"] for r in sets[name]] == [r["image"] for r in sets[name+"-baseline"]]
    if "browser" in sets:
        gallery(sets["browser"])
