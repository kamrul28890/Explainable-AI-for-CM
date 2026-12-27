"""Which unit does a model state REGION in? Score the raw REGION numbers against
the annotated boxes under each candidate convention (CPU, no GPU).
usage: python diag_box_convention.py <results_dir> <model> ..."""
import csv, re, sys
from pathlib import Path

sys.path.insert(0, "src"); sys.path.insert(0, "../../pilot/src")
from xai_vlm.metrics.geometry import max_iou  # noqa: E402

sys.path.insert(0, "scripts")
import importlib  # noqa: E402
s10 = importlib.import_module("10_explanation_correctness")
from xai_pilot.data import load_construction_site  # noqa: E402

NUM = re.compile(r"REGION:\s*\(?\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)")


def candidates(a, b, c, d, w, h):
    yield "norm1000 xyxy", (a / 1000, b / 1000, c / 1000, d / 1000)
    yield "orig px xyxy", (a / w, b / h, c / w, d / h)
    yield "448px xyxy", (a / 448, b / 448, c / 448, d / 448)
    yield "norm1000 xywh", (a / 1000, b / 1000, (a + c) / 1000, (b + d) / 1000)
    yield "norm1000 yxyx", (b / 1000, a / 1000, d / 1000, c / 1000)


res, models = Path(sys.argv[1]), sys.argv[2:]
rows = {m: list(csv.DictReader((res / f"baseline_{m}.csv").open(encoding="utf-8"))) for m in models}
dims = {m: {(r["image_id"], r["rule_id"]): (int(r["image_w"]), int(r["image_h"]))
            for r in csv.DictReader((res / f"regions_{m}.csv").open(encoding="utf-8"))} for m in models}
ann = s10.load_annotations(load_construction_site, {r["image_id"] for m in models for r in rows[m]})
for m in models:
    scores, n, inverted, area = {}, 0, 0, []
    for r in rows[m]:
        if r["verdict"] != "YES":
            continue
        boxes = (ann.get(r["image_id"], {}).get(r["rule_id"]) or {}).get("bounding_box") or []
        g = NUM.search(r["raw_text"])
        if not boxes or not g:
            continue
        a, b, c, d = map(float, g.groups())
        n += 1
        inverted += (c < a or d < b)
        area.append((c - a) * (d - b) / 1e6)
        w, h = dims[m][(r["image_id"], r["rule_id"])]
        for name, box in candidates(a, b, c, d, w, h):
            v = max_iou(box, [tuple(x) for x in boxes]) if box[2] > box[0] and box[3] > box[1] else 0.0
            scores.setdefault(name, []).append(v)
    area.sort()
    hum = sorted((x[2] - x[0]) * (x[3] - x[1]) for e in ann.values() for k, v in e.items()
                 if k.startswith("rule_") for x in v["bounding_box"])
    print(f"== {m}: n={n} YES rows with an annotated box; x1<x0 or y1<y0 in {inverted}; "
          f"median norm1000 area {area[len(area)//2]:.4f} (annotated median {hum[len(hum)//2]:.4f})")
    for name, v in scores.items():
        print(f"  {name:16s} mean IoU {sum(v)/len(v):.3f}   IoU>=0.3 {sum(x >= .3 for x in v)/len(v):.1%}")
    # A model that mixes orders shows many rows only the swapped reading hits.
    xy, yx = scores["norm1000 xyxy"], scores["norm1000 yxyx"]
    print(f"  hit only as xyxy {sum(a >= .3 > b for a, b in zip(xy, yx))}, only as yxyx "
          f"{sum(b >= .3 > a for a, b in zip(xy, yx))}, both {sum(min(a, b) >= .3 for a, b in zip(xy, yx))}")
