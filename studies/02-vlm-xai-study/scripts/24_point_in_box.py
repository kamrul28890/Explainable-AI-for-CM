"""Point inside the annotated box: the explanation metric for a model that states a
point instead of a box (Molmo, convention point100; roster D4). CPU only.

A YES answer to a hazard question whose rule has an annotated box is scored: the
stated point (percent of the image) is inside any of that rule's boxes, outside all
of them, or not stated (NONE or unreadable). Not stated is counted apart, never as
outside, the same split Stage 10 keeps between scored and undefined.

    python scripts/24_point_in_box.py --model molmo-7b

writes point_in_box_<model>.csv into the results tree and prints the rates.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xai_vlm import config  # noqa: E402
from xai_vlm.frames import point_from_reply  # noqa: E402

FIELDS = ["image_id", "rule_id", "point_x", "point_y", "outcome"]


def score(baseline: list[dict], annotations: dict) -> list[dict]:
    """One row per YES answer whose rule has an annotated box: inside / outside / no point."""
    out = []
    for r in baseline:
        boxes = (annotations.get(r["image_id"], {}).get(r["rule_id"]) or {}).get("bounding_box") or []
        if r.get("verdict") != "YES" or not boxes:
            continue
        p = point_from_reply(r.get("raw_text", ""))
        if p is None:
            outcome = "no point"
        else:
            inside = any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in boxes)
            outcome = "inside" if inside else "outside"
        out.append({"image_id": r["image_id"], "rule_id": r["rule_id"],
                    "point_x": "" if p is None else p[0], "point_y": "" if p is None else p[1],
                    "outcome": outcome})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="molmo-7b")
    args = ap.parse_args()
    res = config.RESULTS_DIR
    baseline = list(csv.DictReader((res / f"baseline_{args.model}.csv").open(encoding="utf-8")))
    spec = importlib.util.spec_from_file_location("s10", ROOT / "scripts" / "10_explanation_correctness.py")
    s10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s10)
    from xai_pilot.data import load_construction_site
    rows = score(baseline, s10.load_annotations(load_construction_site, {r["image_id"] for r in baseline}))
    out = res / f"point_in_box_{args.model}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    stated = [r for r in rows if r["outcome"] != "no point"]
    print(f"{args.model}: {len(rows)} YES answers with an annotated box; point stated on {len(stated)}")
    if stated:
        print(f"point inside the annotated box: {sum(r['outcome'] == 'inside' for r in stated) / len(stated):.1%}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
