"""Sink-corrected Stage 5 scores (secondary analysis, 2026-11-22). CPU only.

Re-scores every saved attention grid with the probe's sink cells removed from both
the mass and the area null (attention_sinks_<model>.json, scripts/22_sink_probe.py).
Before scoring, it checks that the unmodified grid reproduces the stored Stage 5
value on every row, so the two files are about the same grids. A grid whose shape
the probe never saw is left blank and counted, never borrowed from another shape.

    python scripts/23_sink_corrected.py --model qwen32b-bf16
writes sparsity_sinkfree_<model>.csv into the results tree.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xai_vlm import config  # noqa: E402
from xai_vlm.frames import to_grid_frame  # noqa: E402
from xai_vlm.metrics.sparsity import (  # noqa: E402
    _region_slice,
    mass_inside_region,
    mass_inside_region_sinkfree,
    region_area_fraction_sinkfree,
)

FIELDS = ["image_id", "rule_id", "mass_inside_region", "region_area_fraction",
          "n_sink_cells", "sink_inside"]


def score_rows(grid_dir: Path, regions: list[dict], sparsity: list[dict], sinks: dict,
               convention: str = "input_px"):
    """(rows, n_unknown_shape). Only rows Stage 5 scored against a region, in the
    frame the grid covers (frames.to_grid_frame), as Stage 5 scored them."""
    region_of = {(r["image_id"], r["rule_id"]): r for r in regions}
    rows, n_unknown = [], 0
    for sp in sparsity:
        if sp.get("mass_inside_region", "") in ("", "nan", None):
            continue
        reg = region_of[(sp["image_id"], sp["rule_id"])]
        box, size = to_grid_frame(convention, ast.literal_eval(reg["region"]),
                                  (int(reg["image_w"]), int(reg["image_h"])))
        g = np.load(grid_dir / f"{sp['image_id']}_{sp['rule_id']}.npy").astype(float)
        stored = float(sp["mass_inside_region"])
        assert abs(mass_inside_region(g, box, size) - stored) < 1e-4, (
            f"{sp['image_id']} {sp['rule_id']}: grid gives {mass_inside_region(g, box, size)}, "
            f"Stage 5 stored {stored} -- not the grids Stage 5 scored")
        key = "x".join(map(str, g.shape))
        row = {"image_id": sp["image_id"], "rule_id": sp["rule_id"]}
        if key not in sinks["shapes"]:
            n_unknown += 1
            rows.append({**row, "mass_inside_region": "", "region_area_fraction": "",
                         "n_sink_cells": "", "sink_inside": ""})
            continue
        cells = [tuple(c) for c in sinks["shapes"][key]]
        rs, cs = _region_slice(g, box, size)
        rows.append({**row,
                     "mass_inside_region": round(mass_inside_region_sinkfree(g, box, size, cells), 4),
                     "region_area_fraction": round(region_area_fraction_sinkfree(g.shape, box, size, cells), 4),
                     "n_sink_cells": len(cells),
                     "sink_inside": any(rs.start <= r < rs.stop and cs.start <= c < cs.stop
                                        for r, c in cells)})
    return rows, n_unknown


def _read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(config.MODEL_TIERS))
    args = ap.parse_args()
    res, m = config.RESULTS_DIR, args.model
    sinks = json.loads((res / f"attention_sinks_{m}.json").read_text(encoding="utf-8"))
    rows, n_unknown = score_rows(res / f"attention_grids_{m}", _read(res / f"regions_{m}.csv"),
                                 _read(res / f"sparsity_{m}.csv"), sinks,
                                 config.resolve_tier(m).box_convention)
    out = res / f"sparsity_sinkfree_{m}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    scored = [r for r in rows if r["mass_inside_region"] != ""]
    beats = sum(r["mass_inside_region"] > r["region_area_fraction"] for r in scored)
    print(f"{m}: {len(rows)} rows, {len(scored)} scored, {n_unknown} with a grid shape the probe never saw")
    if scored:
        print(f"sink-free attention beats the sink-free null: {beats / len(scored):.1%}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
