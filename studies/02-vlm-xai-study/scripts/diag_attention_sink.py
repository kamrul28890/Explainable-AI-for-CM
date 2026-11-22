"""Diagnostic: is a fixed attention sink behind the 32B rule_3 drop in Stage 5?

For each saved attention grid, find the single heaviest cell, report where it sits
and how much mass it holds, and re-score "attention beats the area null" with that
cell zeroed. Read-only; writes nothing.

    python scripts/diag_attention_sink.py --tier qwen32b-bf16 [--results results/scholar-a40-rf]
"""
from __future__ import annotations

import argparse
import ast
import collections
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xai_vlm.metrics.sparsity import _region_slice, mass_inside_region, region_area_fraction  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--results", default="results/scholar-a40-rf")
    a = ap.parse_args()
    res = Path(a.results)
    sp = pd.read_csv(res / f"sparsity_{a.tier}.csv", dtype={"image_id": str})
    rg = pd.read_csv(res / f"regions_{a.tier}.csv", dtype={"image_id": str})
    d = sp.merge(rg[["image_id", "rule_id", "region", "image_w", "image_h"]], on=["image_id", "rule_id"])
    d = d[d.mass_inside_region.notna() & d.region.notna()]

    cells, rows = collections.Counter(), []
    for r in d.itertuples():
        g = np.load(res / f"attention_grids_{a.tier}" / f"{r.image_id}_{r.rule_id}.npy").astype(float)
        g /= g.sum()
        i, j = np.unravel_index(g.argmax(), g.shape)
        cells[(int(i), int(j) - g.shape[1])] += 1  # column counted from the right edge
        box, size = ast.literal_eval(r.region), (int(r.image_w), int(r.image_h))
        rs, cs = _region_slice(g, box, size)
        m = mass_inside_region(g, box, size)
        # Must match the stored Stage 5 value, or this script is not scoring the same thing.
        assert abs(m - r.mass_inside_region) < 1e-3, (r.image_id, r.rule_id, m, r.mass_inside_region)
        null = region_area_fraction(box, size)
        g2 = g.copy()
        g2[i, j] = 0.0
        rows.append((r.rule_id, m > null, mass_inside_region(g2, box, size) > null,
                     rs.start <= i < rs.stop and cs.start <= j < cs.stop, g[i, j]))

    o = pd.DataFrame(rows, columns=["rule", "beats", "beats_without_peak", "peak_inside_region", "peak_mass"])
    print(f"{a.tier}: {len(o)} rows with a region")
    print("heaviest cell (row, col from right edge):", cells.most_common(3))
    print(f"mass in heaviest cell: median {o.peak_mass.median():.3f}  p25 {o.peak_mass.quantile(.25):.3f}")
    print(o.groupby("rule")[["beats", "beats_without_peak", "peak_inside_region"]].mean().round(3).to_string())
    print(f"pooled: beats {o.beats.mean():.3f} -> without heaviest cell {o.beats_without_peak.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
