"""Attention-sink probe (secondary analysis, 2026-11-22). Needs the GPU.

For every image size in the sample, read the model's attention grid on four
content-free images (uniform grey, three seeded uniform-noise images) for all four
rule questions, average the 16 normalised grids, and mark as sinks the cells above
SINK_FACTOR x uniform. Nothing in the scored images decides what a sink is.

    python scripts/22_sink_probe.py --model qwen32b-bf16
writes attention_sinks_<model>.json into the results tree.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xai_vlm import config, rules  # noqa: E402
from xai_vlm.metrics.sparsity import SINK_FACTOR, find_sinks  # noqa: E402

PROBES = ("gray128", "noise0", "noise1", "noise2")


def probe_images(size: tuple[int, int]) -> list[tuple[str, Image.Image]]:
    w, h = size
    out = [("gray128", Image.new("RGB", (w, h), (128, 128, 128)))]
    for seed in range(3):
        px = np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        out.append((f"noise{seed}", Image.fromarray(px, "RGB")))
    return out


def probe(backend, sizes, factor: float = SINK_FACTOR) -> dict:
    # One size per grid shape: a sink is a grid position, and the shape is read
    # from the processor alone. All 135 sizes cost the 32B more than 4 h (job 494493).
    first: dict[str, tuple[int, int]] = {}
    for size in sorted(set(sizes)):
        first.setdefault("x".join(map(str, backend.patch_grid(Image.new("RGB", size)))), size)
    by_shape: dict[str, list[np.ndarray]] = {}
    for key, size in first.items():
        for _, img in probe_images(size):
            for rule_id in rules.RULE_IDS:
                g = backend.attention(img, rule_id)
                if g is None:
                    raise RuntimeError(f"attention unavailable at size {size}")
                if "x".join(map(str, g.shape)) != key:
                    raise RuntimeError(f"size {size}: predicted {key}, measured "
                                       f"{'x'.join(map(str, g.shape))}; patch_grid is wrong")
                by_shape.setdefault("x".join(map(str, g.shape)), []).append(g)
    shapes, max_ratio = {}, {}
    for key, grids in by_shape.items():
        mean = np.mean([g / g.sum() for g in grids], axis=0)
        shapes[key] = [list(c) for c in find_sinks(grids, factor)]
        max_ratio[key] = round(float(mean.max() * mean.size), 2)
    return {"factor": factor, "probes": list(PROBES), "shapes": shapes, "max_ratio": max_ratio,
            "n_grids": {k: len(v) for k, v in by_shape.items()},
            "sizes": {k: list(v) for k, v in first.items()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(config.MODEL_TIERS))
    args = ap.parse_args()
    regions = config.RESULTS_DIR / f"regions_{args.model}.csv"
    with regions.open(newline="", encoding="utf-8") as fh:
        sizes = {(int(r["image_w"]), int(r["image_h"])) for r in csv.DictReader(fh)}
    print(f"{len(sizes)} image sizes in the sample: {sorted(sizes)}")

    from xai_vlm.backends.load import load_backend
    from xai_vlm.runner import backend_device
    backend = load_backend(args.model)
    out = {"model": args.model, "device": backend_device(backend), **probe(backend, sizes)}
    path = config.RESULTS_DIR / f"attention_sinks_{args.model}.json"
    path.write_bytes((json.dumps(out, indent=2) + "\n").encode("utf-8"))
    for key, cells in out["shapes"].items():
        print(f"grid {key}: {len(cells)} sink cell(s) {cells}  max cell = {out['max_ratio'][key]}x uniform")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
