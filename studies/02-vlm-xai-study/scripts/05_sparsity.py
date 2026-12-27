"""Stage 5 -- Metric 2: Sparsity. Was attention concentrated, or smeared everywhere?

For each baseline row, reads attention over the image-patch grid and computes the
Gini coefficient (primary, size-independent) and the share of attention mass
falling inside the model's own stated region (an honesty cross-check that needs
no masking at all).

Requires CUDA. Resumable: rerun the same command after any interruption.

    python scripts/05_sparsity.py --model qwen7b-4bit --resume
"""
import argparse
import ast
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY_ROOT / "src"))

from xai_vlm import config  # noqa: E402
from xai_vlm.metrics.sparsity import gini, mass_inside_region, region_area_fraction  # noqa: E402
from xai_vlm.runner import Guards, backend_device, manifest_sha256, run_stage  # noqa: E402

RESULT_FIELDS = [
    "image_id", "rule_id", "verdict", "attention_available", "gini",
    "mass_inside_region", "region_area_fraction", "latency_ms", "error",
]


def _parse_box(text: str):
    try:
        v = ast.literal_eval((text or "").strip())
        return tuple(float(x) for x in v) if len(v) == 4 else None
    except (ValueError, SyntaxError, TypeError):
        return None


def make_work_fn(backend, image_source, grid_dir=None, frame_fn=None):
    """One region row -> one sparsity result row.

    With `grid_dir`, each attention grid is also saved as
    <grid_dir>/<image_id>_<rule_id>.npy, so a later change to the regions can be
    re-scored without the GPU. Off by default: the frozen run saved none.
    """

    def work(row: dict) -> dict:
        out = {
            "image_id": row["image_id"], "rule_id": row["rule_id"],
            "verdict": row.get("verdict", ""), "attention_available": "",
            "gini": "", "mass_inside_region": "", "region_area_fraction": "",
            "latency_ms": "", "error": "",
        }

        image = image_source(row["image_id"])
        if image is None:
            out["error"] = "image not found"
            return out

        # The runner derives its latency guard from this field, and that guard is
        # the only detector for the silent shared-memory spill: peak VRAM here is
        # 7.29 GB against a 7.0 GB budget, and Windows serves the overflow from
        # system RAM at ~30x cost rather than raising OOM. Omitting it does not
        # disable the guard visibly -- it reports a healthy 0.0 s forever.
        started = time.perf_counter()

        # Legitimate: not every backend exposes attention. Recorded as
        # unavailable, never defaulted to zero -- a false "unfocused" reading.
        grid = backend.attention(image, row["rule_id"])

        # Timed before the early return: a backend that returns no attention has
        # still paid for the forward pass, and recording 0 ms there would drag
        # the median down and hide a real slowdown.
        out["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 1)

        if grid is None:
            out["attention_available"] = "False"
            return out
        out["attention_available"] = "True"
        out["gini"] = round(gini(grid), 4)
        if grid_dir is not None:
            import numpy as np
            np.save(Path(grid_dir) / f"{row['image_id']}_{row['rule_id']}.npy",
                    np.asarray(grid, dtype=np.float32))

        box = _parse_box(row.get("region", "")) if row.get("source") == "model" else None
        if box is not None:
            w = int(row.get("image_w") or 0)
            h = int(row.get("image_h") or 0)
            if w and h:
                # The frame the grid covers (frames.to_grid_frame): the photo, or
                # LLaVA-1.5's padded square. Identity for every frozen tier.
                fbox, fsize = frame_fn(box, (w, h)) if frame_fn else (box, (w, h))
                out["mass_inside_region"] = round(mass_inside_region(grid, fbox, fsize), 4)
                out["region_area_fraction"] = round(region_area_fraction(fbox, fsize), 4)
        return out

    return work


def _progress(summary: dict) -> None:
    g = summary["guards"]
    print(f"  {summary['done']:>6} done  {summary['skipped']:>6} skipped  "
          f"{summary['errors']:>4} errors  |  median {g.median_latency_s:.1f}s")


def stream_rows_in_dataset_order(work_rows, loader):
    by_image = defaultdict(list)
    for row in work_rows:
        by_image[row["image_id"]].append(row)
    for split in config.SPLITS:
        if not by_image:
            return
        for rec in loader(split=split, streaming=True):
            rows = by_image.pop(rec["image_id"], None)
            if not rows:
                continue
            image = rec["image"]
            image = image.convert("RGB") if hasattr(image, "convert") else image
            for row in rows:
                yield row, image
            if not by_image:
                return


def verify_coverage(work_rows, out_csv) -> int:
    wanted = {(r["image_id"], r["rule_id"]) for r in work_rows}
    out_csv = Path(out_csv)
    if not out_csv.exists():
        return len(wanted)
    with out_csv.open(newline="", encoding="utf-8") as fh:
        got = {(r["image_id"], r["rule_id"]) for r in csv.DictReader(fh)}
    return len(wanted - got)


def _summarise(out_csv: Path) -> None:
    rows = list(csv.DictReader(Path(out_csv).open(encoding="utf-8")))
    if not rows:
        print("no rows written")
        return
    available = [r for r in rows if r["attention_available"] == "True"]
    print("\n" + "=" * 66)
    print(f"attention available : {len(available)}/{len(rows)} "
          f"({len(available) / len(rows):.1%})")
    if available:
        ginis = sorted(float(r["gini"]) for r in available)
        n = len(ginis)
        print(f"Gini  median {ginis[n // 2]:.3f}   "
              f"p25 {ginis[int(n * .25)]:.3f}   p75 {ginis[int(n * .75)]:.3f}")
        withmass = [r for r in available if r["mass_inside_region"]]
        if withmass:
            masses = [float(r["mass_inside_region"]) for r in withmass]
            areas = [float(r["region_area_fraction"]) for r in withmass]
            print(f"mass-inside-region  median {sorted(masses)[len(masses)//2]:.3f}  "
                  f"(n={len(withmass)})")
            print(f"region area fraction  median {sorted(areas)[len(areas)//2]:.3f}  "
                  "-- the null for mass-inside-region under uniform attention")
    print(f"errors : {sum(1 for r in rows if r.get('error'))}")
    print("=" * 66)


# MEASURED IN A FULL RUN, not in a smoke run. Reading attention forces
# `output_attentions=True`, which makes transformers fall back from sdpa to the
# manual attention implementation, so a row here costs far more than a Stage 2
# answer.
#
# A 30-row smoke measured 15.4 / 13.8 / 16.0 s. The real median over the first
# 993 rows of the full run is 30.5 s (p25 23.4, p75 35.7, p90 38.8) -- nearly
# double. THE SMOKE RUN CANNOT CALIBRATE THIS STAGE, and not by accident: Qwen's
# CPU-side image preprocessing sits inside the timed call, and a 30-row smoke
# stops streaming the dataset almost immediately while a full run decodes
# parquet continuously alongside every inference. The short run measures a
# quieter machine than the long one. This is the same CPU-contention hypothesis
# left unresolved in runner.py's LATENCY_CEILING_S note.
MEASURED_MEDIAN_LATENCY_S = 30.5

# The runner's 25.0 s ceiling is 2.3x Stage 2's 9-11 s median. Against 30.5 s it
# is BELOW the healthy median and would abort immediately. The first value tried
# here, 37.0, was derived from the smoke's wrong 16 s and left only 1.2x headroom
# against a p90 of 38.8 s -- it would have aborted a healthy 35 h run on ordinary
# variation. M2 twice over: calibrate on the workload, and make sure the sample
# you calibrate on is the workload.
LATENCY_CEILING_S = 70.0


def make_guards() -> Guards:
    return Guards(latency_ceiling_s=LATENCY_CEILING_S)


def row_ok(out_row: dict) -> bool:
    """This stage's analog of "the reply parsed": attention actually came back.

    The default guard reads `verdict`, which this stage copies in from the
    regions CSV -- so it would grade Stage 3's output and pass on every row even
    if attention extraction failed for all of them.
    """
    return out_row.get("attention_available") == "True"


def grid_frame_fn(model: str):
    """None (the photo frame, every frozen tier) unless the tier's grid covers a
    padded square (norm1_padsq, LLaVA-1.5)."""
    from xai_vlm.frames import to_grid_frame
    conv = config.resolve_tier(model).box_convention
    return None if conv != "norm1_padsq" else (lambda box, size: to_grid_frame(conv, box, size))


def run(*, work_rows, backend, image_source, out_csv, state_json, fingerprint,
        resume, force_resume, checkpoint_every, rows=None, grid_dir=None,
        frame_fn=None) -> dict:
    return run_stage(
        rows if rows is not None else work_rows,
        make_work_fn(backend, image_source, grid_dir, frame_fn),
        Path(out_csv), Path(state_json), RESULT_FIELDS, fingerprint,
        resume=resume, force_resume=force_resume,
        checkpoint_every=checkpoint_every, progress_fn=_progress,
        guards=make_guards(), ok_fn=row_ok,
    )


def build_fingerprint(manifest_path, baseline_path, regions_path, model, seed, *,
                      device: str) -> dict:
    """Everything that, if changed, makes previously written rows incomparable."""
    return {
        "manifest_sha256": manifest_sha256(Path(manifest_path)),
        "baseline_sha256": manifest_sha256(Path(baseline_path)),
        "regions_sha256": manifest_sha256(Path(regions_path)),
        "model": model,
        "device": device,
        "compute_dtype": config.compute_dtype(model),
        "attention_impl_for_reading": config.ATTENTION_IMPL_FOR_READING,
        "max_pixels": config.MAX_PIXELS,
        "seed": seed,
        **config.region_frame_fingerprint(),
        **config.backend_fingerprint(model),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(config.MODEL_TIERS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force-resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--save-grids", action="store_true",
                    help="also save each attention grid under attention_grids_<model>/")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    res = config.RESULTS_DIR
    manifest = res / "sample_manifest.csv"
    baseline = res / f"baseline_{args.model}.csv"
    regions = res / f"regions_{args.model}.csv"
    for p in (manifest, baseline, regions):
        if not p.exists():
            print(f"missing {p}. Run the earlier stages first.", file=sys.stderr)
            return 1

    with regions.open(newline="", encoding="utf-8") as fh:
        work_rows = list(csv.DictReader(fh))
    if args.limit is not None:
        work_rows = work_rows[:args.limit]
    print(f"rows: {len(work_rows)}")

    out_csv = res / f"sparsity_{args.model}.csv"
    state_json = res / f"sparsity_{args.model}.state.json"
    from xai_pilot.data import load_construction_site
    from xai_vlm.backends.load import load_backend

    print(f"loading {args.model} ...")
    backend = load_backend(args.model)
    fingerprint = build_fingerprint(manifest, baseline, regions, args.model, args.seed,
                                    device=backend_device(backend))

    grid_dir = None
    if args.save_grids:
        grid_dir = res / f"attention_grids_{args.model}"
        grid_dir.mkdir(parents=True, exist_ok=True)

    cache: dict = {}

    def image_source(image_id):
        return cache.get(image_id)

    def rows_with_images():
        for row, image in stream_rows_in_dataset_order(work_rows, load_construction_site):
            cache.clear()
            cache[row["image_id"]] = image
            yield row

    summary = run(
        work_rows=work_rows, backend=backend, image_source=image_source,
        out_csv=out_csv, state_json=state_json, fingerprint=fingerprint,
        resume=args.resume, force_resume=args.force_resume,
        checkpoint_every=args.checkpoint_every, rows=rows_with_images(),
        grid_dir=grid_dir, frame_fn=grid_frame_fn(args.model),
    )
    print(f"\ndone={summary['done']}  skipped={summary['skipped']}  "
          f"errors={summary['errors']}")
    print(f"peak VRAM: {backend.peak_memory_gb():.2f} GB")

    missing = verify_coverage(work_rows, out_csv)
    if missing and args.limit is None:
        print(f"\nINCOMPLETE: {missing} rows never attempted. Rerun with --resume.",
              file=sys.stderr)

    _summarise(out_csv)
    if missing and args.limit is None:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
