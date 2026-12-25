"""Placebo-mask control for Metric 1 (advisor review 2026-12-21).

The artefact floor is a weak control: it comes from other rows, runs NO -> YES and is
drawn from near-miss NO answers. This control removes all three. On every baseline-YES
row that Stage 4 black-masked, black out a random region of the SAME size placed so that
its patch-snapped extent overlaps neither the stated region nor any annotated hazard on
the image, and ask again. Stated-region flips vs placebo flips on the same rows are then
compared pair by pair (scripts/25_cross_model.py, McNemar).

The run must match the tier's Stage 4 run, so it refuses to start unless its fingerprint
equals the one in descriptive_accuracy_<model>.state.json (same baseline, regions,
backend, environment and generation settings).

    python scripts/26_placebo_mask.py --model glm41v-9b --resume
"""
import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY_ROOT / "src"))

from xai_vlm import config  # noqa: E402
from xai_vlm.masking import snap_to_patch_grid  # noqa: E402
from xai_vlm.metrics.descriptive_accuracy import is_flip  # noqa: E402
from xai_vlm.runner import Guards, backend_device, run_stage, tagged_paths  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage4", STUDY_ROOT / "scripts" / "04_descriptive_accuracy.py")
stage4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage4)

RESULT_FIELDS = ["image_id", "rule_id", "baseline_verdict", "region", "placebo", "placebo_snapped",
                 "n_avoid", "status", "verdict_placebo", "flip_placebo", "latency_ms_placebo",
                 "verdict_black_rerun", "error"]
# status, not error: run_stage overwrites a returned "error" with the exception text ("").
# Stage 4 fingerprint keys a placebo run must reproduce. Not masking_methods (one method
# here) and not device, which is only known once the model is loaded (checked after).
SKIP = {"masking_methods", "device"}


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_placebo(box, size, avoid, rng: random.Random, block: int = 28):
    """A box the size of `box` (clamped to the image), drawn uniformly from every
    block-aligned position whose snapped extent overlaps neither the snapped `box` nor
    any snapped box in `avoid`. Exhaustive, so None means no such position exists
    (a region too large or too central to move off itself and the hazards)."""
    W, H = size
    x0, y0, x1, y1 = max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3])
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return None
    blocked = [snap_to_patch_grid(b, size, block=block) for b in [(x0, y0, x1, y1), *avoid]]
    free = []
    for py in range(0, int(H - h) + 1, block):
        for px in range(0, int(W - w) + 1, block):
            cand = (float(px), float(py), px + w, py + h)
            if not any(_overlaps(snap_to_patch_grid(cand, size, block=block), b) for b in blocked):
                free.append(cand)
    return rng.choice(free) if free else None


def row_rng(seed: int, image_id: str, rule_id: str) -> random.Random:
    """One reproducible stream per row, independent of row order and resumes."""
    return random.Random(f"{seed}:{image_id}:{rule_id}")


def annotated_boxes(rec: dict, size) -> list:
    """Every annotated violation box on the image, any rule, in pixels."""
    W, H = size
    out = []
    for i in range(1, 5):
        v = rec.get(f"rule_{i}_violation") or {}
        for b in v.get("bounding_box") or []:
            if len(b) == 4:
                out.append((b[0] * W, b[1] * H, b[2] * W, b[3] * H))
    return out


def stage4_fingerprint(res: Path, model: str) -> dict:
    return json.loads((res / f"descriptive_accuracy_{model}.state.json").read_text(encoding="utf-8"))


def mismatches(mine: dict, theirs: dict) -> list[str]:
    keys = (set(mine) | set(theirs)) - SKIP
    return sorted(k for k in keys if mine.get(k) != theirs.get(k))


def make_work_fn(backend, context, seed: int, block: int, rerun_stated: int = 0):
    """rerun_stated: re-mask the STATED region on the first N rows too, so a validation run
    shows this setup reproduces Stage 4's black-out verdicts."""
    left = [rerun_stated]

    def work(row: dict) -> dict:
        out = dict.fromkeys(RESULT_FIELDS, "")
        out.update(image_id=row["image_id"], rule_id=row["rule_id"],
                   baseline_verdict=row["verdict"], region=row["region"])
        image, avoid = context.get(row["image_id"], (None, None))
        box = stage4._parse_box(row["region"])
        if image is None or box is None:
            out["status"] = "image not found" if image is None else "unparseable region"
            return out
        out["n_avoid"] = len(avoid)
        placebo = place_placebo(box, image.size, avoid, row_rng(seed, row["image_id"], row["rule_id"]), block)
        if placebo is None:
            out["status"] = "no placement"
            return out
        out["placebo"] = str(tuple(round(v, 1) for v in placebo))
        out["placebo_snapped"] = str(snap_to_patch_grid(placebo, image.size, block=block))
        ans = backend.answer_masked(image, row["rule_id"], placebo, method="black")
        out["verdict_placebo"] = ans.verdict or ""
        out["flip_placebo"] = is_flip(row["verdict"], out["verdict_placebo"])
        out["latency_ms_placebo"] = ans.latency_ms
        out["status"] = "placed"
        if left[0] > 0:
            left[0] -= 1
            out["verdict_black_rerun"] = backend.answer_masked(image, row["rule_id"], box, method="black").verdict or ""
        return out
    return work


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=sorted(config.MODEL_TIERS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force-resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rerun-stated", type=int, default=0,
                    help="validation: also re-mask the stated region on the first N rows")
    args = ap.parse_args()

    res = config.RESULTS_DIR
    manifest, baseline, regions = (res / "sample_manifest.csv", res / f"baseline_{args.model}.csv",
                                   res / f"regions_{args.model}.csv")
    s4_csv = res / f"descriptive_accuracy_{args.model}.csv"
    for p in (manifest, baseline, regions, s4_csv):
        if not p.exists():
            print(f"missing {p}", file=sys.stderr)
            return 1

    methods = stage4.methods_for(args.model)
    theirs = stage4_fingerprint(res, args.model)
    mine = stage4.build_fingerprint(manifest, baseline, regions, args.model, args.seed,
                                    device=theirs.get("device", ""), methods=methods)
    bad = mismatches(mine, theirs)
    if bad:
        print("fingerprint differs from the Stage 4 run on: " + ", ".join(
            f"{k} (here {mine.get(k)!r}, Stage 4 {theirs.get(k)!r})" for k in bad), file=sys.stderr)
        return 2

    # The rows Stage 4 black-masked with a YES baseline: the pairs to compare.
    with s4_csv.open(newline="", encoding="utf-8") as fh:
        done = {(r["image_id"], r["rule_id"]) for r in csv.DictReader(fh)
                if r["baseline_verdict"] == "YES" and r["flip_black"] in ("True", "False")}
    with regions.open(newline="", encoding="utf-8") as fh:
        work_rows = [r for r in stage4.maskable_rows(list(csv.DictReader(fh)))
                     if r["verdict"] == "YES" and (r["image_id"], r["rule_id"]) in done]
    if args.limit is not None:
        work_rows = work_rows[:args.limit]
    print(f"placebo rows: {len(work_rows)} (baseline YES, black-masked in Stage 4)")

    from xai_pilot.data import load_construction_site
    from xai_vlm.backends.load import load_backend

    print(f"loading {args.model} ...")
    backend = load_backend(args.model)
    if backend_device(backend) != theirs.get("device"):
        print(f"device {backend_device(backend)!r} is not Stage 4's {theirs.get('device')!r}", file=sys.stderr)
        return 2
    adapter = getattr(backend, "adapter", None)
    block = adapter.mask_block() if adapter is not None else 28
    print(f"mask block {block} px, placebo uniform over free block-aligned positions, seed {args.seed}")

    context: dict = {}

    def rows_with_images():
        by_image: dict = {}
        for r in work_rows:
            by_image.setdefault(r["image_id"], []).append(r)
        for split in config.SPLITS:
            for rec in load_construction_site(split=split, streaming=True):
                rows = by_image.pop(rec["image_id"], None)
                if not rows:
                    continue
                image = rec["image"].convert("RGB")
                context.clear()
                context[rec["image_id"]] = (image, annotated_boxes(rec, image.size))
                yield from rows
                if not by_image:
                    return

    out_csv, state_json = tagged_paths(res, f"placebo_mask_{args.model}", None)
    fingerprint = {**mine, "device": backend_device(backend), "masking_methods": "placebo-black",
                   "placement": "grid-uniform", "mask_block": block}
    summary = run_stage(
        rows_with_images(), make_work_fn(backend, context, args.seed, block, args.rerun_stated),
        out_csv, state_json, RESULT_FIELDS, fingerprint,
        resume=args.resume, force_resume=args.force_resume, checkpoint_every=args.checkpoint_every,
        progress_fn=stage4._progress, guards=Guards(),
        # A row without a placement made no call; only rows that called the model are graded.
        ok_fn=lambda r: 1.0 if r.get("verdict_placebo") or r.get("status") == "no placement" else 0.0,
        latency_fn=lambda r: stage4._ms(r.get("latency_ms_placebo")) / 1000.0,
    )
    print(f"\ndone={summary['done']}  skipped={summary['skipped']}  errors={summary['errors']}")

    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    missing = {(r["image_id"], r["rule_id"]) for r in work_rows} - {(r["image_id"], r["rule_id"]) for r in rows}
    placed = [r for r in rows if r["flip_placebo"] in ("True", "False")]
    flips = sum(r["flip_placebo"] == "True" for r in placed)
    print(f"placed {len(placed)}/{len(rows)}; placebo flip rate "
          f"{flips / len(placed):.1%}" if placed else "no placed rows")
    s4 = {(r["image_id"], r["rule_id"]): r["verdict_black"] for r in csv.DictReader(s4_csv.open(encoding="utf-8"))}
    rerun = [(r["verdict_black_rerun"], s4.get((r["image_id"], r["rule_id"]))) for r in rows if r.get("verdict_black_rerun")]
    if rerun:
        same = sum(a == b for a, b in rerun)
        print(f"stated-region rerun reproduces Stage 4 black verdict: {same}/{len(rerun)}")
    if missing and args.limit is None:
        print(f"INCOMPLETE: {len(missing)} rows never attempted; rerun with --resume", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
