"""Diagnostic: what do a model's unreadable sampled replies look like? GPU, read-only.

LLaVA-OneVision's Stage 6 stopped at its parse guard (83.2% of T=0.7 replies
readable, job 494634); Stage 6 keeps only the verdicts, not the raw text. This
samples the first rows of the tier's Stage 6 subset with Stage 6's exact settings
and prints every reply that yields no verdict, with its new-token count.

    python scripts/diag_sampled_parse.py --model llavaov-7b --rows 20
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xai_vlm import config  # noqa: E402

_spec = importlib.util.spec_from_file_location("stage6", Path(__file__).with_name("06_stability.py"))
stage6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage6)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=20)
    args = ap.parse_args()
    with (config.RESULTS_DIR / f"baseline_{args.model}.csv").open(newline="", encoding="utf-8") as fh:
        rows = stage6.build_subset(list(csv.DictReader(fh)), seed=42)[:args.rows]
    from xai_pilot.data import load_construction_site
    from xai_vlm.backends.load import load_backend
    b = load_backend(args.model)
    tok = b.processor.tokenizer
    kinds, n = collections.Counter(), 0
    for row, image in stage6.stream_rows_in_dataset_order(rows, load_construction_site):
        for _ in range(stage6.N_RERUNS):
            a = b.answer(image, row["rule_id"], do_sample=True, temperature=stage6.STABILITY_TEMPERATURE,
                         **stage6.SAMPLING_TRUNCATION)
            n += 1
            if a.verdict:
                continue
            ntok = len(tok(a.raw_text)["input_ids"])
            text = a.raw_text
            kind = ("hit max_new_tokens" if ntok >= config.GENERATION["max_new_tokens"] - 2
                    else "no ANSWER line" if "ANSWER" not in text.upper()
                    else "ANSWER present, unparsed")
            kinds[kind] += 1
            print(f"--- {row['image_id']} {row['rule_id']}  [{kind}, {ntok} tokens]\n{text}\n")
    print(f"{sum(kinds.values())} of {n} replies unreadable: {dict(kinds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
