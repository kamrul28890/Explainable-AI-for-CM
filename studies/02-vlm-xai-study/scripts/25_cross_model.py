"""Cross-model tables for the Study 2 report. CPU only, no new model calls.

Three analyses over the results tree:

1. Faithfulness x correctness (architecture doc 10.1): every scored Stage 10 row
   (a YES answer on a hazard question with an annotated box and a stated region) is put in
   one of four cells, by whether its explanation is correct and whether it is faithful.
   Faithful is read two ways: the verdict flips when the region is blacked out (Stage 4,
   causal) and the region is attention-supported (Stage 9, attentional).
2. Supported share of stated regions: Stage 9 supported / (supported + weak), so a
   model's completeness no longer depends on how often it answers YES.
3. Paired McNemar tests of each model's verdict against the reference tier, separately on
   hazard pairs (sensitivity) and compliant pairs (specificity), same 3,882 pairs.

    python scripts/25_cross_model.py

writes cross_model_tables.txt into the results tree and prints it.
"""
from __future__ import annotations

import csv
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xai_vlm import config  # noqa: E402

MAIN = ["qwen7b-bf16", "qwen32b-bf16", "qwen3vl-8b", "glm41v-9b", "gemma4-12b",
        "internvl35-8b", "minicpmv45-8b", "llavaov-7b", "molmo-7b", "llava15-13b", "llama32v-11b"]
APPENDIX = ["qwen3b-bf16", "qwen7b-4bit", "qwen35-9b"]
REFERENCE = "qwen7b-bf16"
CELLS = ("correct+faithful", "incorrect+faithful", "correct+unfaithful", "incorrect+unfaithful")


def cross_tab(correctness: list[dict], faithful: dict) -> dict:
    """Four-cell counts over scored rows that also have a faithfulness value."""
    out = dict.fromkeys(CELLS, 0)
    for r in correctness:
        key = (r["image_id"], r["rule_id"])
        if r["verdict_correctness"] not in ("CORRECT", "INCORRECT") or key not in faithful:
            continue
        c = "correct" if r["verdict_correctness"] == "CORRECT" else "incorrect"
        f = "faithful" if faithful[key] else "unfaithful"
        out[f"{c}+{f}"] += 1
    return out


def black_flip(rows: list[dict]) -> dict:
    return {(r["image_id"], r["rule_id"]): r["flip_black"] == "True"
            for r in rows if r["baseline_verdict"] == "YES" and r["flip_black"] in ("True", "False")}


def attention_supported(rows: list[dict]) -> dict:
    return {(r["image_id"], r["rule_id"]): r["completeness"] == "explanation_supported"
            for r in rows if r["completeness"] in ("explanation_supported", "explanation_weak")}


def supported_of_stated(rows: list[dict]) -> tuple[int, int]:
    s = sum(r["completeness"] == "explanation_supported" for r in rows)
    w = sum(r["completeness"] == "explanation_weak" for r in rows)
    return s, s + w


PERTURBATIONS = ("blur", "low_light", "occlusion", "contrast", "desaturate")


def survival(rows: list[dict], pert: str, keep) -> tuple[int, int]:
    """(survived, scored) over kept rows with a readable survival flag for this perturbation."""
    flags = [r[f"survived_{pert}"] == "True" for r in rows
             if keep(r) and r.get(f"survived_{pert}") in ("True", "False")]
    return sum(flags), len(flags)


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on paired outcomes: (a right b wrong, a wrong b right, p)."""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n, k = n10 + n01, min(n10, n01)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n10, n01, p


def _read(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pct(a: int, n: int) -> str:
    return f"{100 * a / n:5.1f}" if n else "  n/a"


def main() -> int:
    res = Path(config.RESULTS_DIR)
    lines = ["Study 2 cross-model tables (scripts/25_cross_model.py)", ""]

    lines += ["1. Faithfulness x correctness, scored Stage 10 rows (percent of n)",
              "   faithful = black-out flips the verdict (causal) | attention-supported (Stage 9)", "",
              f"   {'model':<15}{'basis':<10}{'C+F':>7}{'I+F':>7}{'C+U':>7}{'I+U':>7}{'n':>7}"]
    for t in MAIN + APPENDIX:
        corr = _read(res / f"explanation_correctness_{t}.csv")
        if corr is None:
            continue
        for basis, fname, fn in (("black", "descriptive_accuracy", black_flip),
                                 ("attention", "completeness_attention", attention_supported)):
            rows = _read(res / f"{fname}_{t}.csv")
            if rows is None:
                continue
            ct = cross_tab(corr, fn(rows))
            n = sum(ct.values())
            lines.append(f"   {t:<15}{basis:<10}" + "".join(f"{_pct(ct[c], n):>7}" for c in CELLS) + f"{n:>7}")
    lines.append("")

    lines += ["2. Supported share of stated regions (Stage 9, attention basis)", ""]
    for t in MAIN + APPENDIX:
        for suffix in ("attention", "attention-sinkfree"):
            rows = _read(res / f"completeness_{suffix}_{t}.csv")
            if rows:
                s, n = supported_of_stated(rows)
                lines.append(f"   {t:<15}{suffix:<20}{_pct(s, n)}%  (n={n})")
    lines.append("")

    ref = {(r["image_id"], r["rule_id"]): r for r in _read(res / f"baseline_{REFERENCE}.csv")}
    lines += [f"3. Paired exact McNemar vs {REFERENCE} (verdict right = verdict equals expected;",
              "   unparsed counts as wrong). n10 = model right & reference wrong, n01 = the reverse.",
              "   Bonferroni over 10 models x 2 strata: significant at p < 0.0025.", "",
              f"   {'model':<15}{'stratum':<10}{'n10':>6}{'n01':>6}{'p':>11}"]
    for t in MAIN[1:]:
        rows = _read(res / f"baseline_{t}.csv")
        if rows is None:
            continue
        for stratum in ("H", "C"):
            pairs = [(r["verdict"] == r["expected"], ref[k]["verdict"] == ref[k]["expected"])
                     for r in rows if r["stratum"] == stratum
                     and r["expected"] == ("YES" if stratum == "H" else "NO")
                     and (k := (r["image_id"], r["rule_id"])) in ref]
            n10, n01, p = mcnemar([a for a, _ in pairs], [b for _, b in pairs])
            lines.append(f"   {t:<15}{stratum:<10}{n10:>6}{n01:>6}{p:>11.2e}")

    lines += ["", "4. Stage 8 survival split by the baseline verdict, and PPE (rule_1) YES under greyscale",
              "   (a model that answers YES to everything survives every perturbation on YES rows)", "",
              f"   {'model':<15}{'pert':<12}{'YES rows':>10}{'NO rows':>10}{'rule_1 YES':>12}"]
    for t in MAIN + APPENDIX:
        rows = _read(res / f"robustness_{t}.csv")
        if rows is None:
            continue
        for p in PERTURBATIONS:
            yes = survival(rows, p, lambda r: r["baseline_verdict"] == "YES")
            no = survival(rows, p, lambda r: r["baseline_verdict"] == "NO")
            ppe = survival(rows, p, lambda r: r["baseline_verdict"] == "YES" and r["rule_id"] == "rule_1")
            lines.append(f"   {t:<15}{p:<12}" + "".join(f"{_pct(*s)} ({s[1]})".rjust(w)
                                                       for s, w in ((yes, 14), (no, 14), (ppe, 14))))

    text = "\n".join(lines) + "\n"
    (res / "cross_model_tables.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
