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
4. Stage 8 survival split by the baseline verdict.
5. Verdicts and faithfulness split by the annotators' grade (rich / poor info).
6. Why explanations score higher on poor-info images: the human side by grade (reason length,
   box size) and correctness by grade within box-size halves.
7. Faithfulness gate: does the flip rate's interval clear the artefact floor's? Pooled, and by rule.
8. Paired McNemar on explanation metrics (correctness, black-out flip) vs the reference.
9-14. Advisor review 2026-12-21: per rule + macro average + pooled; flip - floor difference CI;
   are a YES-biased model's extra rows easier; explanations on false alarms; Gini sparsity;
   placebo-mask control (paired stated vs placebo flips).

    python scripts/25_cross_model.py

writes cross_model_tables.txt into the results tree and prints it.
"""
from __future__ import annotations

import csv
import sys
from math import comb
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xai_vlm import config  # noqa: E402
from xai_vlm.metrics.reporting import proportion_ci  # noqa: E402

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


def beats_floor(flip: dict, floor: dict) -> bool:
    """Pre-registered rule: claim faithfulness only if the two 95% intervals do not overlap."""
    return flip["n"] > 0 and floor["n"] > 0 and flip["lo"] > floor["hi"]


def paired(a: dict, b: dict) -> tuple[list[bool], list[bool]]:
    """Outcomes on the keys both maps share, in a fixed order."""
    keys = sorted(a.keys() & b.keys())
    return [a[k] for k in keys], [b[k] for k in keys]


def correct_map(rows: list[dict]) -> dict:
    return {(r["image_id"], r["rule_id"]): r["verdict_correctness"] == "CORRECT"
            for r in rows if r["verdict_correctness"] in ("CORRECT", "INCORRECT")}


def _ci(flags) -> str:
    d = proportion_ci(flags)
    if not d["n"]:
        return "n/a".rjust(24)
    return f"{100 * d['point']:5.1f} [{100 * d['lo']:4.1f},{100 * d['hi']:5.1f}] {d['n']:>5}"


GRADES = ("rich info", "poor info")


def _annotations() -> dict:
    """(image_id, rule_id) -> (grade, human reason, largest annotated box as % of image area)."""
    import pyarrow.parquet as pq
    out = {}
    cols = ["image_id", "quality_of_info"] + [f"rule_{i}_violation" for i in range(1, 5)]
    for f in sorted((config.REPO_ROOT / "pilot" / "data" / "constructionsite").glob("*.parquet")):
        for r in pq.read_table(f, columns=cols).to_pylist():
            for i in range(1, 5):
                v = r[f"rule_{i}_violation"]
                boxes = [b for b in (v or {}).get("bounding_box") or [] if len(b) == 4]
                if boxes:
                    area = max((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
                    out[(r["image_id"], f"rule_{i}")] = (r["quality_of_info"], v.get("reason") or "", 100 * area,
                                                         boxes)
    return out


def weighted_ci(groups: list[list[bool]], weights: list[float], n_boot: int = 10_000, seed: int = 0) -> dict | None:
    """Percentile bootstrap of sum(w_i * rate_i), each group resampled on its own.

    Weights (1, -1) give flip - floor on independent rows; (1/4,)*4 give the macro average over
    rules with the bootstrap stratified by rule. A proportion's resampled mean is Binomial(n, p)/n,
    so the groups are drawn directly. None if any group is empty.
    """
    import numpy as np
    counts = [(sum(g), len(g)) for g in groups]
    if any(n == 0 for _, n in counts):
        return None
    rng = np.random.default_rng(seed)
    point = sum(w * k / n for w, (k, n) in zip(weights, counts))
    boot = sum(w * rng.binomial(n, k / n, n_boot) / n for w, (k, n) in zip(weights, counts))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n": sum(n for _, n in counts)}


def _wci(d: dict | None) -> str:
    if d is None:
        return "n/a".rjust(27)
    return f"{100 * d['point']:5.1f} [{100 * d['lo']:5.1f},{100 * d['hi']:5.1f}] {d['n']:>5}".rjust(27)


def _box(text: str):
    """'(x0, y0, x1, y1)' -> tuple of floats, or None."""
    import ast
    try:
        v = ast.literal_eval((text or "").strip())
        return tuple(float(x) for x in v) if len(v) == 4 else None
    except (ValueError, SyntaxError, TypeError):
        return None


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

    lines += extended_sections(res)
    lines += revision_sections(res)
    text = "\n".join(lines) + "\n"
    (res / "cross_model_tables.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


def extended_sections(res: Path) -> list[str]:
    pos = res.parent / "scholar-a40-pos"   # Qwen2.5-VL token removal with positions preserved
    grade = {(r["image_id"], r["rule_id"]): r["quality_of_info"] for r in _read(res / "sample_manifest.csv")}
    lines = ["", "5. By annotation grade: percent [95% CI] n, rich info | poor info",
             "   sens/spec from Stage 2; flip/floor = black-out (Stage 4); supported = of stated regions", "",
             f"   {'model':<15}{'measure':<11}{'rich info':>24}{'poor info':>26}"]
    for t in MAIN + APPENDIX:
        base = _read(res / f"baseline_{t}.csv")
        if base is None:
            continue
        measures = {
            "sens": [(r, r["verdict"] == "YES") for r in base if r["expected"] == "YES"],
            "spec": [(r, r["verdict"] == "NO") for r in base if r["expected"] == "NO"]}
        da = _read(res / f"descriptive_accuracy_{t}.csv")
        if da:
            measures["flip"] = [(r, r["flip_black"] == "True") for r in da
                                if r["baseline_verdict"] == "YES" and r["flip_black"] in ("True", "False")]
            measures["floor"] = [(r, r["flip_black"] == "True") for r in da
                                 if r["baseline_verdict"] == "NO" and r["flip_black"] in ("True", "False")]
        comp = _read(res / f"completeness_attention_{t}.csv")
        if comp:
            measures["supported"] = [(r, r["completeness"] == "explanation_supported") for r in comp
                                     if r["completeness"] in ("explanation_supported", "explanation_weak")]
        for m, rows in measures.items():
            cells = [_ci([f for r, f in rows if grade[(r["image_id"], r["rule_id"])] == g]) for g in GRADES]
            lines.append(f"   {t:<15}{m:<11}{cells[0]:>24}  {cells[1]:>24}")

    ann = _annotations()
    hazard = [k for k in ann if k in grade]
    lines += ["", "6. Poor-info paradox. Human side, every sampled hazard pair with an annotated box:", "",
              f"   {'grade':<11}{'pairs':>7}{'median words in reason':>25}{'median largest box, % image':>30}"]
    for g in GRADES:
        ks = [k for k in hazard if ann[k][0] == g]
        lines.append(f"   {g:<11}{len(ks):>7}{median(len(ann[k][1].split()) for k in ks):>25.1f}"
                     f"{median(ann[k][2] for k in ks):>30.2f}")
    cut = median(ann[k][2] for k in hazard)
    lines += ["", f"   Per box model, scored rows: components by grade, then correct by grade within box halves "
              f"(split at the median largest box, {cut:.2f}% of the image)", "",
              f"   {'model':<15}{'grade':<11}{'sim>=.6':>8}{'hazard':>8}{'IoU>=.3':>8}{'correct':>8}{'n':>6}"
              f"{'correct, small box (n)':>24}{'correct, large box (n)':>24}"]
    for t in MAIN[:7] + ["llavaov-7b"] + APPENDIX:
        corr = _read(res / f"explanation_correctness_{t}.csv")
        if corr is None:
            continue
        scored = [r for r in corr if r["verdict_correctness"] in ("CORRECT", "INCORRECT")]
        for g in GRADES:
            rs = [r for r in scored if r["quality_of_info"] == g]
            n = len(rs)
            sim = sum(float(r["similarity"] or 0) >= 0.60 for r in rs)
            haz = sum(r["hazard_ok"] == "True" for r in rs)
            iou = sum(float(r["iou"] or 0) >= 0.30 for r in rs)
            ok = sum(r["verdict_correctness"] == "CORRECT" for r in rs)
            halves = []
            for small in (True, False):
                h = [r for r in rs if (k := (r["image_id"], r["rule_id"])) in ann and (ann[k][2] < cut) == small]
                halves.append(f"{_pct(sum(r['verdict_correctness'] == 'CORRECT' for r in h), len(h))} ({len(h)})")
            lines.append(f"   {t:<15}{g:<11}{_pct(sim, n):>8}{_pct(haz, n):>8}{_pct(iou, n):>8}{_pct(ok, n):>8}"
                         f"{n:>6}{halves[0]:>24}{halves[1]:>24}")

    lines += ["", "7. Faithfulness gate: flip [95% CI] vs artefact floor [95% CI]; beats = intervals do not overlap",
              "   (token removal for Qwen2.5-VL tiers from the positions-preserved rerun)", "",
              f"   {'model':<15}{'edit':<8}{'flip':>24}{'floor':>26}  beats"]
    for t in MAIN + APPENDIX:
        da = _read(res / f"descriptive_accuracy_{t}.csv")
        if da is None:
            continue
        for edit in ("black", "tokens"):
            src = _read(pos / f"descriptive_accuracy_{t}_pos.csv") if edit == "tokens" else da
            src = src or da
            col = f"flip_{edit}"
            fl = [r[col] == "True" for r in src if r["baseline_verdict"] == "YES" and r[col] in ("True", "False")]
            fo = [r[col] == "True" for r in src if r["baseline_verdict"] == "NO" and r[col] in ("True", "False")]
            if not fl:
                continue
            a, b = proportion_ci(fl), proportion_ci(fo)
            lines.append(f"   {t:<15}{edit:<8}{_ci(fl):>24}  {_ci(fo):>24}  {'yes' if beats_floor(a, b) else 'no'}")
        for rule in ("rule_1", "rule_2", "rule_3", "rule_4"):   # black-out by rule; floors are often tiny
            fl = [r["flip_black"] == "True" for r in da if r["rule_id"] == rule
                  and r["baseline_verdict"] == "YES" and r["flip_black"] in ("True", "False")]
            fo = [r["flip_black"] == "True" for r in da if r["rule_id"] == rule
                  and r["baseline_verdict"] == "NO" and r["flip_black"] in ("True", "False")]
            if not fl or not fo:
                continue
            a, b = proportion_ci(fl), proportion_ci(fo)
            verdict = ("yes" if b["n"] >= 30 else "yes, floor n<30") if beats_floor(a, b) else "no"
            lines.append(f"   {'':<15}{rule:<8}{_ci(fl):>24}  {_ci(fo):>24}  {verdict}")

    ref_c = correct_map(_read(res / f"explanation_correctness_{REFERENCE}.csv"))
    ref_f = black_flip(_read(res / f"descriptive_accuracy_{REFERENCE}.csv"))
    lines += ["", f"8. Paired exact McNemar on explanation metrics vs {REFERENCE}, rows both tiers scored.",
              "   n10 = model yes & reference no. Bonferroni over 10 models x 2 metrics: p < 0.0025.", "",
              f"   {'model':<15}{'metric':<12}{'n':>6}{'model %':>9}{'ref %':>8}{'n10':>6}{'n01':>6}{'p':>11}"]
    for t in [m for m in MAIN[1:8]] + APPENDIX:
        for metric, mine, ref in (("correct", _read(res / f"explanation_correctness_{t}.csv"), ref_c),
                                  ("black flip", _read(res / f"descriptive_accuracy_{t}.csv"), ref_f)):
            if mine is None:
                continue
            a, b = paired(correct_map(mine) if metric == "correct" else black_flip(mine), ref)
            n10, n01, p = mcnemar(a, b)
            lines.append(f"   {t:<15}{metric:<12}{len(a):>6}{_pct(sum(a), len(a)):>9}{_pct(sum(b), len(b)):>8}"
                         f"{n10:>6}{n01:>6}{p:>11.2e}")
    return lines


RULES = ("rule_1", "rule_2", "rule_3", "rule_4")


def rule_groups(rows, keep, flag) -> dict:
    """rule_id -> flags over kept rows."""
    return {rule: [flag(r) for r in rows if r["rule_id"] == rule and keep(r)] for rule in RULES}


def revision_sections(res: Path) -> list[str]:
    """Analyses asked for in the advisor review of 2026-12-21 (report/advisor/)."""
    from xai_vlm.metrics.geometry import iou
    ann = _annotations()
    bin_ = ("True", "False")
    lines = ["", "9. Per rule (primary) | macro average (rules weighted equally, bootstrap stratified by rule)"
             " | pooled (appendix; ~75% PPE).",
             "   percent [95% CI] n. det+correct = hazard detected AND correctly explained, over all hazard pairs"
             " (unconditional).",
             "   correct = among scored YES answers (conditional on YES). flip-floor = black-out flip minus floor,"
             " independent rows;",
             "   on the flip-floor line n = floor rows and \u2020 marks a floor under 30 rows.", "",
             f"   {'model':<15}{'measure':<12}" + "".join(f"{r:>27}" for r in RULES) + f"{'macro':>27}{'pooled':>27}"]
    for t in MAIN + APPENDIX:
        base = _read(res / f"baseline_{t}.csv")
        if base is None:
            continue
        corr = _read(res / f"explanation_correctness_{t}.csv")
        da = _read(res / f"descriptive_accuracy_{t}.csv")
        cmap = correct_map(corr) if corr else None
        measures = {
            "sens": rule_groups(base, lambda r: r["expected"] == "YES", lambda r: r["verdict"] == "YES"),
            "spec": rule_groups(base, lambda r: r["expected"] == "NO", lambda r: r["verdict"] == "NO")}
        if cmap is not None:
            measures["correct"] = rule_groups(
                corr, lambda r: r["verdict_correctness"] in ("CORRECT", "INCORRECT"),
                lambda r: r["verdict_correctness"] == "CORRECT")
            measures["det+correct"] = rule_groups(
                base, lambda r: r["expected"] == "YES", lambda r: cmap.get((r["image_id"], r["rule_id"]), False))
        if da:
            measures["flip"] = rule_groups(da, lambda r: r["baseline_verdict"] == "YES" and r["flip_black"] in bin_,
                                           lambda r: r["flip_black"] == "True")
            measures["floor"] = rule_groups(da, lambda r: r["baseline_verdict"] == "NO" and r["flip_black"] in bin_,
                                            lambda r: r["flip_black"] == "True")
        for m, g in measures.items():
            cells = [_wci(weighted_ci([g[r]], [1])) for r in RULES]
            macro = weighted_ci([g[r] for r in RULES], [0.25] * 4)
            pooled = weighted_ci([sum((g[r] for r in RULES), [])], [1])
            lines.append(f"   {t:<15}{m:<12}" + "".join(cells) + _wci(macro) + _wci(pooled))
        if da:
            fl, fo = measures["flip"], measures["floor"]
            cells = []
            for r in RULES:   # n column = floor rows here; dagger = floor below the n >= 30 reporting floor
                d = weighted_ci([fl[r], fo[r]], [1, -1])
                cells.append(_wci(d and {**d, "n": len(fo[r])}) + ("\u2020" if 0 < len(fo[r]) < 30 else " "))
            macro = weighted_ci([fl[r] for r in RULES] + [fo[r] for r in RULES], [0.25] * 4 + [-0.25] * 4)
            pooled = weighted_ci([sum((fl[r] for r in RULES), []), sum((fo[r] for r in RULES), [])], [1, -1])
            lines.append(f"   {t:<15}{'flip-floor':<12}" + "".join(cells) + _wci(macro) + _wci(pooled))

    lines += ["", "10. Flip minus floor, difference test (stated deviation; the pre-registered rule is"
              " non-overlapping intervals, section 7).",
              "    95% bootstrap CI of (flip - floor), independent rows; difference > 0 when the CI excludes 0.", "",
              f"   {'model':<15}{'edit':<8}{'flip - floor':>27}  difference > 0   pre-registered rule"]
    pos = res.parent / "scholar-a40-pos"
    for t in MAIN + APPENDIX:
        da = _read(res / f"descriptive_accuracy_{t}.csv")
        if da is None:
            continue
        for edit in ("black", "tokens"):
            src = (_read(pos / f"descriptive_accuracy_{t}_pos.csv") if edit == "tokens" else None) or da
            col = f"flip_{edit}"
            fl = [r[col] == "True" for r in src if r["baseline_verdict"] == "YES" and r[col] in bin_]
            fo = [r[col] == "True" for r in src if r["baseline_verdict"] == "NO" and r[col] in bin_]
            d = weighted_ci([fl, fo], [1, -1])
            if d is None:
                continue
            gate = "pass" if beats_floor(proportion_ci(fl), proportion_ci(fo)) else "fail"
            lines.append(f"   {t:<15}{edit:<8}{_wci(d)}  {'yes' if d['lo'] > 0 else 'no':<16}{gate}"
                         + ("   (floor n<30)" if len(fo) < 30 else ""))

    ref_rows = _read(res / f"explanation_correctness_{REFERENCE}.csv")
    ref_scored = correct_map(ref_rows)
    lines += ["", f"11. Are the extra rows a YES-biased model is scored on easier? Correctness on rows {REFERENCE}",
              "    also scored (shared) vs rows only this model scored (extra: the reference said NO or gave no box).",
              "    extra - shared < 0 means the extra rows are harder.", "",
              f"   {'model':<15}{'shared':>27}{'extra':>27}{'extra - shared':>27}"]
    for t in MAIN[1:8] + APPENDIX:
        corr = _read(res / f"explanation_correctness_{t}.csv")
        if corr is None:
            continue
        mine = correct_map(corr)
        shared = [v for k, v in mine.items() if k in ref_scored]
        extra = [v for k, v in mine.items() if k not in ref_scored]
        lines.append(f"   {t:<15}{_wci(weighted_ci([shared], [1]))}{_wci(weighted_ci([extra], [1]))}"
                     f"{_wci(weighted_ci([extra, shared], [1, -1]))}")

    lines += ["", "12. Explanations on false alarms (YES on a pair that should be NO). Region = a box was given;",
              "    area = median box as % of image; other-rule hit = on hazard images (negative-control questions),",
              "    the box has IoU >= 0.30 with an annotated violation box of a different rule on that image.", "",
              f"   {'model':<15}{'false alarms':>13}{'region %':>10}{'area % (FA)':>12}{'area % (TP)':>12}"
              f"{'H-image FAs':>12}{'other-rule hit':>27}"]
    for t in MAIN[:8] + APPENDIX:
        base = _read(res / f"baseline_{t}.csv")
        reg = _read(res / f"regions_{t}.csv")
        if base is None or reg is None:
            continue
        geo = {(r["image_id"], r["rule_id"]): r for r in reg}

        def area(k):
            g = geo.get(k)
            b = _box(g["region"]) if g else None
            if not b or not float(g["image_w"] or 0):
                return None
            return 100 * (b[2] - b[0]) * (b[3] - b[1]) / (float(g["image_w"]) * float(g["image_h"]))

        fa = [r for r in base if r["expected"] == "NO" and r["verdict"] == "YES"]
        fa_areas = [a for r in fa if (a := area((r["image_id"], r["rule_id"]))) is not None]
        tp_areas = [a for r in base if r["expected"] == "YES" and r["verdict"] == "YES"
                    and (a := area((r["image_id"], r["rule_id"]))) is not None]
        hits = []
        for r in fa:
            if r["stratum"] != "H" or (g := geo.get((r["image_id"], r["rule_id"]))) is None:
                continue
            b = _box(g["region"])
            if not b:
                continue
            w, h = float(g["image_w"]), float(g["image_h"])
            others = [(x0 * w, y0 * h, x1 * w, y1 * h) for rule in RULES if rule != r["rule_id"]
                      for x0, y0, x1, y1 in ann.get((r["image_id"], rule), (0, 0, 0, []))[3]]
            hits.append(any(iou(b, o) >= 0.30 for o in others))
        lines.append(f"   {t:<15}{len(fa):>13}{_pct(len(fa_areas), len(fa)):>10}"
                     f"{median(fa_areas) if fa_areas else float('nan'):>12.2f}"
                     f"{median(tp_areas) if tp_areas else float('nan'):>12.2f}"
                     f"{sum(r['stratum'] == 'H' for r in fa):>12}{_wci(weighted_ci([hits], [1]) if hits else None)}")

    lines += ["", "13. Sparsity (E-XAI sense): Gini of the attention grid over image tokens, rows with attention.",
              "    0 = attention spread evenly, 1 = all on one cell. Grids differ in size between models.", "",
              f"   {'model':<15}{'median':>8}{'p25':>8}{'p75':>8}{'n':>7}"]
    for t in MAIN + APPENDIX:
        rows = _read(res / f"sparsity_{t}.csv")
        if rows is None:
            continue
        g = sorted(float(r["gini"]) for r in rows if r["attention_available"] == "True" and r["gini"] not in ("", "nan"))
        if g:
            q = lambda p: g[min(len(g) - 1, int(p * len(g)))]  # noqa: E731
            lines.append(f"   {t:<15}{median(g):>8.3f}{q(0.25):>8.3f}{q(0.75):>8.3f}{len(g):>7}")
    lines += placebo_section(res)
    return lines


def placebo_pairs(s4: list[dict], pm: list[dict]) -> dict:
    """rule_id -> [(stated flip, placebo flip)] on baseline-YES rows where both masks ran."""
    stated = black_flip(s4)
    out: dict = {r: [] for r in RULES}
    for r in pm:
        k = (r["image_id"], r["rule_id"])
        if r.get("flip_placebo") in ("True", "False") and k in stated:
            out[r["rule_id"]].append((stated[k], r["flip_placebo"] == "True"))
    return out


def placebo_section(res: Path) -> list[str]:
    lines = ["", "14. Placebo-mask control (advisor review 2026-12-21): on the same baseline-YES rows, black out",
             "    the stated region vs a random same-size region overlapping neither it nor any annotated hazard.",
             "    stated, placebo = flip rates on paired rows; diff = stated - placebo [95% CI, paired bootstrap];",
             "    n10 = stated flips only, n01 = placebo flips only; exact McNemar. placed = rows with a placebo.", "",
             f"   {'model':<15}{'rule':<8}{'n':>6}{'stated':>8}{'placebo':>9}{'diff':>27}{'n10':>6}{'n01':>6}{'p':>11}"]
    for t in MAIN + APPENDIX:
        pm, s4 = _read(res / f"placebo_mask_{t}.csv"), _read(res / f"descriptive_accuracy_{t}.csv")
        if pm is None or s4 is None:
            continue
        placed = sum(r.get("status") == "placed" for r in pm)
        lines.append(f"   {t:<15}placed {placed} of {len(pm)} rows")
        pairs = placebo_pairs(s4, pm)
        for rule in (*RULES, "pooled"):
            pr = sum(pairs.values(), []) if rule == "pooled" else pairs[rule]
            if not pr:
                continue
            a, b = [x for x, _ in pr], [y for _, y in pr]
            n10, n01, p = mcnemar(a, b)
            d = paired_diff_ci(a, b)
            lines.append(f"   {'':<15}{rule:<8}{len(pr):>6}{_pct(sum(a), len(a)):>8}{_pct(sum(b), len(b)):>9}"
                         f"{_wci(d)}{n10:>6}{n01:>6}{p:>11.2e}")
    return lines


def paired_diff_ci(a: list[bool], b: list[bool], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Percentile bootstrap of mean(a) - mean(b), resampling pairs."""
    import numpy as np
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": len(d)}


if __name__ == "__main__":
    raise SystemExit(main())
