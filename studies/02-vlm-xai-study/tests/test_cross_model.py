"""scripts/25_cross_model.py: faithfulness x correctness cells, supported share, McNemar."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cross_model", Path(__file__).resolve().parents[1] / "scripts" / "25_cross_model.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def test_cross_tab_counts_only_scored_rows_that_have_a_faithfulness_value():
    corr = [{"image_id": "a", "rule_id": "rule_1", "verdict_correctness": "CORRECT"},
            {"image_id": "b", "rule_id": "rule_1", "verdict_correctness": "INCORRECT"},
            {"image_id": "c", "rule_id": "rule_1", "verdict_correctness": "INCORRECT"},
            {"image_id": "d", "rule_id": "rule_1", "verdict_correctness": ""},          # undefined
            {"image_id": "e", "rule_id": "rule_1", "verdict_correctness": "CORRECT"}]   # no faith value
    faith = cm.black_flip([
        {"image_id": i, "rule_id": "rule_1", "baseline_verdict": v, "flip_black": f}
        for i, v, f in (("a", "YES", "True"), ("b", "YES", "True"), ("c", "YES", "False"),
                        ("d", "YES", "True"), ("e", "NO", "True"))])   # NO rows feed the floor, not this
    assert cm.cross_tab(corr, faith) == {"correct+faithful": 1, "incorrect+faithful": 1,
                                         "correct+unfaithful": 0, "incorrect+unfaithful": 1}


def test_supported_share_ignores_no_usable_explanation():
    rows = [{"completeness": c} for c in
            ("explanation_supported",) * 3 + ("explanation_weak", "no_usable_explanation")]
    assert cm.supported_of_stated(rows) == (3, 4)


def test_survival_skips_rows_without_a_readable_flag():
    rows = [{"baseline_verdict": "YES", "survived_blur": "True"},
            {"baseline_verdict": "YES", "survived_blur": "False"},
            {"baseline_verdict": "YES", "survived_blur": ""},        # perturbed reply unreadable
            {"baseline_verdict": "NO", "survived_blur": "True"}]
    assert cm.survival(rows, "blur", lambda r: r["baseline_verdict"] == "YES") == (1, 2)


def test_mcnemar_exact_matches_binomial_and_handles_no_discordance():
    a = [True] * 9 + [False] * 1 + [True] * 5
    b = [False] * 9 + [True] * 1 + [True] * 5
    n10, n01, p = cm.mcnemar(a, b)
    assert (n10, n01) == (9, 1)
    assert abs(p - 2 * 11 / 1024) < 1e-12        # 2 * P(X <= 1), X ~ Bin(10, 0.5)
    assert cm.mcnemar([True, False], [True, False]) == (0, 0, 1.0)


def test_beats_floor_needs_non_overlapping_intervals():
    assert cm.beats_floor({"n": 50, "lo": 0.35, "hi": 0.40}, {"n": 40, "lo": 0.10, "hi": 0.30})
    assert not cm.beats_floor({"n": 50, "lo": 0.29, "hi": 0.40}, {"n": 40, "lo": 0.10, "hi": 0.30})
    assert not cm.beats_floor({"n": 50, "lo": 0.35, "hi": 0.40}, {"n": 0, "lo": 0.0, "hi": 0.0})


def test_paired_keeps_only_shared_keys_in_one_order():
    a = {("x", "rule_1"): True, ("y", "rule_1"): False, ("z", "rule_2"): True}
    b = {("y", "rule_1"): True, ("x", "rule_1"): True, ("w", "rule_3"): False}
    assert cm.paired(a, b) == ([True, False], [True, True])


def test_weighted_ci_gives_differences_and_macro_averages():
    d = cm.weighted_ci([[True] * 30 + [False] * 70, [True] * 10 + [False] * 90], [1, -1])
    assert abs(d["point"] - 0.20) < 1e-12 and d["lo"] < 0.20 < d["hi"] and d["n"] == 200
    m = cm.weighted_ci([[True], [False, False], [True, False], [True, True, False, False]], [0.25] * 4)
    assert abs(m["point"] - (1 + 0 + 0.5 + 0.5) / 4) < 1e-12
    assert cm.weighted_ci([[True], []], [1, -1]) is None


def test_placebo_pairs_join_on_rows_where_both_masks_ran():
    s4 = [{"image_id": "a", "rule_id": "rule_1", "baseline_verdict": "YES", "flip_black": "True"},
          {"image_id": "b", "rule_id": "rule_1", "baseline_verdict": "YES", "flip_black": "False"},
          {"image_id": "c", "rule_id": "rule_4", "baseline_verdict": "NO", "flip_black": "True"}]
    pm = [{"image_id": "a", "rule_id": "rule_1", "flip_placebo": "False"},
          {"image_id": "b", "rule_id": "rule_1", "flip_placebo": ""},        # no placement
          {"image_id": "c", "rule_id": "rule_4", "flip_placebo": "True"}]    # NO baseline: not a pair
    assert cm.placebo_pairs(s4, pm)["rule_1"] == [(True, False)]
    assert cm.placebo_pairs(s4, pm)["rule_4"] == []
    d = cm.paired_diff_ci([True, True, False, False], [False, False, False, False])
    assert abs(d["point"] - 0.5) < 1e-12 and d["lo"] <= 0.5 <= d["hi"]
