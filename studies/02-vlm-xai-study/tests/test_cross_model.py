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
