"""scripts/24_point_in_box.py: Molmo's point scored against the annotated boxes."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "point_in_box", Path(__file__).resolve().parents[1] / "scripts" / "24_point_in_box.py")
pib = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pib)

ANN = {"a": {"rule_1": {"bounding_box": [[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.9, 0.9]]}},
       "b": {"rule_2": {"bounding_box": []}}}


def _row(iid, rule, verdict, region):
    return {"image_id": iid, "rule_id": rule, "verdict": verdict,
            "raw_text": f"REASON: x\nREGION: {region}\nANSWER: {verdict}"}


def test_only_yes_answers_on_rules_with_a_box_are_scored_and_no_point_is_kept_apart():
    rows = pib.score([_row("a", "rule_1", "YES", "(70, 80)"),      # inside the second box
                      _row("a", "rule_1", "YES", "(50, 50)"),      # between the boxes
                      _row("a", "rule_1", "YES", "NONE"),
                      _row("a", "rule_1", "NO", "(20, 20)"),       # NO: not an explanation of a hazard
                      _row("b", "rule_2", "YES", "(20, 20)"),      # no annotated box
                      _row("c", "rule_1", "YES", "(20, 20)")], ANN)
    assert [r["outcome"] for r in rows] == ["inside", "outside", "no point"]
    assert (rows[0]["point_x"], rows[0]["point_y"]) == (0.7, 0.8)
