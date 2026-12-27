"""Placebo-mask placement (scripts/26_placebo_mask.py)."""
import importlib.util
import random
from pathlib import Path

from xai_vlm.masking import snap_to_patch_grid

_spec = importlib.util.spec_from_file_location(
    "placebo", Path(__file__).resolve().parents[1] / "scripts" / "26_placebo_mask.py")
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


def test_placebo_keeps_size_and_avoids_stated_and_annotated_boxes():
    size, box, hazard = (1200, 900), (100.0, 100.0, 220.0, 190.0), (600.0, 400.0, 700.0, 500.0)
    for i in range(50):
        p = pm.place_placebo(box, size, [hazard], random.Random(i))
        assert abs((p[2] - p[0]) - 120) < 1e-9 and abs((p[3] - p[1]) - 90) < 1e-9
        assert 0 <= p[0] and p[2] <= 1200 and 0 <= p[1] and p[3] <= 900
        s = snap_to_patch_grid(p, size)
        for b in (box, hazard):
            assert not pm._overlaps(s, snap_to_patch_grid(b, size))


def test_placebo_is_reproducible_per_row_and_none_when_impossible():
    a = pm.place_placebo((0, 0, 50, 50), (1200, 900), [], pm.row_rng(42, "0000005", "rule_1"))
    b = pm.place_placebo((0, 0, 50, 50), (1200, 900), [], pm.row_rng(42, "0000005", "rule_1"))
    assert a == b
    # A box covering most of the image leaves no free same-size position.
    assert pm.place_placebo((100, 100, 1100, 800), (1200, 900), [], random.Random(0)) is None
    # A large box with exactly one free spot (the right-hand strip) finds it every time.
    p = pm.place_placebo((0, 0, 560, 900), (1200, 900), [], random.Random(3))
    assert p is not None and p[0] >= 560


def test_fingerprint_mismatch_ignores_only_device_and_methods():
    mine = {"model": "m", "backend": "hf", "masking_methods": "black", "device": "x"}
    assert pm.mismatches(mine, {**mine, "masking_methods": "black,tokens", "device": "y"}) == []
    assert pm.mismatches(mine, {**mine, "transformers": "5.20.2"}) == ["transformers"]
