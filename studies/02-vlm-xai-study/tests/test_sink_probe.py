"""The attention-sink probe (secondary analysis, 2026-11-22). No GPU.

Sinks are found on content-free images, never on scored ones, with a threshold
fixed in advance: a cell is a sink if its mean probe mass exceeds 10x uniform.
"""
import importlib.util
from pathlib import Path

import numpy as np

from xai_vlm.backends.fake import FakeBackend
from xai_vlm.metrics.sparsity import SINK_FACTOR, find_sinks

STUDY_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sink_probe", STUDY_ROOT / "scripts" / "22_sink_probe.py")
probe_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe_script)


def test_the_threshold_is_the_preregistered_ten_times_uniform():
    assert SINK_FACTOR == 10


def test_one_hot_cell_is_the_only_sink():
    g = np.ones((8, 8))
    g[1, 6] = 200.0                    # 200 / 263 of the mass, far above 10/64
    assert find_sinks([g, g], factor=10) == [(1, 6)]


def test_uniform_attention_has_no_sinks():
    assert find_sinks([np.ones((5, 7))], factor=10) == []


def test_sinks_come_from_the_mean_over_probes_not_any_single_probe():
    a, b = np.ones((4, 4)), np.ones((4, 4))
    a[0, 0] = 1000.0                   # hot in one probe only
    # mean share of (0,0) = (1000/1015 + 1/16) / 2 = 0.52, below 10/16 = 0.625
    assert find_sinks([a, b], factor=10) == []


def test_probe_images_are_content_free_and_the_right_size():
    imgs = probe_script.probe_images((120, 90))
    assert [name for name, _ in imgs] == ["gray128", "noise0", "noise1", "noise2"]
    assert all(im.size == (120, 90) and im.mode == "RGB" for _, im in imgs)
    assert set(np.asarray(imgs[0][1]).ravel()) == {128}


def test_probe_keys_sinks_by_grid_shape():
    out = probe_script.probe(FakeBackend(patch_grid_size=(6, 6)), [(120, 90)], factor=10)
    assert out["factor"] == 10 and out["probes"] == ["gray128", "noise0", "noise1", "noise2"]
    # The fake's map: centre 1.25, its 8 neighbours 0.25 each, total 3.25. Only the
    # centre (share 0.385) clears 10 x uniform = 10/36 = 0.278.
    assert out["shapes"] == {"6x6": [[3, 3]]}
    assert out["max_ratio"]["6x6"] > 10


def test_one_size_per_grid_shape_is_probed():
    """A sink is a grid position, so one size per grid shape suffices; the 32B ran
    out of 4 h probing all 135 sizes (2,160 reads, job 494493). The shape comes from
    the processor alone (patch_grid), before any attention is read."""
    fake = FakeBackend(patch_grid_size=(6, 6))
    out = probe_script.probe(fake, [(120, 90), (121, 90)], factor=10)
    assert list(out["shapes"]) == ["6x6"] and out["n_grids"]["6x6"] == 16
    assert out["sizes"] == {"6x6": [120, 90]}
    assert sum(1 for c in fake.calls if c[0] == "attention") == 16


_spec23 = importlib.util.spec_from_file_location(
    "sink_corrected", STUDY_ROOT / "scripts" / "23_sink_corrected.py")
corrected = importlib.util.module_from_spec(_spec23)
_spec23.loader.exec_module(corrected)


def _tree(tmp_path, stored_mass):
    grids = tmp_path / "attention_grids_m"
    grids.mkdir()
    g = np.full((4, 4), 0.5 / 15)
    g[0, 3] = 0.5
    np.save(grids / "0000001_rule_1.npy", g)
    np.save(grids / "0000002_rule_1.npy", np.ones((3, 5)))     # a shape the probe never saw
    regions = [{"image_id": i, "rule_id": "rule_1", "region": "(0.0, 0.0, 600.0, 900.0)",
                "image_w": "1200", "image_h": "900"} for i in ("0000001", "0000002")]
    sparsity = [{"image_id": "0000001", "rule_id": "rule_1", "mass_inside_region": stored_mass},
                {"image_id": "0000002", "rule_id": "rule_1", "mass_inside_region": "0.6"}]
    sinks = {"factor": 10, "shapes": {"4x4": [[0, 3]]}}
    return grids, regions, sparsity, sinks


def test_sink_corrected_scores_and_unknown_shapes(tmp_path):
    rows, n_unknown = corrected.score_rows(*_tree(tmp_path, "0.2667"))
    by_id = {r["image_id"]: r for r in rows}
    assert by_id["0000001"]["mass_inside_region"] == round(8 / 15, 4)
    assert by_id["0000001"]["region_area_fraction"] == round(8 / 15, 4)
    assert by_id["0000001"]["n_sink_cells"] == 1 and by_id["0000001"]["sink_inside"] is False
    assert by_id["0000002"]["mass_inside_region"] == "" and n_unknown == 1


def test_sink_corrected_refuses_grids_that_do_not_reproduce_stage5(tmp_path):
    import pytest
    with pytest.raises(AssertionError):
        corrected.score_rows(*_tree(tmp_path, "0.9"))


def test_probe_stops_when_the_measured_grid_is_not_the_predicted_one(monkeypatch):
    """patch_grid(image) was a row or column off on 39 of 135 sizes (2026-12-02) and
    the probe silently skipped real shapes; a mismatch must now stop it."""
    import pytest
    fake = FakeBackend(patch_grid_size=(6, 6))
    monkeypatch.setattr(fake, "patch_grid", lambda image=None: (6, 7))
    with pytest.raises(RuntimeError, match="predicted 6x7"):
        probe_script.probe(fake, [(120, 90)], factor=10)
