"""Stage 4 --out-tag: a rerun under another flag writes beside the committed file."""
import importlib.util
from pathlib import Path

import pytest

STUDY_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "descriptive_accuracy_script", STUDY_ROOT / "scripts" / "04_descriptive_accuracy.py")
stage4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage4)


def test_stage4_default_paths_are_the_committed_names(tmp_path):
    csv_path, state = stage4.output_paths(tmp_path, "qwen7b-bf16", None)
    assert csv_path == tmp_path / "descriptive_accuracy_qwen7b-bf16.csv"
    assert state == tmp_path / "descriptive_accuracy_qwen7b-bf16.state.json"


def test_stage4_tag_writes_beside_the_committed_file(tmp_path):
    csv_path, state = stage4.output_paths(tmp_path, "qwen7b-bf16", "pos")
    assert csv_path == tmp_path / "descriptive_accuracy_qwen7b-bf16_pos.csv"
    assert state == tmp_path / "descriptive_accuracy_qwen7b-bf16_pos.state.json"


@pytest.mark.parametrize("bad", ["../x", "a/b", r"a\b", ""])
def test_stage4_tag_cannot_escape_the_results_dir(tmp_path, bad):
    with pytest.raises(ValueError):
        stage4.output_paths(tmp_path, "qwen7b-bf16", bad)
