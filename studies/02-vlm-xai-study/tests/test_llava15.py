"""LLaVA-1.5-13B (roster 12): the image padded to a centred square, as the model
was trained (image_aspect_ratio=pad), not the hf processor's centre crop that would
drop ~12.5% off each side of a 4:3 photo. Boxes and the 24x24 attention grid are
both in that square, so they are mapped to and from it explicitly. No GPU."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from xai_vlm import config, frames, rules
from xai_vlm.config import MODEL_TIERS

TRUE = (600.0, 450.0, 900.0, 675.0)       # in a 1200x900 photo
# padded square: side 1200, photo pasted at (0, 150) -> (600, 600, 900, 825)


def _reply(region):
    return f"REASON: no hat\nREGION: {region}\nANSWER: YES"


def test_pad_offsets_centre_the_photo():
    assert frames.pad_square_offset((1200, 900)) == (1200, 0, 150)
    assert frames.pad_square_offset((900, 1200)) == (1200, 150, 0)
    assert frames.pad_square_offset((1000, 1000)) == (1000, 0, 0)


def test_norm1_padsq_maps_a_known_box_back_to_the_photo():
    p = frames.parse_in_convention(_reply("(0.5, 0.5, 0.75, 0.6875)"), "norm1_padsq", (1200, 900))
    assert p.region == pytest.approx(TRUE) and p.strict


def test_a_box_wholly_in_the_padding_is_dropped():
    p = frames.parse_in_convention(_reply("(0.1, 0.0, 0.3, 0.1)"), "norm1_padsq", (1200, 900))
    assert p.region is None and p.verdict == "YES"


def test_grid_frame_is_the_padded_square_and_identity_elsewhere():
    assert frames.to_grid_frame("norm1_padsq", TRUE, (1200, 900)) == ((600.0, 600.0, 900.0, 825.0), (1200, 1200))
    for conv in ("input_px", "norm1000", "norm1"):
        assert frames.to_grid_frame(conv, TRUE, (1200, 900)) == (TRUE, (1200, 900))


def test_the_prompt_reads_as_norm1():
    assert rules.prompt_for("rule_1", "norm1_padsq") == rules.prompt_for("rule_1", "norm1")


def test_llava15_is_registered_with_attention_but_no_token_ablation():
    s = MODEL_TIERS["llava15-13b"]
    assert (s.family, s.box_convention, s.supports_attention, s.token_ablation, s.env) == \
        ("llava", "norm1_padsq", True, False, "A")
    assert all(t.token_ablation for n, t in MODEL_TIERS.items() if n not in ("llava15-13b", "gemma4-12b"))
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["llava15-13b", "llava-hf/llava-1.5-13b-hf",
                                    "5dda2880bda009266dda7c4baff660b95ca64540"] for line in lock.splitlines())


def test_the_adapter_pads_with_the_mean_colour_and_keeps_the_photo():
    from xai_vlm.backends.families import LlavaAdapter
    a = LlavaAdapter(MODEL_TIERS["llava15-13b"])
    a.processor = type("P", (), {"image_processor": type("IP", (), {"image_mean": [0.5, 0.25, 0.0]})()})()
    photo = Image.new("RGB", (1200, 900), (10, 20, 30))
    sq = a.prepare_image(photo)
    assert sq.size == (1200, 1200)
    assert sq.getpixel((5, 5)) == (127, 63, 0) and sq.getpixel((5, 1195)) == (127, 63, 0)
    assert sq.getpixel((600, 600)) == (10, 20, 30)


STUDY_ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, STUDY_ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_stage4_masks_llava15_with_black_only():
    assert _load("s4_l15", "04_descriptive_accuracy.py").methods_for("llava15-13b") == ("black",)


def test_stage5_scores_the_region_in_the_grid_frame():
    s5 = _load("s5_l15", "05_sparsity.py")
    top = (600.0, 0.0, 900.0, 225.0)            # photo top; square (600, 150, 900, 375)

    class _Backend:
        def attention(self, image, rule_id):
            g = np.zeros((4, 4))
            g[1, 2] = 1.0           # square rows 300-600: inside the region only in the square frame
            return g

    row = {"image_id": "a", "rule_id": "rule_1", "verdict": "YES", "source": "model",
           "region": str(top), "image_w": "1200", "image_h": "900"}
    img = Image.new("RGB", (1200, 900))
    framed = s5.make_work_fn(_Backend(), lambda _: img,
                             frame_fn=lambda box, size: frames.to_grid_frame("norm1_padsq", box, size))(row)
    assert framed["mass_inside_region"] == 1.0
    assert framed["region_area_fraction"] == round((300 * 225) / (1200 * 1200), 4)
    plain = s5.make_work_fn(_Backend(), lambda _: img)(row)       # the photo frame misses it
    assert plain["mass_inside_region"] == 0.0


def test_stage5_uses_the_padded_frame_only_for_llava15():
    s5 = _load("s5_l15b", "05_sparsity.py")
    assert s5.grid_frame_fn("qwen7b-bf16") is None and s5.grid_frame_fn("llavaov-7b") is None
    f = s5.grid_frame_fn("llava15-13b")
    assert f(TRUE, (1200, 900)) == ((600.0, 600.0, 900.0, 825.0), (1200, 1200))
