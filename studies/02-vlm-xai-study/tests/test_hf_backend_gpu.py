"""The shared backend with real weights. Requires CUDA: run with --gpu.

Exact agreement with the frozen backend is checked by scripts/20_backend_parity.py;
these tests check that the shared backend is usable on its own.
"""
import os

import pytest

from xai_vlm import config, rules
from xai_vlm.backends import Answer, Backend

# The default test tier (Qwen2.5-VL-7B) is an environment-A model; an env B tier runs
# this module through cluster/gpu_identity.sbatch with XAI_TEST_TIER set.
pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not os.environ.get("XAI_TEST_TIER")
                                 and config.transformers_version() != config.FROZEN_TRANSFORMERS,
                                 reason="default Qwen2.5-VL test tier runs in environment A only")]


@pytest.fixture(scope="module")
def backend():
    from xai_vlm.backends.hf import HFVLMBackend
    # XAI_TEST_TIER runs this module on another tier (cluster batch A: 3B, 7B, 32B).
    b = HFVLMBackend(tier=os.environ.get("XAI_TEST_TIER") or "qwen7b-4bit")
    yield b
    # Free the weights AND reset the peak counter. This module sorts before
    # test_qwen_backend.py, whose VRAM-budget test reads max_memory_allocated();
    # without both, it measures this model's peak, not its own (job 488516).
    import gc

    import torch
    b.adapter.model = b.adapter.processor = None
    del b
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@pytest.fixture
def photo():
    import itertools

    from xai_pilot.data import load_construction_site
    row = next(r for r in itertools.islice(
        load_construction_site(split="test", streaming=True), 200)
        if r["image_id"] == "0000102")
    return row["image"].convert("RGB")


def test_satisfies_the_protocol(backend):
    assert isinstance(backend, Backend)


def test_answer_parses(backend, photo):
    a = backend.answer(photo, "rule_1")
    assert isinstance(a, Answer) and a.ok


def test_attention_grid_is_the_images_token_grid(backend, photo):
    g = backend.attention(photo, "rule_1")
    assert g is not None and g.shape == backend.patch_grid(photo)


def test_token_ablation_records_provenance(backend, photo):
    a = backend.answer_masked(photo, "rule_1", (100, 100, 400, 400), method="tokens")
    assert a.intervention == "tokens"


def _embeds_replies(backend, photo):
    import torch
    out = {}
    for rule_id in rules.RULE_IDS:
        inputs = backend.adapter.build_inputs(backend.adapter.prepare_image(photo),
                                              backend._prompt(rule_id))
        keep = torch.ones(inputs["input_ids"].shape[1], dtype=torch.bool)
        out[rule_id] = (backend._generate_from_embeds(inputs, keep),
                        backend.answer(photo, rule_id).raw_text)
    return out


def test_embeds_path_with_nothing_removed_is_the_clean_reply(backend, photo, monkeypatch):
    # Calls the embeds path directly: _answer_token_ablated short-cuts to answer()
    # when nothing is dropped, so going through it would pass trivially.
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "preserved")
    for rule_id, (embeds_reply, clean_reply) in _embeds_replies(backend, photo).items():
        assert embeds_reply == clean_reply, rule_id


@pytest.mark.xfail(reason="the legacy fault: 1-D positions on the embeds path (2026-11-22). "
                   "Not strict, so it documents without gating every chain; XPASS means "
                   "the four replies happened to survive the lost positions.", strict=False)
def test_legacy_embeds_path_loses_the_clean_reply(backend, photo, monkeypatch):
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")
    replies = _embeds_replies(backend, photo)
    assert all(e == c for e, c in replies.values())


def test_processed_image_respects_the_shared_pixel_budget(backend, photo):
    t_, h, w = backend.adapter.build_inputs(backend.adapter.prepare_image(photo),
                                            backend._prompt("rule_1"))["image_grid_thw"][0].tolist()
    patch = backend.adapter._patch()
    assert h * w * patch * patch <= config.MAX_PIXELS
