"""Token ablation and the 2-D image positions (found 2026-11-22).

The token-ablated reply is generated from inputs_embeds alone. Without input_ids
and image_grid_thw, Qwen2.5-VL's get_rope_index falls back to 1-D text positions
for every token, so the legacy ablation also strips the spatial position of every
image token it keeps. XAI_ABLATION_POSITIONS=preserved pins the clean run's
positions (kept columns only); legacy stays the default so frozen files reproduce.
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from xai_vlm import config
from xai_vlm.config import MODEL_TIERS

torch = pytest.importorskip("torch")
SRC = Path(__file__).resolve().parents[1] / "src"


def _flag_in_a_fresh_process(value):
    """Read the flag as a fresh interpreter does. Not importlib.reload: reloading
    config makes a new ModelSpec class and breaks isinstance checks in later tests."""
    env = {k: v for k, v in os.environ.items() if k != "XAI_ABLATION_POSITIONS"}
    if value is not None:
        env["XAI_ABLATION_POSITIONS"] = value
    return subprocess.run([sys.executable, "-c", "from xai_vlm import config; print(config.ABLATION_POSITIONS)"],
                          env={**env, "PYTHONPATH": str(SRC)}, capture_output=True, text=True)


def test_ablation_positions_flag_defaults_to_legacy():
    assert _flag_in_a_fresh_process(None).stdout.strip() == "legacy"
    assert _flag_in_a_fresh_process("").stdout.strip() == "legacy"     # `env X= cmd` clears it
    assert _flag_in_a_fresh_process("preserved").stdout.strip() == "preserved"
    bad = _flag_in_a_fresh_process("bogus")
    assert bad.returncode != 0 and "ValueError" in bad.stderr


def test_preserved_positions_are_fingerprinted_and_legacy_adds_nothing(monkeypatch):
    monkeypatch.setattr(config, "BACKEND", "hf")
    monkeypatch.setattr(config, "transformers_version", lambda: config.FROZEN_TRANSFORMERS)
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")
    assert "ablation_positions" not in config.backend_fingerprint("qwen7b-bf16")
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "preserved")
    assert config.backend_fingerprint("qwen7b-bf16")["ablation_positions"] == "preserved"


def test_the_frozen_class_refuses_preserved_positions(monkeypatch):
    # The fix lives in the shared backend only; a frozen tier must go through it.
    from xai_vlm.backends.load import backend_class
    monkeypatch.setattr(config, "BACKEND", "legacy")
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "preserved")
    with pytest.raises(ValueError, match="XAI_BACKEND=hf"):
        backend_class("qwen7b-bf16")
    monkeypatch.setattr(config, "BACKEND", "hf")
    backend_class("qwen7b-bf16")                         # fine through the shared class


class _FakeRopeOwner:
    """The two library layouts: 4.49 recomputes through get_rope_index at prefill
    (input_ids is None on the embeds path); 5.x goes through compute_3d_position_ids."""

    def __init__(self):
        self.rope_deltas = None

    def get_rope_index(self, input_ids=None, image_grid_thw=None, attention_mask=None, **kw):
        n = (input_ids if input_ids is not None else attention_mask).shape[1]
        # "full" positions: 3 x 1 x n, image tokens at 1..4 share small 2-D positions.
        pos = torch.arange(n).view(1, 1, n).repeat(3, 1, 1)
        if input_ids is not None:
            pos[1, 0, 1:5] = torch.tensor([0, 0, 1, 1])
        return pos, (pos.max() + 1 - n).view(1, 1)


def _adapter_with(owner):
    from xai_vlm.backends.families import Qwen25VLAdapter
    a = Qwen25VLAdapter(MODEL_TIERS["qwen7b-bf16"])
    a.model = SimpleNamespace(model=SimpleNamespace(), rope_deltas=None)
    a._rope_owner = lambda: owner
    return a


def test_ablation_context_pins_the_kept_columns_of_the_clean_positions():
    owner = _FakeRopeOwner()
    a = _adapter_with(owner)
    inputs = {"input_ids": torch.zeros(1, 8, dtype=torch.long),
              "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "attention_mask": torch.ones(1, 8, dtype=torch.long)}
    keep = torch.tensor([True, True, False, True, True, True, True, True])
    full, _ = owner.get_rope_index(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    with a.ablation_context(inputs, keep):
        pos, delta = owner.get_rope_index(None, attention_mask=torch.ones(1, 7))
    assert torch.equal(pos, full[:, :, keep])
    assert delta.item() == int(full[:, :, keep].max()) + 1 - 7
    # Outside the context the library's own method is back.
    pos, _ = owner.get_rope_index(None, attention_mask=torch.ones(1, 7))
    assert pos.shape[-1] == 7 and torch.equal(pos[1, 0], torch.arange(7))


def test_ablation_context_with_nothing_removed_gives_the_clean_positions():
    owner = _FakeRopeOwner()
    a = _adapter_with(owner)
    inputs = {"input_ids": torch.zeros(1, 8, dtype=torch.long),
              "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "attention_mask": torch.ones(1, 8, dtype=torch.long)}
    full, full_delta = owner.get_rope_index(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    with a.ablation_context(inputs, torch.ones(8, dtype=torch.bool)):
        pos, delta = owner.get_rope_index(None, attention_mask=torch.ones(1, 8))
    assert torch.equal(pos, full) and torch.equal(delta, full_delta)


def test_the_base_adapter_context_does_nothing():
    from xai_vlm.backends.families import Adapter
    a = Adapter(MODEL_TIERS["llama32v-11b"])
    with a.ablation_context({}, torch.ones(3, dtype=torch.bool)):
        pass


# --- Qwen3-VL: deepstack features (D-deepstack, 2026-11-22) --------------------

def test_qwen3vl_registered():
    spec = MODEL_TIERS["qwen3vl-8b"]
    assert (spec.family, spec.box_convention, spec.env) == ("qwen3_vl", "norm1000", "B")
    assert spec.repo_id == "Qwen/Qwen3-VL-8B-Instruct" and spec.quantization == "none"
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["qwen3vl-8b", "Qwen/Qwen3-VL-8B-Instruct",
                                    "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"]
               for line in lock.splitlines())


class _FakeCache:
    def __init__(self, n):
        self.n = n

    def get_seq_length(self):
        return self.n


class _FakeLanguageModel:
    def __init__(self):
        self.calls = []

    def forward(self, inputs_embeds=None, past_key_values=None, visual_pos_masks=None,
                deepstack_visual_embeds=None, **kw):
        self.calls.append((visual_pos_masks, deepstack_visual_embeds))
        return "out"

    def __call__(self, *a, **kw):            # nn.Module.__call__ dispatches to self.forward
        return self.forward(*a, **kw)


def _qwen3_adapter():
    from xai_vlm.backends.families import Qwen3VLAdapter
    a = Qwen3VLAdapter(MODEL_TIERS["qwen3vl-8b"])
    lm = _FakeLanguageModel()
    a.model = SimpleNamespace(model=SimpleNamespace(language_model=lm),
                              config=SimpleNamespace(image_token_id=7))
    a._rope_owner = lambda: _FakeRopeOwner()
    # two deepstack layers, four image tokens (ids at positions 1..4), hidden size 2
    feats = [torch.arange(8.).view(4, 2), torch.arange(8., 16.).view(4, 2)]
    a._image_features = lambda inputs: (torch.zeros(4, 2), feats)
    return a, lm, feats


def _qwen3_inputs():
    ids = torch.tensor([[1, 7, 7, 7, 7, 2, 3, 4]])
    return {"input_ids": ids, "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long)}


def test_deepstack_hook_supplies_the_kept_tokens_features_on_prefill_only():
    a, lm, feats = _qwen3_adapter()
    keep = torch.tensor([True, True, False, True, True, True, True, True])   # drop image token 2
    with a.ablation_context(_qwen3_inputs(), keep):
        lm(inputs_embeds=torch.zeros(1, 7, 2), past_key_values=_FakeCache(0))   # prefill
        lm(inputs_embeds=torch.zeros(1, 1, 2), past_key_values=_FakeCache(7))   # decode
    (mask, ds), (mask_dec, ds_dec) = lm.calls
    assert mask.tolist() == [[False, True, True, True, False, False, False]]
    assert [d.tolist() for d in ds] == [feats[0][[0, 2, 3]].tolist(), feats[1][[0, 2, 3]].tolist()]
    assert mask_dec is None and ds_dec is None
    # The library's own forward is back once the context closes.
    assert "forward" not in vars(lm)


def test_deepstack_hook_with_nothing_removed_supplies_every_feature():
    a, lm, feats = _qwen3_adapter()
    with a.ablation_context(_qwen3_inputs(), torch.ones(8, dtype=torch.bool)):
        lm(inputs_embeds=torch.zeros(1, 8, 2), past_key_values=None)
    mask, ds = lm.calls[0]
    assert mask.tolist() == [[False, True, True, True, True, False, False, False]]
    assert all(torch.equal(d, f) for d, f in zip(ds, feats))


# --- the logits processors' context (root cause of the failed identity check) --
# Qwen2.5-VL ships repetition_penalty=1.05, applied over every token in input_ids.
# generate(inputs_embeds=...) alone has an empty input_ids, so the penalty never saw
# the prompt; the clean run's did. With the penalty at 1.0 the two replies were
# byte-identical (diag job 494487), with it at 1.05 they were not (494486).

class _FakeModel:
    def __init__(self):
        self.kw = None

    def generate(self, **kw):
        self.kw = kw
        prompt = kw.get("input_ids")
        new = torch.tensor([[90, 91]])
        return new if prompt is None else torch.cat([prompt, new], dim=1)


class _FakeProcessor:
    def batch_decode(self, out, **kw):
        return [" ".join(str(int(t)) for t in out[0])]


def _embeds_backend():
    from xai_vlm.backends.hf import HFVLMBackend
    b = HFVLMBackend.for_testing("qwen7b-bf16", model=_FakeModel(), processor=_FakeProcessor())
    b.adapter.multimodal_embeds = lambda inputs: torch.zeros(1, 4, 3)
    return b


_INPUTS = {"input_ids": torch.tensor([[1, 7, 7, 2]]), "attention_mask": torch.ones(1, 4, dtype=torch.long),
           "image_grid_thw": torch.tensor([[1, 2, 2]])}


def test_preserved_generation_sees_the_kept_prompt_ids(monkeypatch):
    b = _embeds_backend()
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "preserved")
    monkeypatch.setattr(b.adapter, "ablation_context", lambda inputs, keep: __import__("contextlib").nullcontext())
    keep = torch.tensor([True, True, False, True])
    reply = b._generate_from_embeds(_INPUTS, keep)
    assert b.model.kw["input_ids"].tolist() == [[1, 7, 2]]
    assert b.model.kw["inputs_embeds"].shape[1] == 3
    assert reply == "90 91"                       # the prompt is stripped from the output


def test_legacy_generation_is_unchanged(monkeypatch):
    b = _embeds_backend()
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")
    reply = b._generate_from_embeds(_INPUTS, torch.tensor([True, True, False, True]))
    assert "input_ids" not in b.model.kw and reply == "90 91"


def test_qwen3vl_pins_the_up_front_generation_positions_too():
    """transformers 5.20 computes Qwen3-VL's 4-row position ids once, in
    _prepare_position_ids_for_generation; without mm_token_type_ids/image_grid_thw
    (the embeds path) it falls back to text positions and rope_deltas 0 (diag
    494500: max|diff| 474). The context returns [text row; 3-D rows], kept columns."""
    a, lm, feats = _qwen3_adapter()
    owner = _FakeRopeOwner()
    a._rope_owner = lambda: owner
    class _Gen(SimpleNamespace):                     # a class method, as on the real model
        def _prepare_position_ids_for_generation(self, t, kw):
            return "library"
    a.model = _Gen(**vars(a.model))
    keep = torch.tensor([True, True, False, True, True, True, True, True])
    full, _ = owner.get_rope_index(_qwen3_inputs()["input_ids"], attention_mask=_qwen3_inputs()["attention_mask"])
    with a.ablation_context(_qwen3_inputs(), keep):
        pos = a.model._prepare_position_ids_for_generation(None, {})
    assert pos.shape == (4, 1, 7)
    assert pos[0, 0].tolist() == [0, 1, 3, 4, 5, 6, 7]          # clean text positions, kept
    assert torch.equal(pos[1:], full[:, :, keep])
    assert owner.rope_deltas.item() == int(full[:, :, keep].max()) + 1 - 7
    assert a.model._prepare_position_ids_for_generation(None, {}) == "library"


# --- Qwen3.5: Qwen3-VL's processor and positions, no DeepStack (2026-12-02) ------

def test_qwen35_registered():
    spec = MODEL_TIERS["qwen35-9b"]
    assert (spec.family, spec.box_convention, spec.env) == ("qwen3_5", "norm1000", "B")
    assert spec.repo_id == "Qwen/Qwen3.5-9B" and spec.quantization == "none"
    assert spec.supports_attention and spec.token_ablation
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["qwen35-9b", "Qwen/Qwen3.5-9B",
                                    "c202236235762e1c871ad0ccb60c8ee5ba337b9a"]
               for line in lock.splitlines())


def test_qwen35_turns_thinking_off_in_the_chat_template():
    from xai_vlm.backends.families import ADAPTERS
    a = ADAPTERS["qwen3_5"](MODEL_TIERS["qwen35-9b"])
    seen = {}

    class _Proc:
        def apply_chat_template(self, messages, **kw):
            seen.update(kw)
            return SimpleNamespace(to=lambda device: "inputs")

    a.processor, a.model = _Proc(), SimpleNamespace(device="cpu")
    assert a.build_inputs(object(), "q") == "inputs"
    assert seen["enable_thinking"] is False and seen["tokenize"] is True


def test_without_deepstack_the_language_model_is_left_alone():
    """Qwen3.5 has no DeepStack layers; its language model takes no deepstack kwargs,
    so the context must not wrap it -- only the positions are pinned."""
    a, lm, _ = _qwen3_adapter()
    a._image_features = lambda inputs: (torch.zeros(4, 2), [])
    keep = torch.tensor([True, True, False, True, True, True, True, True])
    with a.ablation_context(_qwen3_inputs(), keep):
        assert "forward" not in vars(lm)
        assert "_prepare_position_ids_for_generation" in vars(a.model)
    assert "_prepare_position_ids_for_generation" not in vars(a.model)
