"""The shared Hugging Face VLM backend (roster step 2), without weights.

What must hold before any new model is run:

* the frozen Qwen2.5-VL arm is untouched by default (XAI_BACKEND=legacy), and the
  generic backend reproduces it exactly where it can be checked on CPU;
* every coordinate convention maps a known box to the same original-image box;
* only the REGION line of the prompt varies between conventions;
* the token and attention arithmetic is the legacy arithmetic, factored out.
"""
import random
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from xai_vlm import config, frames, rules
from xai_vlm.config import MODEL_TIERS

torch = pytest.importorskip("torch")

IMG = Image.new("RGB", (1200, 900))
TRUE = (600.0, 450.0, 900.0, 675.0)      # the box every convention below describes


def _reply(region: str) -> str:
    return f"REASON: no hat\nREGION: {region}\nANSWER: YES"


# ------------------------------------------------------------------ conventions
@pytest.mark.parametrize("convention,region,input_size", [
    ("input_px", "(406, 294, 609, 441)", (812, 588)),     # Qwen2.5-VL, resized frame
    ("norm1000", "(500, 500, 750, 750)", None),           # Qwen2-VL, InternVL, GLM
    ("norm1", "(0.5, 0.5, 0.75, 0.75)", None),            # LLaVA family
])
def test_every_convention_maps_a_known_box_to_the_original_frame(convention, region, input_size):
    p = frames.parse_in_convention(_reply(region), convention, IMG.size, input_size)
    assert p.verdict == "YES"
    assert p.region == pytest.approx(TRUE, abs=0.75)


def test_input_px_reproduces_the_rescaled_qwen_path_exactly():
    raw = _reply("(406, 294, 609, 441)")
    want = frames.region_from_reply(raw, IMG.size, (812, 588))
    assert frames.parse_in_convention(raw, "input_px", IMG.size, (812, 588)).region == want


def test_norm1_is_strict_and_not_mistaken_for_the_pixel_heuristic():
    p = frames.parse_in_convention(_reply("(0.5, 0.5, 0.75, 0.75)"), "norm1", IMG.size, None)
    assert p.strict


def test_out_of_range_boxes_are_clamped_and_flagged():
    p = frames.parse_in_convention(_reply("(500, 500, 1200, 750)"), "norm1000", IMG.size, None)
    assert p.region[2] == pytest.approx(1200.0)
    assert not p.strict


def test_verdict_only_models_keep_the_verdict_and_drop_the_region():
    p = frames.parse_in_convention(_reply("(406, 294, 609, 441)"), "none", IMG.size, None)
    assert p.verdict == "YES" and p.region is None and p.reason == "no hat"


def test_an_unknown_convention_is_refused():
    with pytest.raises(ValueError):
        frames.parse_in_convention(_reply("NONE"), "points", IMG.size, None)


def test_input_px_without_the_input_frame_is_refused():
    with pytest.raises(ValueError):
        frames.parse_in_convention(_reply("(1, 2, 3, 4)"), "input_px", IMG.size, None)


# ----------------------------------------------------------------------- prompt
def test_the_default_prompt_is_byte_identical_to_the_frozen_one():
    for r in rules.RULE_IDS:
        frozen = f"{rules.RULES[r].question}\n\n{rules.RESPONSE_FORMAT}"
        assert rules.prompt_for(r) == frozen
        assert rules.prompt_for(r, "input_px") == frozen


@pytest.mark.parametrize("convention,needle", [("norm1000", "0 to 1000"), ("norm1", "0 to 1")])
def test_only_the_region_line_changes_between_conventions(convention, needle):
    base = rules.prompt_for("rule_1").splitlines()
    other = rules.prompt_for("rule_1", convention).splitlines()
    assert len(base) == len(other)
    diff = [(a, b) for a, b in zip(base, other) if a != b]
    assert len(diff) == 1 and diff[0][0].startswith("REGION:") and needle in diff[0][1]


def test_an_unknown_prompt_convention_is_refused():
    with pytest.raises(ValueError):
        rules.prompt_for("rule_1", "points")


# --------------------------------------------------------------- registry/flag
def test_every_tier_names_a_known_family_and_convention():
    from xai_vlm.backends.families import ADAPTERS
    for spec in MODEL_TIERS.values():
        assert spec.family in ADAPTERS, spec.name
        assert spec.box_convention in frames.CONVENTIONS, spec.name
        assert spec.env in ("A", "B"), spec.name


def test_frozen_tiers_keep_their_old_defaults():
    for t in ("qwen7b-4bit", "qwen7b-bf16"):
        s = MODEL_TIERS[t]
        assert (s.family, s.box_convention, s.env, s.legacy_region_frame) == \
            ("qwen2_5_vl", "input_px", "A", True)


@pytest.mark.parametrize("tier,repo", [("qwen3b-bf16", "Qwen/Qwen2.5-VL-3B-Instruct"),
                                       ("qwen32b-4bit", "Qwen/Qwen2.5-VL-32B-Instruct"),
                                       ("qwen32b-bf16", "Qwen/Qwen2.5-VL-32B-Instruct"),
                                       ("qwen2-2b", "Qwen/Qwen2-VL-2B-Instruct")])
def test_new_size_arms_are_registered_and_pinned(tier, repo):
    s = MODEL_TIERS[tier]
    assert s.repo_id == repo and not s.legacy_region_frame
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:2] == [tier, repo] for line in lock.splitlines()
               if line and not line.startswith("#"))


def test_legacy_flag_keeps_the_frozen_class_for_frozen_tiers(monkeypatch):
    from xai_vlm.backends.hf import HFVLMBackend
    from xai_vlm.backends.load import backend_class
    from xai_vlm.backends.qwen import QwenBackend
    monkeypatch.setattr(config, "BACKEND", "legacy")
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")   # chains export preserved
    assert backend_class("qwen7b-4bit") is QwenBackend
    assert backend_class("qwen7b-bf16") is QwenBackend
    # New tiers have no frozen output, so they always take the shared backend.
    assert backend_class("qwen3b-bf16") is HFVLMBackend
    monkeypatch.setattr(config, "BACKEND", "hf")
    assert backend_class("qwen7b-4bit") is HFVLMBackend


def test_backend_fingerprint_is_empty_only_for_the_frozen_path(monkeypatch):
    monkeypatch.setattr(config, "BACKEND", "legacy")
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")
    monkeypatch.setattr(config, "transformers_version", lambda: config.FROZEN_TRANSFORMERS)
    assert config.backend_fingerprint("qwen7b-4bit") == {}
    assert config.backend_fingerprint("qwen3b-bf16") == {"backend": "hf",
                                                         "box_convention": "input_px"}
    monkeypatch.setattr(config, "BACKEND", "hf")
    assert config.backend_fingerprint("qwen7b-4bit")["backend"] == "hf"


def test_a_library_other_than_environment_As_is_fingerprinted(monkeypatch):
    monkeypatch.setattr(config, "BACKEND", "legacy")
    monkeypatch.setattr(config, "ABLATION_POSITIONS", "legacy")
    monkeypatch.setattr(config, "transformers_version", lambda: config.FROZEN_TRANSFORMERS)
    assert config.backend_fingerprint("qwen7b-bf16") == {}
    monkeypatch.setattr(config, "transformers_version", lambda: "5.20.2")
    assert config.backend_fingerprint("qwen7b-bf16") == {"transformers": "5.20.2"}
    assert config.backend_fingerprint("qwen3b-bf16")["transformers"] == "5.20.2"


def test_qwen_adapter_finds_its_modules_in_either_library_layout():
    from xai_vlm.backends.families import Qwen25VLAdapter
    from xai_vlm.config import MODEL_TIERS
    emb, vis = object(), object()
    a = Qwen25VLAdapter(MODEL_TIERS["qwen7b-bf16"])
    # transformers 4.49: model.visual, model.model.embed_tokens
    a.model = SimpleNamespace(visual=vis, get_input_embeddings=lambda: emb)
    assert a._visual() is vis and a._embed() is emb
    # transformers 5: the vision tower under model.model
    a.model = SimpleNamespace(model=SimpleNamespace(visual=vis), get_input_embeddings=lambda: emb)
    assert a._visual() is vis


def test_a_bad_backend_flag_is_refused(monkeypatch):
    monkeypatch.setenv("XAI_BACKEND", "nonsense")
    import importlib
    with pytest.raises(ValueError):
        importlib.reload(config)
    monkeypatch.delenv("XAI_BACKEND")
    importlib.reload(config)


@pytest.mark.parametrize("script", ["00_feasibility_gate", "02_baseline_inference",
                                    "04_descriptive_accuracy", "05_sparsity",
                                    "06_stability", "08_robustness"])
def test_every_model_stage_goes_through_the_factory(script):
    from xai_vlm.config import STUDY_ROOT
    text = (STUDY_ROOT / "scripts" / f"{script}.py").read_text(encoding="utf-8")
    assert "QwenBackend(" not in text and "load_backend(" in text
    if script != "00_feasibility_gate":
        assert "**config.backend_fingerprint(model)" in text


# ------------------------------------------------- legacy arithmetic, factored
def _legacy_keep(region, size, rows, cols, n):
    """The loop in QwenBackend._answer_token_ablated, verbatim."""
    w, h = size
    x0, y0, x1, y1 = region
    keep = torch.ones(n, dtype=torch.bool)
    for i in range(n):
        r, c = divmod(i, cols)
        px0, py0 = c * w / cols, r * h / rows
        px1, py1 = (c + 1) * w / cols, (r + 1) * h / rows
        if not (px1 <= x0 or px0 >= x1 or py1 <= y0 or py0 >= y1):
            keep[i] = False
    return keep


def test_token_cells_match_the_legacy_loop():
    from xai_vlm.backends.hf import cells_to_keep
    rng = random.Random(0)
    for _ in range(200):
        x0, y0 = rng.uniform(0, 1100), rng.uniform(0, 800)
        region = (x0, y0, x0 + rng.uniform(1, 400), y0 + rng.uniform(1, 400))
        rows, cols = rng.choice([(21, 29), (29, 21), (16, 16)])
        assert torch.equal(cells_to_keep(region, (1200, 900), rows, cols, rows * cols),
                           _legacy_keep(region, (1200, 900), rows, cols, rows * cols))


def test_attention_aggregation_matches_the_legacy_loop():
    from xai_vlm.backends.hf import aggregate_attention
    g = torch.Generator().manual_seed(0)
    prompt_len, total, rows, cols = 40, 50, 3, 4
    positions = torch.arange(10, 10 + rows * cols)
    layers = [torch.rand(1, 4, total, total, generator=g) for _ in range(3)]
    acc = None
    for layer in layers:                         # QwenBackend.attention, verbatim
        row = layer[0].float().mean(dim=0)[prompt_len:][:, positions].mean(dim=0)
        acc = row if acc is None else acc + row
    flat = (acc / 3).numpy().reshape(rows, cols)
    want = flat / flat.max()
    got = aggregate_attention(layers, prompt_len, positions, rows, cols)
    assert np.array_equal(got, want)


def test_attention_refuses_a_wrong_layout():
    from xai_vlm.backends.hf import aggregate_attention
    layers = [torch.rand(1, 2, 30, 30)]
    assert aggregate_attention(layers, 20, torch.arange(12), 5, 5) is None
    assert aggregate_attention([], 20, torch.arange(12), 3, 4) is None


# ------------------------------------------- Qwen2.5 adapter against legacy
def _qwen_pair():
    from xai_vlm.backends.hf import HFVLMBackend
    from xai_vlm.backends.qwen import QwenBackend
    cfg = SimpleNamespace(vision_config=SimpleNamespace(patch_size=14, spatial_merge_size=2),
                          image_token_id=151655)
    legacy = QwenBackend.__new__(QwenBackend)
    legacy.model = SimpleNamespace(config=cfg)
    new = HFVLMBackend.for_testing("qwen7b-4bit", model=SimpleNamespace(config=cfg))
    return legacy, new


@pytest.mark.parametrize("flag", ["legacy", "rescaled"])
def test_qwen_adapter_parses_exactly_as_the_frozen_backend(monkeypatch, flag):
    legacy, new = _qwen_pair()
    monkeypatch.setattr(config, "REGION_FRAME", flag)
    inputs = {"image_grid_thw": torch.tensor([[1, 42, 58]])}
    for region in ["(406, 294, 609, 441)", "NONE", "(0.1, 0.2, 0.3, 0.4)", "(900, 10, 5, 700)"]:
        raw = _reply(region)
        assert new._parse(raw, IMG, inputs) == legacy._parse(raw, IMG, inputs)


def test_new_qwen_tiers_are_always_read_in_the_input_frame(monkeypatch):
    from xai_vlm.backends.hf import HFVLMBackend
    cfg = SimpleNamespace(vision_config=SimpleNamespace(patch_size=14, spatial_merge_size=2))
    b = HFVLMBackend.for_testing("qwen3b-bf16", model=SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "REGION_FRAME", "legacy")
    p = b._parse(_reply("(406, 294, 609, 441)"), IMG, {"image_grid_thw": torch.tensor([[1, 42, 58]])})
    assert p.region == pytest.approx(TRUE, abs=0.75)


def test_qwen_adapter_grid_and_tokens_match_the_frozen_backend():
    legacy, new = _qwen_pair()
    ids = torch.tensor([[1, 2] + [151655] * 6 + [3]])
    inputs = {"image_grid_thw": torch.tensor([[1, 4, 6]]), "input_ids": ids}
    legacy.processor = SimpleNamespace(tokenizer=None)
    assert new.adapter.grid(inputs) == legacy._grid_from_inputs(inputs) == (2, 3)
    assert torch.equal(new.adapter.image_token_positions(inputs),
                       legacy.image_token_positions(inputs))


# ------------------------------------------------------- D3 and verdict-only
def test_every_non_qwen_model_gets_the_shared_pixel_budget():
    from xai_vlm.backends.families import fit_pixel_budget
    out = fit_pixel_budget(Image.new("RGB", (1200, 900)))
    assert out.size[0] * out.size[1] <= config.MAX_PIXELS
    assert abs(out.size[0] / out.size[1] - 1200 / 900) < 0.01
    small = Image.new("RGB", (640, 480))
    assert fit_pixel_budget(small) is small            # never enlarged


def test_qwen_keeps_handing_the_processor_the_original_image():
    from xai_vlm.backends.families import Qwen25VLAdapter
    img = Image.new("RGB", (1200, 900))
    assert Qwen25VLAdapter(MODEL_TIERS["qwen7b-4bit"]).prepare_image(img) is img


def test_llama_is_registered_as_verdict_only():
    s = MODEL_TIERS["llama32v-11b"]
    assert (s.family, s.box_convention, s.supports_attention) == ("mllama", "none", False)
    from xai_vlm.backends.hf import HFVLMBackend
    b = HFVLMBackend.for_testing("llama32v-11b", model=SimpleNamespace(config=None))
    assert b.adapter.grid({}) is None                  # attention, ablation: not applicable
    p = b._parse(_reply("(406, 294, 609, 441)"), IMG, {})
    assert p.verdict == "YES" and p.region is None


# ------------------------------------------------------------------ Qwen2-VL
def test_qwen2_vl_shares_qwen25s_inputs_and_grid_but_answers_in_0_to_1000():
    """Roster 5. Same processor, 14 px patches merged 2x2 and <|image_pad|> tokens
    as Qwen2.5-VL, so the token grid, ablation and attention code is inherited;
    only the model class and the box convention differ."""
    from xai_vlm.backends.families import Qwen25VLAdapter, Qwen2VLAdapter
    s = MODEL_TIERS["qwen2-2b"]
    assert (s.family, s.box_convention, s.supports_attention, s.env) ==         ("qwen2_vl", "norm1000", True, "A")
    assert issubclass(Qwen2VLAdapter, Qwen25VLAdapter)
    assert Qwen2VLAdapter.model_class == "Qwen2VLForConditionalGeneration"
    assert Qwen25VLAdapter.model_class == "Qwen2_5_VLForConditionalGeneration"
    img = Image.new("RGB", (1200, 900))
    assert Qwen2VLAdapter(s).prepare_image(img) is img    # processor applies the budget
    from xai_vlm.backends.hf import HFVLMBackend
    b = HFVLMBackend.for_testing("qwen2-2b", model=SimpleNamespace(config=None))
    assert "0 to 1000" in b._prompt("rule_1")
    assert b._parse(_reply("(500, 500, 750, 750)"), IMG, {}).region == pytest.approx(TRUE, abs=0.75)


# ------------------------------------------------------------ LLaVA-OneVision
def test_llava_onevision_is_registered_as_box_only():
    """Roster 13. AnyRes tiles: no single row-major grid, so attention and token
    ablation are not applicable (D4); boxes in 0-1 over the image."""
    s = MODEL_TIERS["llavaov-7b"]
    assert (s.family, s.box_convention, s.supports_attention, s.env, s.quantization) == \
        ("llava_onevision", "norm1", False, "A", "none")
    assert s.repo_id == "llava-hf/llava-onevision-qwen2-7b-ov-hf"
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["llavaov-7b", s.repo_id, "0d50680527681998e456c7b78950205bedd8a068"]
               for line in lock.splitlines())
    from xai_vlm.backends.hf import HFVLMBackend
    b = HFVLMBackend.for_testing("llavaov-7b", model=SimpleNamespace(config=None))
    assert b.adapter.grid({}) is None and b.adapter.patch_grid(None) == (0, 0)
    assert b.adapter.prepare_image(Image.new("RGB", (1200, 900))).size[0] * \
        b.adapter.prepare_image(Image.new("RGB", (1200, 900))).size[1] <= config.MAX_PIXELS
    assert b._parse(_reply("(0.5, 0.5, 0.75, 0.75)"), IMG, {}).region == pytest.approx(TRUE, abs=0.75)


def test_teacher_forcing_extends_per_token_type_ids_over_the_reply():
    """transformers 5.x processors return mm_token_type_ids (one per prompt token).
    The attention read-out runs one forward over prompt + reply, so the ids must
    cover the reply too -- as zeros (text), the way generate() extends them. Left at
    prompt length, Qwen3-VL's get_rope_index raised IndexError (job 493492)."""
    from xai_vlm.backends.hf import teacher_forcing_extras
    inputs = {"input_ids": torch.zeros(1, 5, dtype=torch.long),
              "attention_mask": torch.ones(1, 5, dtype=torch.long),
              "mm_token_type_ids": torch.tensor([[0, 1, 1, 0, 0]]),
              "pixel_values": torch.ones(2, 3)}
    rest = teacher_forcing_extras(inputs, total_len=8)
    assert set(rest) == {"mm_token_type_ids", "pixel_values"}
    assert rest["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]]
    assert rest["pixel_values"] is inputs["pixel_values"]
    # transformers 4.49 processors return no such ids: nothing changes.
    assert set(teacher_forcing_extras({"input_ids": 1, "attention_mask": 1, "pixel_values": 2}, 8)) == {"pixel_values"}


# ------------------------------------------------------------------ InternVL3.5
def test_internvl_is_registered_as_box_only_in_environment_b():
    """Roster 8. Dynamic 448 px tiles plus a thumbnail: no single grid (D4)."""
    s = MODEL_TIERS["internvl35-8b"]
    assert (s.family, s.box_convention, s.supports_attention, s.env, s.quantization) == \
        ("internvl", "norm1000", False, "B", "none")
    assert s.repo_id == "OpenGVLab/InternVL3_5-8B-HF"
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["internvl35-8b", s.repo_id, "741a7d03020411e666c6109218ab71e08151ef86"]
               for line in lock.splitlines())
    from xai_vlm.backends.families import HFChatAdapter
    from xai_vlm.backends.hf import HFVLMBackend
    b = HFVLMBackend.for_testing("internvl35-8b", model=SimpleNamespace(config=None))
    assert isinstance(b.adapter, HFChatAdapter)
    assert b.adapter.model_class == "InternVLForConditionalGeneration"
    assert b.adapter.grid({}) is None and b.adapter.patch_grid(None) == (0, 0)
    out = b.adapter.prepare_image(Image.new("RGB", (1200, 900)))
    assert out.size[0] * out.size[1] <= config.MAX_PIXELS
    assert b._parse(_reply("(500, 500, 750, 750)"), IMG, {}).region == pytest.approx(TRUE, abs=0.75)


class _AttnModel:
    def __init__(self):
        self.calls, self.config = [], SimpleNamespace(_attn_implementation="sdpa")

    def set_attn_implementation(self, impl):
        self.calls.append(impl)
        self.config._attn_implementation = impl


def test_attention_is_read_under_eager_in_transformers_5(monkeypatch):
    """5.x sdpa returns no attention weights (it no longer falls back, job 494500)."""
    from xai_vlm.backends.hf import reading_attention
    m = _AttnModel()
    monkeypatch.setattr(config, "transformers_version", lambda: "5.20.2")
    with reading_attention(m):
        assert m.config._attn_implementation == "eager"
    assert m.calls == ["eager", "sdpa"]


def test_attention_reading_leaves_transformers_4_alone(monkeypatch):
    """4.49 falls back to the manual kernel itself; the frozen grids were read so."""
    from xai_vlm.backends.hf import reading_attention
    m = _AttnModel()
    monkeypatch.setattr(config, "transformers_version", lambda: "4.49.0")
    with reading_attention(m):
        pass
    assert m.calls == []


def _gemma_positions(rows, cols, pad=0):
    """Gemma 4's image_position_ids: (x, y) per soft token, row-major, -1 rows as padding."""
    pos = [[x, y] for y in range(rows) for x in range(cols)] + [[-1, -1]] * pad
    return torch.tensor([pos])


def test_gemma4_is_registered_with_a_grid_but_no_token_ablation():
    """Roster 10. Unified model: 48 px soft tokens, row-major (x, y) positions from the
    processor; 1-D text positions, so no position-preserving token ablation (as LLaVA-1.5)."""
    s = MODEL_TIERS["gemma4-12b"]
    assert (s.family, s.box_convention, s.supports_attention, s.token_ablation, s.env) == \
        ("gemma4", "norm1000", True, False, "B")
    assert s.repo_id == "google/gemma-4-12b-it"
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["gemma4-12b", s.repo_id, "43c9d014b231474fa7212dbb48a762566c2b255d"]
               for line in lock.splitlines())


def test_gemma4_grid_is_read_from_the_processor_positions():
    from xai_vlm.backends.hf import HFVLMBackend
    a = HFVLMBackend.for_testing("gemma4-12b", model=SimpleNamespace(config=None)).adapter
    assert a.grid({"image_position_ids": _gemma_positions(12, 16, pad=88)}) == (12, 16)
    swapped = _gemma_positions(12, 16)[:, torch.randperm(192)]
    assert a.grid({"image_position_ids": swapped}) is None     # not row-major: refuse to guess


def test_gemma4_thinking_is_off_and_patch_grid_is_the_runs_grid():
    from xai_vlm.backends.hf import HFVLMBackend
    a = HFVLMBackend.for_testing("gemma4-12b", model=SimpleNamespace(config=None, device="cpu", dtype=None)).adapter
    seen = {}

    class _Proc:
        def apply_chat_template(self, messages, **kw):
            seen.update(kw)
            return _Inputs(image_position_ids=_gemma_positions(15, 20))

    class _Inputs(dict):                              # BatchFeature: .to() returns itself
        def to(self, *a):
            return self

    a.processor = _Proc()
    assert a.patch_grid(Image.new("RGB", (1200, 900))) == (15, 20)
    assert seen["enable_thinking"] is False and seen["tokenize"] is True


# ------------------------------------------------------------------ MiniCPM-V 4.5
def test_minicpm_is_registered_as_box_only_in_environment_b():
    """Roster 11. Custom code; the image is sliced (up to 9 slices), so no single grid (D4)."""
    s = MODEL_TIERS["minicpmv45-8b"]
    assert (s.family, s.box_convention, s.supports_attention, s.env, s.quantization) == \
        ("minicpmv", "norm1000", False, "B", "none")
    assert s.repo_id == "openbmb/MiniCPM-V-4_5"
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["minicpmv45-8b", s.repo_id, "14a2004908140699317e2109e90573c1e6323c36"]
               for line in lock.splitlines())


def _minicpm_backend(new_tokens):
    """MiniCPM's own generate() needs tokenizer= and returns only the new tokens."""
    from xai_vlm.backends.hf import HFVLMBackend
    seen = {}

    class _Tok:
        def apply_chat_template(self, msgs, **kw):
            seen["msgs"], seen["template"] = msgs, kw
            return "PROMPT"

    class _Proc:
        tokenizer = _Tok()

        def __call__(self, texts, images, **kw):
            seen["texts"], seen["images"] = texts, images
            return _Inputs(input_ids=torch.tensor([[7, 7, 7]]), image_sizes=[[(1, 1)]])

        def batch_decode(self, ids, **kw):
            return ["|".join(map(str, ids[0].tolist()))]

    class _Inputs(dict):
        def to(self, *a):
            return self

    class _Model:
        device = "cpu"

        def generate(self, **kw):
            seen["generate"] = kw
            return torch.tensor([new_tokens])

    b = HFVLMBackend.for_testing("minicpmv45-8b", model=_Model(), processor=_Proc())
    return b, seen


def test_minicpm_inputs_follow_its_own_chat_with_thinking_off():
    b, seen = _minicpm_backend([1])
    inputs = b.adapter.build_inputs(IMG, "Q")
    assert seen["msgs"] == [{"role": "user", "content": "(<image>./</image>)\nQ"}]
    assert seen["template"]["enable_thinking"] is False and seen["template"]["tokenize"] is False
    assert seen["texts"] == ["PROMPT"] and seen["images"] == [[IMG]]
    assert "image_sizes" not in inputs                # chat() drops it before generate()
    assert b.adapter.grid(inputs) is None and b.adapter.patch_grid(None) == (0, 0)
    assert len(b.adapter.image_token_positions(inputs)) == 0


def test_minicpm_reply_is_every_returned_token_decoded_greedily():
    """Its generate() returns only new tokens: none may be trimmed as 'prompt'."""
    b, seen = _minicpm_backend([11, 12, 13, 14])
    a = b.answer(IMG, "rule_1")
    assert a.raw_text == "11|12|13|14"
    gen = seen["generate"]
    assert gen["tokenizer"] is b.processor.tokenizer
    assert (gen["do_sample"], gen["num_beams"]) == (False, 1)   # the shared greedy decode, not chat()'s beams


def test_minicpm_custom_code_never_loads_from_the_hub():
    """It executes the repo's own Python, so only the pinned local snapshot may run."""
    from xai_vlm.backends.base import BackendUnavailable
    from xai_vlm.backends.families import MiniCPMVAdapter
    with pytest.raises(BackendUnavailable, match="custom code"):
        MiniCPMVAdapter(MODEL_TIERS["minicpmv45-8b"]).load(
            "openbmb/MiniCPM-V-4_5", dtype=None, quantization_config=None, attn_implementation="sdpa")


# ------------------------------------------------------------------ GLM-4.1V-Thinking
def test_glm_is_registered_with_a_grid_and_a_larger_reply_budget():
    """Roster 9. Qwen2-VL-style 14 px patches merged 2x2 with 3-D positions; it cannot
    switch its reasoning off, so 1024 new tokens (D6, user 2026-12-07)."""
    s = MODEL_TIERS["glm41v-9b"]
    assert (s.family, s.box_convention, s.supports_attention, s.token_ablation, s.env) ==         ("glm4v", "norm1000", True, True, "B")
    assert s.generation["max_new_tokens"] == 1024 and config.generation("glm41v-9b")["do_sample"] is False
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["glm41v-9b", s.repo_id, "3c1471e51dc811b589d4d12b1c1c7c1c941267c2"]
               for line in lock.splitlines())


def test_every_other_tier_keeps_the_shared_generation_settings():
    """Fingerprints record config.generation(tier): unchanged for every earlier tier."""
    for name, spec in MODEL_TIERS.items():
        if name != "glm41v-9b":
            assert config.generation(name) is config.GENERATION
    assert config.generation("m") is config.GENERATION          # test doubles


def test_glm_pixel_budget_counts_its_two_temporal_frames():
    """GLM's smart_resize multiplies the area by temporal_patch_size (2) for a still
    image, so the shared budget (D3) is passed doubled."""
    from xai_vlm.backends.hf import HFVLMBackend
    a = HFVLMBackend.for_testing("glm41v-9b").adapter
    assert a._processor_kwargs() == {"size": {"shortest_edge": 2 * config.MIN_PIXELS,
                                              "longest_edge": 2 * config.MAX_PIXELS}}
    assert a.model_class == "Glm4vForConditionalGeneration"


def _glm_backend(generated):
    from xai_vlm.backends.hf import HFVLMBackend
    seen = {}

    class _Tok:
        def convert_tokens_to_ids(self, t):
            return {"</think>": 99}[t]

    class _Proc:
        tokenizer = _Tok()

        def batch_decode(self, ids, **kw):
            return [" ".join(map(str, ids[0].tolist()))]

    class _Model:
        device = "cpu"

        def generate(self, **kw):
            seen["generate"] = kw
            return torch.tensor([generated])

    return HFVLMBackend.for_testing("glm41v-9b", model=_Model(), processor=_Proc()), seen


def test_glm_generates_under_its_own_budget():
    b, seen = _glm_backend([1, 2, 3])
    b.adapter.build_inputs = lambda image, prompt: {"input_ids": torch.tensor([[1]])}
    b.answer(IMG, "rule_1")
    assert seen["generate"]["max_new_tokens"] == 1024


def test_attention_is_read_from_the_answer_after_the_reasoning():
    """GLM's reasoning can be ten times its answer; averaged in, Stage 5 would measure
    where it looks while thinking, not while answering."""
    b, _ = _glm_backend([0])
    seq = torch.tensor([5, 5, 5, 7, 7, 99, 8, 8])          # prompt 3, think 2, </think>, answer 2
    assert b.adapter.answer_start(seq, 3) == 6
    assert b.adapter.answer_start(torch.tensor([5, 5, 5, 7, 7]), 3) == 3   # no </think>: whole reply
    from xai_vlm.backends.families import Adapter
    assert Adapter.answer_start(b.adapter, seq, 3) == 3     # every other family: whole reply


# ------------------------------------------------------------------ Molmo-7B-D
def test_molmo_is_registered_as_point_only_in_environment_a():
    """Roster 14. It states points, not boxes (diag 500483: asked for a box it wrote
    "(20, 70, 25, 65)" or a bare point), so verdict + point only (D4)."""
    s = MODEL_TIERS["molmo-7b"]
    assert (s.family, s.box_convention, s.supports_attention, s.env) == \
        ("molmo", "point100", False, "A")
    lock = (config.REPO_ROOT / "requirements" / "models.lock").read_text(encoding="utf-8")
    assert any(line.split()[:3] == ["molmo-7b", s.repo_id, "cab33fb7f1a40091911f81165f8481920621948f"]
               for line in lock.splitlines())
    assert "percent" in rules.prompt_for("rule_1", "point100")


def test_a_point_counts_as_a_well_formed_region_but_is_never_scored_as_a_box():
    p = frames.parse_in_convention("REASON: no hat\nREGION: (20, 70)\nANSWER: YES", "point100", IMG.size)
    assert (p.verdict, p.region, p.strict) == ("YES", None, True)
    p = frames.parse_in_convention("REASON: none\nREGION: NONE\nANSWER: NO", "point100", IMG.size)
    assert (p.verdict, p.region, p.strict) == ("NO", None, True)


def test_point_is_read_in_percent_of_the_image():
    assert frames.point_from_reply("REASON: x\nREGION: (20, 70.5)\nANSWER: YES") == (0.2, 0.705)
    assert frames.point_from_reply("REGION: NONE\nANSWER: NO") is None
    assert frames.point_from_reply("REGION: (20, 70, 25, 65)\nANSWER: YES") is None   # a box is not a point
    assert frames.point_from_reply("REGION: (120, 70)\nANSWER: YES") is None          # out of range: unreadable


def test_molmo_custom_code_never_loads_from_the_hub():
    from xai_vlm.backends.base import BackendUnavailable
    from xai_vlm.backends.families import MolmoAdapter
    with pytest.raises(BackendUnavailable, match="custom code"):
        MolmoAdapter(MODEL_TIERS["molmo-7b"]).load(
            "allenai/Molmo-7B-D-0924", dtype=None, quantization_config=None, attn_implementation="sdpa")


def test_molmo_generates_through_its_own_batch_api_and_drops_the_prompt():
    from xai_vlm.backends.hf import HFVLMBackend
    seen = {}

    class _Tok:
        def batch_decode(self, ids, **kw):
            return ["|".join(map(str, ids[0].tolist()))]

    class _Proc:                                  # ProcessorMixin: batch_decode -> tokenizer
        tokenizer = _Tok()

        def batch_decode(self, ids, **kw):
            return self.tokenizer.batch_decode(ids, **kw)

        def process(self, images, text):
            seen["process"] = (images, text)
            return {"input_ids": torch.tensor([7, 7]), "images": torch.zeros(2, 3)}

    class _Model:
        device, dtype = "cpu", torch.bfloat16

        def generate_from_batch(self, batch, generation_config, tokenizer):
            seen["batch"], seen["config"] = batch, generation_config
            return torch.tensor([[7, 7, 11, 12]])

    b = HFVLMBackend.for_testing("molmo-7b", model=_Model(), processor=_Proc())
    a = b.answer(IMG, "rule_1")
    assert a.raw_text == "11|12"
    assert seen["batch"]["input_ids"].shape == (1, 2) and seen["batch"]["images"].dtype == torch.bfloat16
    c = seen["config"]
    assert (c.do_sample, c.num_beams, c.max_new_tokens, c.stop_strings) == (False, 1, 128, "<|endoftext|>")
    assert "percent" in seen["process"][1]
    assert b.adapter.patch_grid(None) == (0, 0) and len(b.adapter.image_token_positions({})) == 0
