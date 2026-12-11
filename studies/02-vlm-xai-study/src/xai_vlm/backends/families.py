"""Per-family adapters for the shared Hugging Face VLM backend (roster step 2).

An adapter holds everything that differs between model families and nothing else:

* how the model and processor load;
* how one image and one prompt become model inputs;
* the frame a box in pixels is stated in (input_px models only);
* where the image tokens sit in the sequence, and the grid they form;
* how vision features are merged into the token embeddings (token ablation).

Everything else -- generation, timing, parsing, masking, ablation, attention
aggregation -- lives once in backends.hf.HFVLMBackend, so a difference between two
models is never a difference in the measuring instrument.

A family whose image tokens do not form one row-major grid over the whole image
(tiled or cross-attention models) returns None from `grid()`. Attention and token
ablation are then reported as not applicable for it, never guessed (roster D4).
"""
from __future__ import annotations

import contextlib
from typing import Optional

from PIL import Image

from xai_vlm.config import MAX_PIXELS, MIN_PIXELS, ModelSpec


def dtype_kwarg(dtype) -> dict:
    """from_pretrained's dtype argument: torch_dtype in transformers 4, dtype in 5."""
    from xai_vlm.config import transformers_version
    major = int((transformers_version() or "4").split(".")[0])
    return {"torch_dtype": dtype} if major < 5 else {"dtype": dtype}


def fit_pixel_budget(image: Image.Image, max_pixels: int = MAX_PIXELS) -> Image.Image:
    """Shrink, keeping the aspect ratio, so width x height <= max_pixels (roster D3:
    every model receives the same pixels). Never enlarges."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    s = (max_pixels / (w * h)) ** 0.5
    size = (max(1, int(w * s)), max(1, int(h * s)))
    while size[0] * size[1] > max_pixels:          # int() can still round over
        size = (size[0] - 1, size[1])
    return image.resize(size, Image.BICUBIC)


class Adapter:
    """The interface. One instance per loaded backend; holds model and processor."""

    family = ""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model = None
        self.processor = None

    # -- loading
    def load(self, source: str, *, dtype, quantization_config, attn_implementation):
        raise NotImplementedError

    # -- inputs
    def prepare_image(self, image: Image.Image) -> Image.Image:
        """The image as handed to the processor: the shared pixel budget (D3)."""
        return fit_pixel_budget(image)

    def build_inputs(self, image: Image.Image, prompt: str):
        raise NotImplementedError

    def generate(self, inputs, **gen):
        """The reply's token ids, prompt excluded."""
        out = self.model.generate(**inputs, **gen)
        return out[:, inputs["input_ids"].shape[1]:]

    def decode(self, ids) -> str:
        """The reply's text from its token ids."""
        return self.processor.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def input_size(self, inputs, image: Image.Image) -> Optional[tuple[int, int]]:
        """(width, height) of the frame an input_px model states boxes in."""
        return None

    # -- the image-token grid
    def image_token_positions(self, inputs):
        raise NotImplementedError

    def grid(self, inputs) -> Optional[tuple[int, int]]:
        """(rows, cols) of the image tokens, row-major over the whole image, or None."""
        return None

    def patch_grid(self, image: Optional[Image.Image]) -> tuple[int, int]:
        raise NotImplementedError

    # -- token ablation
    def multimodal_embeds(self, inputs):
        """Token embeddings with the vision features already merged in, or None."""
        return None

    def mask_block(self) -> int:
        """Pixel block a black mask is snapped outward to."""
        return 28

    def answer_start(self, sequence, prompt_len: int) -> int:
        """Index in prompt + reply where the answer starts: the attention read-out
        averages over the tokens from here on. The whole reply, but for reasoning models."""
        return prompt_len

    def ablation_context(self, inputs, keep):
        """Context for generating from the kept embeddings only (keep: bool over the
        sequence). Families whose model needs more than the embeddings to see the
        kept tokens as the clean run saw them override this."""
        return contextlib.nullcontext()


class Qwen25VLAdapter(Adapter):
    """Qwen2.5-VL: dynamic resolution, 14 px patches merged 2x2, boxes in the
    resized input frame. Every method is the frozen QwenBackend's, moved here."""

    family = "qwen2_5_vl"
    model_class = "Qwen2_5_VLForConditionalGeneration"

    def prepare_image(self, image):
        # Identity: the processor applies the same budget itself (min/max_pixels),
        # and the frozen backend hands it the original image.
        return image

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        import transformers
        from transformers import AutoProcessor
        self.model = getattr(transformers, self.model_class).from_pretrained(
            source,
            quantization_config=quantization_config,
            **dtype_kwarg(dtype),
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(source, **self._processor_kwargs())

    def _processor_kwargs(self) -> dict:
        # min/max pixels pinned here and nowhere else (config.MAX_PIXELS).
        return {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        from qwen_vl_utils import process_vision_info
        image_inputs, video_inputs = process_vision_info(messages)
        return self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self.model.device)

    def _patch(self) -> int:
        return getattr(self.model.config.vision_config, "patch_size", 14)

    def _merge(self) -> int:
        return getattr(self.model.config.vision_config, "spatial_merge_size", 2)

    def input_size(self, inputs, image):
        from xai_vlm.frames import input_size_from_grid
        return input_size_from_grid(inputs["image_grid_thw"][0].tolist(), self._patch())

    def image_token_positions(self, inputs):
        image_token_id = getattr(self.model.config, "image_token_id", None)
        if image_token_id is None:
            image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        ids = inputs["input_ids"][0]
        return (ids == image_token_id).nonzero(as_tuple=True)[0]

    def grid(self, inputs):
        # image_grid_thw is (t, h, w) in PRE-merge patches; the language model
        # sees them merged 2x2.
        t, h, w = inputs["image_grid_thw"][0].tolist()
        m = self._merge()
        return (h // m, w // m)

    def patch_grid(self, image):
        if image is not None:
            # The run's own input path: the image processor alone skips the
            # qwen_vl_utils pre-resize and is a row or column off on some sizes.
            return self.grid(self.build_inputs(image, ""))
        block = self._patch() * self._merge()
        side = int((MAX_PIXELS ** 0.5) // block)
        return (side, side)

    def multimodal_embeds(self, inputs):
        # See QwenBackend._multimodal_embeds: the placeholder embeddings must be
        # replaced by the vision features, under inference mode (memory).
        import torch
        with torch.inference_mode():
            embeds = self._embed()(inputs["input_ids"])
            image_embeds = self._visual()(
                inputs["pixel_values"], grid_thw=inputs["image_grid_thw"]
            ).to(embeds.device, embeds.dtype)
            image_token_id = getattr(self.model.config, "image_token_id")
            mask = (inputs["input_ids"] == image_token_id).unsqueeze(-1).expand_as(embeds)
            return embeds.masked_scatter(mask, image_embeds)

    def mask_block(self):
        return self._patch() * self._merge()

    def _rope_owner(self):
        """The module that caches rope_deltas: model.model in transformers 5.x, the
        ForConditionalGeneration itself in 4.49."""
        inner = getattr(self.model, "model", None)
        return inner if hasattr(inner, "rope_deltas") else self.model

    def _kept_rope(self, inputs, keep):
        """The clean run's 3-D rotary positions, kept columns only, and the rope
        delta that makes decoding continue after the last kept position."""
        extra = {k: inputs[k] for k in ("mm_token_type_ids",) if k in inputs}  # 5.x only
        full, _ = self._rope_owner().get_rope_index(
            inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"], **extra)
        pos = full[:, :, keep.to(full.device)]
        return pos, (pos.max() + 1 - pos.shape[-1]).view(1, 1)

    @contextlib.contextmanager
    def ablation_context(self, inputs, keep):
        """Pin the clean run's 3-D rotary positions, kept columns only. Without this the
        embeds-only prefill gets 1-D text positions (get_rope_index's no-input_ids
        branch). Decoding continues after the last kept position, which is the last
        prompt token's clean position, so the generated tokens keep theirs too."""
        owner = self._rope_owner()
        pos, delta = self._kept_rope(inputs, keep)
        original_rope, original_3d = owner.get_rope_index, getattr(owner, "compute_3d_position_ids", None)

        def get_rope_index(input_ids=None, *a, **kw):            # 4.49 prefill path
            return (pos, delta) if input_ids is None else original_rope(input_ids, *a, **kw)

        def compute_3d_position_ids(*a, past_key_values=None, **kw):   # 5.x prefill path
            if past_key_values is None or past_key_values.get_seq_length() == 0:
                owner.rope_deltas = delta
                return pos
            return original_3d(*a, past_key_values=past_key_values, **kw)

        owner.get_rope_index = get_rope_index
        if original_3d is not None:
            owner.compute_3d_position_ids = compute_3d_position_ids
        try:
            yield
        finally:
            del owner.get_rope_index                             # back to the class's method
            if original_3d is not None:
                del owner.compute_3d_position_ids

    # transformers 4.49 keeps the vision tower at model.visual; 5.x moves it to
    # model.model.visual. get_input_embeddings() is model.model.embed_tokens in
    # 4.49 -- the same module the frozen backend calls -- and the right one in 5.x.
    def _visual(self):
        v = getattr(self.model, "visual", None)
        return v if v is not None else self.model.model.visual

    def _embed(self):
        return self.model.get_input_embeddings()


class Qwen2VLAdapter(Qwen25VLAdapter):
    """Qwen2-VL: Qwen2.5-VL's processor, 14 px patches merged 2x2 and image tokens,
    so everything is inherited but the model class. Boxes come in 0-1000 over the
    image (the tier's box_convention), so input_size is never read."""

    family = "qwen2_vl"
    model_class = "Qwen2VLForConditionalGeneration"


class Qwen3VLAdapter(Qwen25VLAdapter):
    """Qwen3-VL (environment B): 16 px patches merged 2x2, boxes in 0-1000, and
    DeepStack -- vision features are also added to the image tokens' hidden states
    after the first few decoder layers, not only merged into the embeddings."""

    family = "qwen3_vl"
    model_class = "Qwen3VLForConditionalGeneration"

    def _processor_kwargs(self) -> dict:
        # The same budget as Qwen2.5-VL's min/max_pixels, in this processor's terms.
        return {"size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}}

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to(self.model.device)

    def _patch(self) -> int:
        return getattr(self.model.config.vision_config, "patch_size", 16)

    def _image_features(self, inputs):
        """(merged image embeddings, one deepstack tensor per injected layer), each
        (n_image_tokens, hidden)."""
        import torch
        out = self.model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
        return (torch.cat(out.pooler_output, dim=0),
                [torch.cat(f, dim=0) for f in getattr(out, "deepstack_features", None) or ()])

    def multimodal_embeds(self, inputs):
        import torch
        with torch.inference_mode():
            embeds = self._embed()(inputs["input_ids"])
            image_embeds, _ = self._image_features(inputs)
            mask = (inputs["input_ids"] == self.model.config.image_token_id).unsqueeze(-1).expand_as(embeds)
            return embeds.masked_scatter(mask, image_embeds.to(embeds.device, embeds.dtype))

    @contextlib.contextmanager
    def ablation_context(self, inputs, keep):
        """The rotary positions of Qwen2.5-VL, plus the deepstack features of the kept
        image tokens: without them the embeds-only run would lose DeepStack for every
        image token, not just the removed ones. Injected on the prefill call only."""
        import torch
        is_image = inputs["input_ids"][0] == self.model.config.image_token_id
        keep = keep.to(is_image.device)
        with torch.inference_mode():
            _, deepstack = self._image_features(inputs)
        kept_feats = [f[keep[is_image].to(f.device)] for f in deepstack]
        kept_mask = is_image[keep].unsqueeze(0)
        lm = self.model.model.language_model
        original = lm.forward

        def forward(*a, past_key_values=None, visual_pos_masks=None,
                    deepstack_visual_embeds=None, **kw):
            if visual_pos_masks is None and (past_key_values is None
                                             or past_key_values.get_seq_length() == 0):
                visual_pos_masks, deepstack_visual_embeds = kept_mask, kept_feats
            return original(*a, past_key_values=past_key_values, visual_pos_masks=visual_pos_masks,
                            deepstack_visual_embeds=deepstack_visual_embeds, **kw)

        # transformers 5.20 also builds the 4-row ids ([text; t, h, w]) once, before
        # the first forward, in _prepare_position_ids_for_generation -- from text
        # positions alone when there is no image_grid_thw (diag 494500).
        pos, delta = self._kept_rope(inputs, keep)
        text = torch.arange(keep.shape[0], device=pos.device)[keep.to(pos.device)].view(1, 1, -1)
        owner = self._rope_owner()

        def prepare_positions(inputs_tensor, model_kwargs):
            owner.rope_deltas = delta
            return torch.cat([text, pos], dim=0)

        with super().ablation_context(inputs, keep):
            if deepstack:                        # a model without DeepStack takes no such kwargs
                lm.forward = forward
            self.model._prepare_position_ids_for_generation = prepare_positions
            try:
                yield
            finally:
                if deepstack:
                    del lm.forward               # back to the class's methods
                del self.model._prepare_position_ids_for_generation


class Qwen35Adapter(Qwen3VLAdapter):
    """Qwen3.5 (environment B): Qwen3-VL's processor, 16 px patches and positions, no
    DeepStack. Thinking is switched off in the chat template. Hybrid layers: only the
    softmax-attention layers return attention weights, so Stage 5 reads those."""

    family = "qwen3_5"
    model_class = "Qwen3_5ForConditionalGeneration"

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        return self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False).to(self.model.device)


class Glm4vAdapter(Qwen3VLAdapter):
    """GLM-4.1V-Thinking (environment B): Qwen2-VL-style 14 px patches merged 2x2, the same
    3-D rotary positions and generation-position hook as Qwen3-VL in transformers 5.x, no
    DeepStack. Boxes in 0-1000. It always reasons in <think> before <answer> (no switch),
    so the tier has a larger reply budget and attention is read from the answer only."""

    family = "glm4v"
    model_class = "Glm4vForConditionalGeneration"

    def _processor_kwargs(self) -> dict:
        # smart_resize counts a still image as temporal_patch_size (2) frames.
        return {"size": {"shortest_edge": 2 * MIN_PIXELS, "longest_edge": 2 * MAX_PIXELS}}

    def _patch(self) -> int:
        return getattr(self.model.config.vision_config, "patch_size", 14)

    def answer_start(self, sequence, prompt_len):
        end = self.processor.tokenizer.convert_tokens_to_ids("</think>")
        hits = (sequence[prompt_len:] == end).nonzero(as_tuple=True)[0]
        return prompt_len + int(hits[-1]) + 1 if len(hits) else prompt_len


class HFChatAdapter(Adapter):
    """A model whose transformers 5.x processor takes the image inside the chat
    message (apply_chat_template with tokenize=True) and tiles or slices it, so the
    image tokens form no single grid: box-only (D4). Subclasses name the class."""

    model_class = ""

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        import transformers
        from transformers import AutoProcessor
        self.model = getattr(transformers, self.model_class).from_pretrained(
            source,
            quantization_config=quantization_config,
            **dtype_kwarg(dtype),
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(source)

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt")
        return inputs.to(self.model.device).to(self.model.dtype)   # dtype: floats only

    def image_token_positions(self, inputs):
        ids = inputs["input_ids"][0]
        return (ids == self.model.config.image_token_id).nonzero(as_tuple=True)[0]

    def patch_grid(self, image):
        return (0, 0)      # tiles or slices: no single grid over the image


class InternVLAdapter(HFChatAdapter):
    """InternVL3.5 (environment B): 448 px tiles plus a thumbnail, boxes in 0-1000."""

    family = "internvl"
    model_class = "InternVLForConditionalGeneration"


class Gemma4Adapter(HFChatAdapter):
    """Gemma 4 (environment B), unified: no separate vision encoder. The processor
    resizes to at most 280 soft tokens of 48 px (3x3 pooled 16 px patches) and gives
    each its (x, y) cell, row-major, so the grid is read from those positions. Thinking
    is switched off in the chat template (its default, stated explicitly)."""

    family = "gemma4"
    model_class = "Gemma4UnifiedForConditionalGeneration"

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", enable_thinking=False)
        return inputs.to(self.model.device).to(self.model.dtype)   # dtype: floats only

    def grid(self, inputs):
        pos = inputs.get("image_position_ids") if hasattr(inputs, "get") else None
        if pos is None:
            return None
        import torch
        pos = pos[0][pos[0][:, 0] >= 0]                   # drop the -1 padding rows
        rows, cols = int(pos[:, 1].max()) + 1, int(pos[:, 0].max()) + 1
        index = pos[:, 1] * cols + pos[:, 0]
        if len(pos) != rows * cols or not torch.equal(index.cpu(), torch.arange(len(pos))):
            return None                                   # not row-major: refuse to guess
        return rows, cols

    def patch_grid(self, image):
        if image is None:
            return (0, 0)
        return self.grid(self.build_inputs(self.prepare_image(image), "")) or (0, 0)


class MiniCPMVAdapter(Adapter):
    """MiniCPM-V 4.5 (environment B, custom code written for transformers 4.51). The
    image is cut into slices, so box-only (D4). Inputs are built as its own chat()
    builds them; generation is the shared greedy decode, not chat()'s beam search."""

    family = "minicpmv"

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        from transformers import AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        _local_snapshot_only(self.spec, source)
        base = get_class_from_dynamic_module("modeling_minicpmv.MiniCPMV", source)

        class MiniCPMV(base):
            def __init__(self, config):
                super().__init__(config)
                self.post_init()       # the 4.51-era __init__ skips it; 5.x loading needs it

        self.model = MiniCPMV.from_pretrained(
            source, quantization_config=quantization_config, **dtype_kwarg(dtype),
            attn_implementation=attn_implementation).eval().to("cuda")
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)

    def build_inputs(self, image, prompt):
        msgs = [{"role": "user", "content": "(<image>./</image>)\n" + prompt}]
        text = self.processor.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.processor([text], [[image]], return_tensors="pt", max_length=16384)
        inputs = inputs.to(self.model.device)
        inputs.pop("image_sizes")
        return inputs

    def generate(self, inputs, **gen):
        # Its generate() decodes from embeddings, so it returns the new tokens only.
        return self.model.generate(**inputs, tokenizer=self.processor.tokenizer, **gen)

    def image_token_positions(self, inputs):
        import torch
        return torch.zeros(0, dtype=torch.long)    # slices: no grid to read

    def patch_grid(self, image):
        return (0, 0)


def _local_snapshot_only(spec, source):
    """A model that runs its own Python loads only the pinned, read snapshot, never the hub's latest."""
    from pathlib import Path

    from xai_vlm.backends.base import BackendUnavailable
    if not Path(source).is_dir():
        raise BackendUnavailable(f"{spec.name} runs custom code: load it from the "
                                 "local snapshot pinned in models.lock, not from the hub")


class MolmoAdapter(Adapter):
    """Molmo-7B-D (environment A, custom code). Overlapping 336 px crops plus a global
    view, so no single grid; it states points, not boxes (point100). Inputs come from
    its processor.process(), generation from its generate_from_batch()."""

    family = "molmo"

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        from transformers import AutoModelForCausalLM, AutoProcessor
        _local_snapshot_only(self.spec, source)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, trust_remote_code=True, quantization_config=quantization_config,
            **dtype_kwarg(dtype)).eval().to("cuda")
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)

    def build_inputs(self, image, prompt):
        inputs = {k: v.to(self.model.device).unsqueeze(0)
                  for k, v in self.processor.process(images=[image], text=prompt).items()}
        inputs["images"] = inputs["images"].to(self.model.dtype)
        return inputs

    def generate(self, inputs, **gen):
        from transformers import GenerationConfig
        out = self.model.generate_from_batch(
            inputs, GenerationConfig(**gen, stop_strings="<|endoftext|>"),
            tokenizer=self.processor.tokenizer)
        return out[:, inputs["input_ids"].shape[1]:]

    def decode(self, ids):
        # Its processor is not a ProcessorMixin with batch_decode (job 500494).
        return self.processor.tokenizer.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    def image_token_positions(self, inputs):
        import torch
        return torch.zeros(0, dtype=torch.long)    # crops: no grid to read

    def patch_grid(self, image):
        return (0, 0)


class LlavaAdapter(Adapter):
    """LLaVA-1.5 (environment A). The photo is padded to a centred square with the
    processor's mean colour (LLaVA-1.5's expand2square, how it was trained), so the
    processor's 336 px resize keeps the whole photo instead of centre-cropping it.
    576 image tokens = a 24x24 row-major grid over that square (norm1_padsq)."""

    family = "llava"

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        self.model = LlavaForConditionalGeneration.from_pretrained(
            source,
            quantization_config=quantization_config,
            **dtype_kwarg(dtype),
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(source)

    def prepare_image(self, image):
        from xai_vlm.frames import pad_square_offset
        side, dx, dy = pad_square_offset(image.size)
        fill = tuple(int(v * 255) for v in self.processor.image_processor.image_mean)
        square = Image.new("RGB", (side, side), fill)
        square.paste(image, (dx, dy))
        return square

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        return inputs.to(self.model.device).to(self.model.dtype)

    def image_token_positions(self, inputs):
        ids = inputs["input_ids"][0]
        return (ids == self.model.config.image_token_index).nonzero(as_tuple=True)[0]

    def _side(self) -> int:
        vc = self.model.config.vision_config
        return vc.image_size // vc.patch_size

    def grid(self, inputs):
        return (self._side(), self._side())

    def patch_grid(self, image):
        return (self._side(), self._side())


class LlavaOnevisionAdapter(Adapter):
    """LLaVA-OneVision (environment A). AnyRes: a base view plus tiles, joined by
    newline tokens, so the image tokens form no single row-major grid. Attention
    and token ablation are not applicable (D4); boxes come in 0-1 over the image.
    The image gets the shared pixel budget (D3) before the processor tiles it."""

    family = "llava_onevision"

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            source,
            quantization_config=quantization_config,
            **dtype_kwarg(dtype),
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(source)

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        # The vision tower runs in the model's dtype; BatchFeature.to(dtype) casts
        # only the floating-point tensors (pixel_values), never the token ids.
        return inputs.to(self.model.device).to(self.model.dtype)

    def image_token_positions(self, inputs):
        image_token_id = getattr(self.model.config, "image_token_index", None)
        ids = inputs["input_ids"][0]
        return (ids == image_token_id).nonzero(as_tuple=True)[0]

    def patch_grid(self, image):
        return (0, 0)      # tiles: no single grid over the image


class MllamaAdapter(Adapter):
    """Llama 3.2 Vision. The image enters through cross-attention layers, not as
    tokens in the sequence, so there is no image-token grid: attention and token
    ablation are not applicable, and the tier is verdict-only (roster D4)."""

    family = "mllama"

    def load(self, source, *, dtype, quantization_config, attn_implementation):
        from transformers import AutoProcessor, MllamaForConditionalGeneration
        self.model = MllamaForConditionalGeneration.from_pretrained(
            source,
            quantization_config=quantization_config,
            **dtype_kwarg(dtype),
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(source)

    def build_inputs(self, image, prompt):
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        # The chat template already carries <|begin_of_text|>.
        return self.processor(images=image, text=text, add_special_tokens=False,
                              return_tensors="pt").to(self.model.device)

    def image_token_positions(self, inputs):
        image_token_id = getattr(self.model.config, "image_token_index", None)
        ids = inputs["input_ids"][0]
        return (ids == image_token_id).nonzero(as_tuple=True)[0]

    def patch_grid(self, image):
        return (0, 0)      # no image tokens in the sequence


ADAPTERS: dict[str, type[Adapter]] = {
    Qwen25VLAdapter.family: Qwen25VLAdapter,
    Qwen2VLAdapter.family: Qwen2VLAdapter,
    Qwen3VLAdapter.family: Qwen3VLAdapter,
    Qwen35Adapter.family: Qwen35Adapter,
    Glm4vAdapter.family: Glm4vAdapter,
    MllamaAdapter.family: MllamaAdapter,
    LlavaOnevisionAdapter.family: LlavaOnevisionAdapter,
    LlavaAdapter.family: LlavaAdapter,
    InternVLAdapter.family: InternVLAdapter,
    Gemma4Adapter.family: Gemma4Adapter,
    MiniCPMVAdapter.family: MiniCPMVAdapter,
    MolmoAdapter.family: MolmoAdapter,
}
