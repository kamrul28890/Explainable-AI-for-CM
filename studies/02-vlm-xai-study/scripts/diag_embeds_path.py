"""Diagnostic: where does the embeds path diverge from the clean run? GPU, read-only.

The token-ablation identity check (nothing removed, positions preserved) failed on
every Qwen tier (2026-11-22). This captures what the text decoder receives on the
prefill call -- inputs_embeds, position_ids, attention_mask -- on the clean path
and on the embeds path, and prints where they differ.

    python scripts/diag_embeds_path.py --model qwen3b-bf16
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xai_vlm import config  # noqa: E402


def capture_prefill(module, fn):
    """Run fn() and return the kwargs of module's first forward call."""
    seen = []

    def hook(_mod, args, kwargs):
        if not seen:
            seen.append({k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()})
    h = module.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        out = fn()
    finally:
        h.remove()
    return seen[0], out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rp1", action="store_true",
                    help="repetition_penalty=1.0 on both paths (tests the logits-processor hypothesis)")
    args = ap.parse_args()
    from xai_pilot.data import load_construction_site
    from xai_vlm.backends.hf import HFVLMBackend
    from xai_vlm.config import GENERATION
    extra = {"repetition_penalty": 1.0} if args.rp1 else {}
    config.ABLATION_POSITIONS = "preserved"
    b = HFVLMBackend(tier=args.model)
    photo = next(r for r in itertools.islice(load_construction_site(split="test", streaming=True), 200)
                 if r["image_id"] == "0000102")["image"].convert("RGB")
    inputs = b.adapter.build_inputs(b.adapter.prepare_image(photo), b._prompt("rule_1"))
    decoder = b.model.model if hasattr(b.model, "model") else b.model
    if hasattr(decoder, "language_model"):
        decoder = decoder.language_model
    print("decoder:", type(decoder).__name__)

    def clean():
        with torch.inference_mode():
            return b.model.generate(**inputs, **GENERATION, **extra)

    def embeds():
        keep = torch.ones(inputs["input_ids"].shape[1], dtype=torch.bool)
        return b._generate_from_embeds(inputs, keep, **extra)

    a, out_a = capture_prefill(decoder, clean)
    e, out_e = capture_prefill(decoder, embeds)
    for k in sorted(set(a) | set(e)):
        va, ve = a.get(k), e.get(k)
        if isinstance(va, (list, tuple)) and isinstance(ve, (list, tuple)) and va and torch.is_tensor(va[0]):
            for i, (xa, xe) in enumerate(zip(va, ve)):
                d = (xa.float() - xe.float()).abs().max().item() if xa.shape == xe.shape else float("nan")
                print(f"{k}[{i}]".ljust(22), f"clean {tuple(xa.shape)}  embeds {tuple(xe.shape)}  max|diff| {d:.3g}")
            if len(va) != len(ve):
                print(f"{k:22s} lengths differ: clean {len(va)} embeds {len(ve)}")
            continue
        if torch.is_tensor(va) and torch.is_tensor(ve):
            same_shape = va.shape == ve.shape
            diff = (va.float() - ve.float()).abs().max().item() if same_shape else float("nan")
            print(f"{k:22s} clean {tuple(va.shape)} {va.dtype}  embeds {tuple(ve.shape)} {ve.dtype}  "
                  f"max|diff| {diff:.3g}")
        else:
            print(f"{k:22s} clean {type(va).__name__}={va if not hasattr(va, '__len__') else '...'}  "
                  f"embeds {type(ve).__name__}={ve if not hasattr(ve, '__len__') else '...'}")
    import traceback
    try:
        g = b.attention(photo, "rule_1")
        print("attention grid:", None if g is None else g.shape)
        if g is None:      # repeat the teacher-forced pass to see what it raises
            gen = b.model.generate(**inputs, **GENERATION)
            from xai_vlm.backends.hf import teacher_forcing_extras
            b.model(input_ids=gen, attention_mask=torch.ones_like(gen), output_attentions=True,
                    **teacher_forcing_extras(inputs, gen.shape[1]))
    except Exception:
        traceback.print_exc(limit=6)
    clean_text = b.processor.batch_decode(out_a[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    print("clean reply :", clean_text.strip().replace("\n", " | "))
    print("embeds reply:", out_e.replace("\n", " | "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
