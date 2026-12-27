# Study 2 Forward Plan: Instrument Fixes, the Rest of the Roster, 8-bit and 4-bit

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the two instrument faults found on 2026-11-22 (attention sinks, token ablation dropping 2-D positions), add an fp32 precision check, then run every remaining roster model in bf16, then every GO model in 8-bit and 4-bit, keeping the Scholar queue full throughout.

**Architecture:** Every change lands behind a default-off flag or a new opt-in output file, so all committed results reproduce byte for byte. New models are added as one adapter each in `backends/families.py` plus one `ModelSpec` in `config.py`; nothing that computes a metric changes per model. GPU work runs on Scholar A40s through `cluster/chain.sbatch`; results are copied back byte-exact (tar, sha256-checked), never through git.

**Tech Stack:** Python 3.10, PyTorch, transformers 4.49 (env A) / 5.20.2 (env B), pytest, SLURM on RCAC Scholar, LaTeX (latexmk).

**Spec:** `docs/superpowers/specs/2026-11-12-study2-model-roster-design.md` (roster, D1–D5), plus the decisions recorded below.

## Decisions this plan implements (2026-11-22)

- **D-sink (user approved):** the pre-registered Stage 5 / Stage 9 numbers stay primary. A sink-corrected version is a secondary analysis. Sinks are found on content-free probe images, never on scored images. Threshold fixed in advance: a cell is a sink if its mean probe mass is > **10×** uniform (`10 / (rows*cols)`). Sinks are removed from both the mass and the area null.
- **D-deepstack (user approved):** Qwen3-VL token ablation removes the region from the token sequence AND from the deepstack features. A number is reported only if the nothing-removed check passes (reply byte-identical to the clean reply). Otherwise token ablation is N/A for that model.
- **D-positions (new, needs user confirmation):** the existing token ablation generates from `inputs_embeds` without `input_ids`/`image_grid_thw`, so Qwen2.5-VL falls back to 1-D text positions for **every** image token (`get_rope_index`, `else` branch, `attention_mask.cumsum`). This is an implementation fault, like the region-frame bug. Proposed treatment, following the region-frame precedent (Chapter s2-8): the position-preserving version is behind `XAI_ABLATION_POSITIONS=preserved`, both are kept, and the corrected one becomes the headline with the legacy one marked superseded.
- **D-qwen2 (recommended, needs user confirmation):** qwen2-2b stops here. Stage 0 NO-GO; Stage 2 tripped the pre-registered 95% parse floor at 100 rows (85%). All 15 failures are replies that state a hazard and a box, then end before `ANSWER`. Report the 100 rows as the documented failure. Do not loosen the guard.
- **fp32:** no fp32 arm. One 96-row fp32 spot check of `qwen7b-bf16` weights. It counts as "within machine noise" if verdict agreement is ≥ 96.9% (the cross-machine figure, Chapter s2-1).

## Global Constraints

- Compute dtype `bfloat16`, never `float16` (fp16 produced wrong science earlier). The only exception is the `qwen7b-fp32` check tier.
- Generation uses `sdpa` attention; attention reading uses `eager`, in a single forward pass only.
- Pixel budget: `MAX_PIXELS = 640*28*28 = 501760` and `MIN_PIXELS = 256*28*28` for every model (roster D3).
- Sample manifest sha `af91ed280cd22bfc6cdb27cc6645f448d137bb29b4ec77fc504cddfa3ac166c9`, seed 42. Every tier runs on these 3,882 rows.
- Never overwrite a committed result file. New behaviour writes a new tagged file (`--out-tag`) or a new tree (`RUN_NAME`).
- Weights are pinned by SHA in `requirements/models.lock`. A model folder named `<tier>` is complete by construction (downloads land in `<tier>.partial` and are renamed when done).
- Scholar: 4 h walltime, so long stages resume via chains. QOS cap is 2 GPUs per user in total (the user's `aa` project shares it). Job scripts start `#!/bin/bash -l`.
- A stage can exit 0 on partial coverage, so always run `verify_coverage()` / check row counts before reading results.
- All GPU work runs on Scholar, including smoke tests. CPU tests run locally: `../../pilot/.venv/Scripts/python -m pytest tests -q`.

## Review Focus

1. **The nothing-removed check passing trivially.** `_answer_token_ablated` short-cuts to `self.answer()` when nothing is dropped (`hf.py:226`), so a naive identity test always passes. The test must call the embeds path directly (Task 1).
2. **A real grid shape absent from the sink probe.** Its sink-corrected score must be NaN with a count of such rows, never borrowed from a nearby shape (Task 2).
3. **Deepstack hooks firing on decode steps.** They must add features only during the prefill pass (sequence length > 1), not on every generated token (Task 5).
4. **Thinking models overrunning `max_new_tokens=128`.** GLM-4.1V-Thinking and Qwen3.5 can spend the budget on reasoning and never reach `ANSWER`; the parse guard will trip. This is a fork to bring to the user, not something to silently raise (Task 6).
5. **Grid-less models (tiled or slice encoders) reaching Stages 4-token, 5 or 9.** They must be recorded as N/A rows, not crash a chain or emit zeros (Task 6, first such model).

---

### Task 0: Already running (2026-11-22)

- [x] 7B Stage 5 reruns with grids saved, tree `results/scholar-a40-grids/`: jobs 493434 (`qwen7b-4bit`) and 493435 (`qwen7b-bf16`), `XAI_REGION_FRAME=rescaled S5_EXTRA=--save-grids`. Acceptance: the rerun's `mass_inside_region` matches `results/scholar-a40-rf/sparsity_qwen7b-*.csv` on every row (attention was bit-identical across runs in Chapter s2-9). If any row differs, stop and report it.
- [x] Pinned downloads of the 9 remaining roster models to Scholar `repo/models/<tier>` (`tools/dl_roster.py`, log `logs/dl_roster.log`). Each `LOCK` line goes into `requirements/models.lock` in the task that registers the tier.

### Task 1: Token ablation keeps the 2-D image positions (flag `XAI_ABLATION_POSITIONS`)

**Files:**
- Modify: `studies/02-vlm-xai-study/src/xai_vlm/config.py` (flag), `src/xai_vlm/backends/families.py` (Qwen adapters), `src/xai_vlm/backends/hf.py:213-249`, `scripts/04_descriptive_accuracy.py` (`--out-tag`, fingerprint), `scripts/11_report.py`, `cluster/steps.sh` (`S4_EXTRA`)
- Test: `tests/test_hf_backend.py` (CPU), `tests/test_hf_backend_gpu.py` (GPU)

**Interfaces:**
- Produces: `config.ABLATION_POSITIONS: str` in `{"legacy", "preserved"}` (env `XAI_ABLATION_POSITIONS`, empty means legacy). `Adapter.ablation_position_ids(inputs, keep: torch.BoolTensor) -> Optional[torch.Tensor]`: base returns `None`; Qwen adapters return the full-sequence position ids from `get_rope_index(...)` with the kept columns selected. `HFVLMBackend._generate_from_embeds(inputs, keep: torch.BoolTensor, **kw) -> str` returns the raw reply. `_answer_token_ablated` calls it whenever anything is dropped. Task 5 adds a context-manager hook to the same function.

- [ ] **Step 1:** CPU test `test_ablation_positions_flag_defaults_to_legacy`: unset → `"legacy"`; `""` → `"legacy"`; `"preserved"` → `"preserved"`; anything else raises `ValueError`.
- [ ] **Step 2:** GPU test `test_embeds_path_identity[qwen7b-bf16]` (8 fixed rows from the parity manifest): with `XAI_ABLATION_POSITIONS=preserved`, `_generate_from_embeds(inputs, keep=all True)` equals `answer().raw_text` byte for byte. Also add the same test marked `xfail(strict=True)` under `legacy`, which documents the fault: it must FAIL there.
- [ ] **Step 3:** Implement. Approach: compute the full position ids once from `input_ids` and `image_grid_thw` (4.49 signature `get_rope_index(input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask)`) and select the kept columns. Pass them for the prefill pass, and set the model's `rope_deltas` so decode positions continue from `kept_max + 1`. The attribute lives at `model.rope_deltas` in 4.49 and `model.model.rope_deltas` in 5.x; handle both like `_visual()` does.
- [ ] **Step 4:** `04_descriptive_accuracy.py --out-tag TAG` writes `descriptive_accuracy_<model>_<TAG>.csv` and its own `.state.json`; the fingerprint records `ablation_positions`. CPU test: the default output name is unchanged.
- [ ] **Step 5:** `11_report.py`: if `descriptive_accuracy_<model>_pos.csv` exists, add the section `Stage 4 - token ablation, positions preserved`, with the same rows as the existing token rows. CPU test with a fixture file.
- [ ] **Step 6:** Run the CPU suite (all pass, none skipped that weren't skipped before), then commit: `feat(study2): token ablation keeps 2-D image positions behind XAI_ABLATION_POSITIONS`.

### Task 2: Sink probe and sink-corrected attention (secondary analysis)

**Files:**
- Create: `scripts/22_sink_probe.py` (GPU), `scripts/23_sink_corrected.py` (CPU)
- Modify: `src/xai_vlm/metrics/sparsity.py`, `scripts/09_completeness.py` (new basis), `scripts/11_report.py`
- Test: `tests/test_sparsity.py`, `tests/test_completeness.py`, `tests/test_sink_probe.py`

**Interfaces:**
- Produces: `sparsity.mass_inside_region_sinkfree(grid, region, image_size, sinks: list[tuple[int, int]]) -> float` and `sparsity.region_area_fraction_sinkfree(grid_shape: tuple[int, int], region, image_size, sinks) -> float`. The null is `(region area − area of sink cells inside the region slice) / (image area − area of all sink cells)`, with cell area `(W/cols)*(H/rows)`. `attention_sinks_<model>.json`: `{"factor": 10, "probes": ["gray128", "noise0", "noise1", "noise2"], "shapes": {"<rows>x<cols>": [[r, c], ...]}, "max_ratio": {"<rows>x<cols>": float}}`. `sparsity_sinkfree_<model>.csv` columns: `image_id, rule_id, mass_inside_region, region_area_fraction, n_sink_cells, sink_inside`. `09 --basis attention-sinkfree` writes `completeness_attention-sinkfree_<model>.csv`.

- [ ] **Step 1:** Tests. `test_sinkfree_with_no_sinks_equals_original`: on 200 random grids and regions, the `_sinkfree` functions with `sinks=[]` equal `mass_inside_region` / `region_area_fraction` to 1e-12. `test_sinkfree_removes_mass_and_area`: a 4×4 grid with mass 0.5 in sink cell (0, 3) and 0.5/15 in each other cell, and the region over the left half (8 cells, sink outside). Original: mass 8/30, null 0.5. Sink-free: mass and null both exactly 8/15, so uniform attention is scored as uniform. `test_unknown_shape_is_nan`: a grid shape not in the JSON gives NaN and is counted in the script's summary.
- [ ] **Step 2:** Implement the two functions next to the originals, reusing `_region_slice`.
- [ ] **Step 3:** `22_sink_probe.py --model T`. Collect the distinct `(w, h)` image sizes in the manifest. For each size, make 4 probe images (uniform RGB(128,128,128); uniform noise with seeds 0, 1, 2). Read `backend.attention()` for all 4 rules. Average the 16 normalised grids per shape and mark cells above `10/(rows*cols)`. CPU test with `backends/fake.py`: a fake grid with one hot cell yields exactly that cell.
- [ ] **Step 4:** `23_sink_corrected.py --model T` reads `attention_grids_<T>/`, `regions_<T>.csv` and `attention_sinks_<T>.json`, and writes `sparsity_sinkfree_<T>.csv`. It asserts, as `diag_attention_sink.py` does, that with sinks ignored it reproduces the stored `mass_inside_region` on every row.
- [ ] **Step 5:** Add `09 --basis attention-sinkfree`, plus report sections `Stage 5 - sink-corrected (secondary)` and `Stage 9 - sink-corrected (secondary)`, shown only when the files exist. Tests with fixture files.
- [ ] **Step 6:** CPU suite, then commit: `feat(study2): sink probe and sink-corrected attention as a secondary analysis`.

### Task 3: fp32 check tier

**Files:**
- Modify: `src/xai_vlm/config.py` (`ModelSpec.dtype`, tier `qwen7b-fp32`), `src/xai_vlm/backends/hf.py:93`, every fingerprint that writes `config.COMPUTE_DTYPE` (grep `compute_dtype` in `scripts/` and `src/xai_vlm/runner.py`)
- Create: `cluster/fp32_parity.sbatch` (modelled on `cluster/envB_parity.sbatch`)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `ModelSpec.dtype: str = ""` and the property `ModelSpec.compute_dtype -> str` (`dtype or COMPUTE_DTYPE`). Tier `qwen7b-fp32`: repo `Qwen/Qwen2.5-VL-7B-Instruct`, `weights="qwen7b-4bit"`, `quantization="none"`, `dtype="float32"`.

- [ ] **Step 1:** Tests. `test_compute_dtype_defaults_to_bf16`: every existing tier reports `"bfloat16"`. `test_fp32_tier`: `resolve_tier("qwen7b-fp32").compute_dtype == "float32"`.
- [ ] **Step 2:** Implement. The backend and fingerprints read `spec.compute_dtype`, so existing fingerprints are unchanged byte for byte. Check this by regenerating one existing fingerprint in a CPU test.
- [ ] **Step 3:** `fp32_parity.sbatch`: Stage 2 of `qwen7b-fp32` on `results/parity_manifest.csv`, `--out-tag fp32-parity`, tree `scholar-a40-rf`, then `21_env_parity.py --a baseline_qwen7b-bf16.csv --b baseline_qwen7b-fp32_fp32-parity.csv`.
- [ ] **Step 4:** CPU suite, then commit: `feat(study2): fp32 check tier and its parity job`.

### Task 4: Scholar batch A (instrument checks)

- [ ] **Step 1:** Commit, deploy (`git archive HEAD requirements studies/02-vlm-xai-study/{src,scripts,tests,cluster}` → Scholar `repo/`, update `COMMIT`), and run the GPU test suite as one job. Acceptance: Task 1's identity test passes for `qwen7b-bf16`, `qwen3b-bf16` and `qwen32b-bf16` (NGPU=2), and the legacy xfail fails.
- [ ] **Step 2:** Queue, in this order: sink probes for `qwen3b-bf16`, `qwen7b-4bit`, `qwen7b-bf16` and `qwen32b-bf16` (under an hour each); `fp32_parity`; then Stage 4 with `XAI_ABLATION_POSITIONS=preserved S4_EXTRA="--out-tag pos"` for `qwen7b-4bit`, `qwen7b-bf16`, `qwen3b-bf16` and `qwen32b-bf16`. The 32B is 2-GPU: give the pending 1-GPU jobs `--dependency=after:<32B job>`, or it starves.
- [ ] **Step 3:** Once Task 0's 7B grids are back, run `23_sink_corrected.py` and `09 --basis attention-sinkfree` locally for all four Qwen tiers.
- [ ] **Step 4:** Copy back byte-exact, regenerate the reports, commit the results and logs.

### Task 5: Qwen3-VL-8B (`qwen3vl-8b`, env B, `norm1000`)

**Files:**
- Modify: `src/xai_vlm/backends/families.py` (`Qwen3VLAdapter`), `src/xai_vlm/config.py` (tier), `requirements/models.lock`
- Test: `tests/test_hf_backend.py`, `tests/test_hf_backend_gpu.py`

**Interfaces:**
- Consumes: `Adapter.ablation_position_ids` and `HFVLMBackend._generate_from_embeds` (Task 1).
- Produces: `Adapter.ablation_context(inputs, keep) -> ContextManager`, a `contextlib.nullcontext()` in the base class. `Qwen3VLAdapter(Qwen25VLAdapter)`: `model_class = "Qwen3VLForConditionalGeneration"`, patch 16, merge 2 (`mask_block` 32). Its `ablation_context` registers forward hooks on the first `len(deepstack_features)` language-model decoder layers. During prefill only, those hooks add `deepstack_features[i][keep_visual]` at the kept visual positions.

- [ ] **Step 1:** CPU tests with fakes. `test_qwen3vl_registered` checks family, convention `norm1000` and env `"B"`. `test_ablation_context_default_is_noop`. `test_deepstack_hook_prefill_only`: a fake decoder layer sees the hook add features on a call with sequence length > 1, and nothing on a call with length 1.
- [ ] **Step 2:** Implement the adapter, tier and lock line. The pixel budget is set on the Qwen3-VL image processor (`size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}` in transformers 5.20). GPU test: the processed image's pixel count is ≤ `MAX_PIXELS`.
- [ ] **Step 3:** GPU tests: Task 1's identity test parametrised with `qwen3vl-8b` (with deepstack hooks on), plus a round trip of one known box in `norm1000`.
- [ ] **Step 4:** Deploy, then run the GPU tests and Stage 0 sizing (`cluster/stage0.sbatch`, `XAI_ENV=envB`). If GO: the `base` chain with `XAI_ENV=envB`, which auto-chains s4/s5/s6/s8/final. If the identity test fails, set token ablation to N/A for this tier and carry on (D-deepstack).
- [ ] **Step 5:** Commit at each gate (adapter; GO and results).

### Task 6: The remaining roster models, one at a time, cheapest first

Each model follows the same five gates. Each gate is its own commit:

1. Adapter, tier and lock line, plus CPU contract tests with fakes (convention round trip; prompt REGION line; `grid()` is `None` exactly when the table says).
2. GPU tests on Scholar, plus the identity test where token ablation applies.
3. Stage 0 sizing. NO-GO is handled like D-qwen2: document it and bring in a reserve (Pixtral-12B, Phi-4-multimodal) only if the user asks.
4. Full chain (`base`, or `vo` for verdict-only models).
5. Copy back and run the sink probe (where there is a grid).

| order | tier | env | convention | token grid | known risk to check at gate 1–3 |
|---|---|---|---|---|---|
| 1 | `llavaov-7b` | A | `norm1` | None (AnyRes tiles) | first grid-less box model: Stage 4-token, 5 and 9 must write N/A rows (Review Focus 5) |
| 2 | `llava15-13b` | A | `norm1` | 24×24 over a 336-px square resize | `mask_block` in original pixels, given the non-aspect-preserving resize |
| 3 | `internvl35-8b` | B | `norm1000` | None (dynamic tiles) | none beyond the convention |
| 4 | `qwen35-9b` | B | verify at Stage 0 | as Qwen3-VL if deepstack | thinking must be off via the chat template (`enable_thinking=False`); check the reply has no `<think>` |
| 5 | `glm41v-9b` | B | `norm1000` (`<\|begin_of_box\|>`) | verify | thinking model: if replies need > 128 new tokens, **stop and ask the user** (Review Focus 4) |
| 6 | `gemma4-12b` | B | verify at Stage 0 | verify | no separate vision encoder: the grid layout must be read from the processor, not assumed |
| 7 | `minicpmv45-8b` | B (custom code) | verify at Stage 0 | None (slices) | `trust_remote_code`: pin the code revision with the weights |
| 8 | `molmo-7b` | A (custom code) | points (new convention `point100`) | verify | Stages 2, 6, 7 plus a separate "point inside annotated box" metric (roster capability table) |

### Task 7: Stage 4 latency guard per call

- [ ] Same fix as `4ba671f` for Stages 6/8: the Stage 4 guard reads each call's own latency, not the two-call row sum. It has to land before the 8-bit arm, because 8-bit tiers are slower. CPU test modelled on the Stage 6 one. Commit.

### Task 8: 8-bit arm, then 4-bit arm

**PAUSED (user, 2026-12-07):** with Scholar available, every roster model runs in 16-bit first. The 8-bit arm starts only after all 16-bit batteries are done, and only if time allows; ask before starting it.

- [ ] **8-bit:** register `<tier>-8bit` (`quantization="8bit"`, the same weights folder) for every model that passed Stage 0 in bf16, including `qwen32b-8bit` (~35 GB, one A40). Run the full chain for each, queued two at a time. Acceptance per tier: coverage verified, and a report next to its bf16 twin.
- [ ] **4-bit:** the same with `quantization="4bit"` (nf4, double quant). `qwen7b-4bit` already exists and `qwen32b-4bit` is registered.

### Task 9: Chapters (one per phase, compiled with latexmk)

- [ ] **s2-11:** "Two instrument faults and a precision check": positions (D-positions), sinks (D-sink), fp32, and qwen2-2b (D-qwen2). Before/after tables for the four Qwen tiers.
- [ ] **s2-12:** Qwen3-VL. **s2-13:** the LLaVA pair. **s2-14:** the env-B group. **s2-15:** the custom-code pair. **s2-16:** 8-bit. **s2-17:** 4-bit.
- [ ] Each chapter follows the usual sections (goal / what was done / results / problems and solutions / standard vs non-standard / implications), with `PAPER-OUTLINE.md` findings revised in the same commit.

## Queue policy

- Keep two jobs runnable or pending at all times: the CPU tasks above are written while the GPU queue drains.
- GPU order: Task 4 batch A → Qwen3-VL Stage 0 → each Task 6 model's Stage 0 as soon as its adapter lands → full chains → 8-bit → 4-bit.
- A 2-GPU job (any 32B bf16) gets the 1-GPU jobs queued behind it with `--dependency=after:<id>`.
- The user's `aa` jobs share the cap. Never reorder or touch them; if they block for long, ask the user.
