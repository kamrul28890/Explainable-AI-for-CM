# Construction-VLM XAI — Study 2 report: detailed outline
*Draft for comments. Shorthand under each heading = what that part will cover.
[fig]/[tab] = planned figure/table · [TODO] = not yet computed · [?] = your call · (s2_x) = source chapter in report/log.*

## 0. Front matter
- Title, authors, date; one-paragraph abstract (question, 14 VLMs, 7 metrics, 3 headline findings)
- Executive summary (1 page): headline table + 5 bullets, for a reader who stops here
- Glossary box: VLM, grounding, faithfulness vs correctness, flip, artefact floor, attention sink, tier

## 1. Introduction
### 1.1 Problem statement
- Construction = high-fatality industry; site inspection is manual, sparse
- VLMs can now answer "is this unsafe?" in plain language + point to where
- Danger: fluent but wrong/decorative explanations; a supervisor can't audit a "black box YES"
- Core question: *when a VLM says "unsafe", can we trust its stated reason?* (≠ accuracy)
### 1.2 Why explanations, not just answers
- Right-answer-wrong-reason; deployment needs a checkable reason
- Faithful (model really used it) vs correct (it's true): two different properties
### 1.3 Research questions
- RQ1 Correctness: does the stated reason + region match the human annotation?
- RQ2 Faithfulness: does the verdict depend on the region the model names (masking, tokens, attention)?
- RQ3 Reliability: stable across reruns? robust to blur/dark/occlusion/contrast/greyscale?
- RQ4 Model choice: how much do family, size, generation, precision change all of the above?
- RQ5 Reference quality: how good are the human annotations themselves (audit)? [?] keep as RQ or as a method
### 1.4 Contributions
- 7-metric explainability battery, one harness for 14 open VLMs
- Pre-registered thresholds/gates; corrections disclosed (region frame, token positions, sinks)
- Annotation audit + rule-4 audit → corrected reference
- Released code, results tree, per-row CSVs [?] release plan
### 1.5 Report roadmap

## 2. Background
### 2.1 Construction safety & the four rules
- OSHA context: PPE, fall protection (1926.501), edge protection, plant/excavator proximity
- Why these four (= dataset's rules)
### 2.2 Vision-language models in brief
- Vision encoder → image tokens → LLM decoder; patch grid; tiling (InternVL/LLaVA-OV) vs single grid (Qwen)
- Tokens, greedy vs sampling decoding (why greedy for main runs, T=0.7 for stability)
- Grounding: models emitting boxes/points; coordinate conventions (pixels, 0–1000, 0–1, points)
### 2.3 Explainable AI for VLMs
- Post-hoc (attention, perturbation/masking, token ablation) vs self-explanation (stated rationale/region)
- Faithfulness vs plausibility literature; masking artefacts (out-of-distribution black boxes)
- Attention-as-explanation debate; attention sinks
### 2.4 Related work
- Dataset paper (Chen & Zou, arXiv 2508.11011): LLaVA-1.5/1.6, MiniGPT-4, GPT-4V/4o — accuracy only
- Sahraoui (2511.15720): Molmo, Qwen2-VL on same data
- Adil et al. 2025/2026: GPT-4o, Gemini, Llama 3.2, InternVL, Gemma-3, Qwen3-VL in construction
- Gap: nobody measures explanation faithfulness+correctness across many VLMs on this task
### 2.5 Study 1 (Florence-2 pilot) — brief
- What it did (163 images, detector-style), why abandoned (no QA, no rationale), what carried over (rules, MIN_N, CI practice)
### 2.6 Current status (as of Dec 2026)
- Done: 14 models in 16-bit (11 main + 3 Qwen appendix), all stages; whole-corpus specificity for 7B; two audits
- Stopped: Qwen2-VL-2B (failed Stage 0 gate; NO bias)
- Paused: 8-bit, then 4-bit arms (only 7B has 4-bit)
- Not done: cross-model paired stats, faithfulness×correctness cross-tab [TODO]

## 3. Methodology
### 3.1 Overview [fig: pipeline diagram data → manifest → model → reply → 11 stages → report]
- One measuring instrument, many models: same prompt, same parser, same harness
- Pre-registration: thresholds + decision gates fixed before results (list in 3.10)
### 3.2 Data: the ConstructionSite dataset
- 10,013 images, train 7,009 / test 3,004; both used (zero-shot, no leakage) — say why
- Record fields: caption, rule_1..4 {box(es), reason}, object boxes, illumination/distance/view, quality_of_info
- [tab] positives per rule: PPE 1,001 · edge 172 · fall 84 · plant 70; any violation 1,278 (12.8%)
- [fig] example image with human box + reason (image 0000102)
- Data insights [fig/tab]: imbalance; 47% "poor info"; metadata distributions; boxes normalised 0–1; multi-box rules; rare-class ceiling (70 rule_4)
- "Compliant" ≠ verified safe (missed / not applicable)
### 3.3 Sampling design (Stage 1)
- Two strata: H = all 1,278 hazard images; C = 1,278 compliant matched on illumination×distance×view (max divergence 1.5%)
- Rules asked: every violated rule + 1 random negative control; compliant: context-aware rule
- Manifest: 3,882 pairs / 2,556 images, seed 42, sha frozen
- Sens from H (n=1,327 hazard pairs), spec from C (n=2,555)
- Whole-corpus extension: remaining 7,457 compliant images, Stage 2 only (7B) (s2_2)
- Prevalence reweighting (PPV via Bayes) — balanced vs deployed precision [TODO check reported]
### 3.4 Prompt & response format
- 4 rule questions (verbatim)
- Format REASON → REGION → ANSWER; why answer-last (measurability; n=8 test, same balanced acc)
- Per-model region unit asked in its native convention; parser + leniency; parse floor 95%
- Greedy, max_new_tokens 128 (GLM 1,024 — thinking model, deviation)
### 3.5 Models (roster)
- [tab] 14 models: tier, lab, size, precision, env (transformers 4.49 / 5.x), region type, box convention, tier class
  - Full battery (attention readable): Qwen2.5-VL 7B, 32B, Qwen3-VL 8B, GLM-4.1V 9B, Gemma 4 12B
  - Box only (tiled): InternVL3.5 8B, MiniCPM-V 4.5, LLaVA-OneVision 7B
  - Point only: Molmo-7B-D · Verdict only: LLaVA-1.5 13B, Llama 3.2 Vision 11B
  - Appendix: Qwen2.5-VL 3B, 7B 4-bit, Qwen3.5 9B · Stopped: Qwen2-VL 2B
- Selection criteria: open weights, fits A40, HF transformers, literature precedent
- [tab] which metrics apply to which tier class (why "n/a" ≠ 0)
- Precision policy: 16-bit for all first; 8/4-bit paused
### 3.6 Compute & software
- RCAC Scholar A40 48 GB (32B on 2 GPUs); 4-h walltime chunks + resumable state
- Shared backend + per-family adapters; env A/B; parity tests (backend 40/40 identical; env B verdict agreement 97.9%)
- Fingerprints (seed, max_pixels, dtype, flags) per results file; coverage verification
### 3.7 Pipeline stage by stage (input → procedure → output → guard)
- Stage 0 Feasibility gate: 30 images; small-object ≥80% GO / 50–80% limitation / <50% stop; latency, VRAM, attention/ablation availability
- Stage 1 Sample (3.3)
- Stage 2 Baseline inference: verdict/region/reason, latency
- Stage 3 Regions: parse, convert to original pixels (region-frame fix), no-region rate
- Stage 4 Descriptive accuracy: black-fill mask + token ablation (positions preserved); artefact floor
- Stage 5 Sparsity: attention grid over image tokens; mass in region vs area; Gini; sink probe
- Stage 6 Stability: 800 rows × 5 sampled reruns, T=0.7
- Stage 7 Efficiency: latency median/p90, VRAM
- Stage 8 Robustness: 5 perturbations at pre-approved strengths, 1,600-row subset
- Stage 9 Completeness: attention-based (redesign of ablation version, F7)
- Stage 10 Correctness: similarity + hazard + IoU
- Stage 11 Report: bootstrap CIs, per-rule, per quality tier
- Guards: parse floor, latency ceiling, per-reply guards, coverage check — and what happens when one trips
### 3.8 Metric definitions (one subsection each: question · formula · denominator · threshold · caveat)
- 0 Verdict accuracy: sensitivity, specificity, false-alarm, YES share, parse rate; PPV reweighted
- 1 Descriptive accuracy (faithfulness): flip rate YES→NO after masking the stated region (black; tokens); artefact floor = NO→YES rate on NO answers with a region under same edit; claim only if flip > floor
- 2 Sparsity: attention mass inside region > region area share ("beats area null"); lift ≥2×; sink-free variant (cells >10× uniform on content-free probes removed); Gini (secondary) [?] keep Gini
- 3 Stability: unanimous share over 5 reruns; majority overturns greedy; region flicker; unreadable share; centroid drift >10% diagonal
- 4 Efficiency: median s/call (one A40), p90, VRAM; GLM caveat
- 5 Robustness: verdict survival per perturbation (blur σ=1% long side, −2 EV, 50%×50% central occlusion, contrast 0.4, greyscale); occlusion split by hazard hidden ≥10%; region drift; never pooled
- 6 Completeness: supported / weak / no usable explanation (over all questions); note dependence on YES share → also report supported share of stated regions [TODO]
- 7 Correctness: correct = MiniLM cosine ≥0.60 AND hazard type matched AND IoU ≥0.30 (YES answers on hazard images with box); point-in-box for Molmo vs fixed-centre baseline
- Box-convention check (5 readings) per model
### 3.9 Reference-standard audits
- §5.5 audit: 100 images stratified (25H/25C × 2 tiers); Claude first reader blind, owner adjudicates; disagreement rate 11.9% [5.2, 19.9] (s2_6)
- Rule-4 audit: 92 of 323 rows; excavator false alarms partly real → corrected FA/spec (s2_7)
- Graded-slope ruling (no edge = no rule_2/3)
### 3.10 Statistical treatment & reporting rules
- Bootstrap CIs (10,000), n reported everywhere; n<30 below floor; † <50 rows
- Paired comparisons (McNemar/Wilcoxon) across models [TODO]
- Report per rule and per quality_of_info; never average across metrics
- Pre-registered thresholds table (sim 0.60, IoU 0.30, parse 0.95, latency 25 s, sink 10×, Stage 0 gates, Stage 8 strengths)
### 3.11 Corrections made during the study (transparency)
- Region frame: boxes in resized-input frame → rescaled; IoU≥0.5 2.1%→40.6%, correct 2.4%→31.6% (s2_8)
- Token ablation positions + repetition-penalty → identity check (s2_11)
- Attention sink (32B fixed cell 35.7% mass) → sink-free secondary (s2_11)
- patch_grid pre-resize; Stage 6 sampling params pinned for Llama; per-reply guards
- Superseded results kept, never overwritten

## 4. Results
### 4.1 Feasibility (Stage 0) per model [tab] — GO / GO with limitation / NO-GO (Qwen2-2B)
### 4.2 Verdict accuracy [tab+fig: sens vs spec scatter]
- YES bias almost universal; only GLM (56.2) & LLaVA-1.5 (50.5) reach 50% spec; Molmo 0.9, LLaVA-OV 6.2
- Per-rule sensitivity (rule_4 weakest; quantisation effect 26 vs 81% for 7B)
- Whole-corpus specificity (7B: 40–43% over 8,735 compliant)
- Audit-corrected figures (rule_4 FA, adjudicated labels)
### 4.3 Explanation offered (Stage 3) — no-region rates; LLaVA-1.5 none, LLaVA-OV <2%
### 4.4 Correctness (Metric 7) [tab+fig]
- Correct: GLM 39.9 · Qwen3-VL 42.0 · 32B 47.6 · 7B 33.8 · Gemma 18.5 · InternVL 8.3 · MiniCPM 9.4
- Decomposition: hazard named (>96% most) vs IoU (binding constraint) vs similarity
- Molmo point-in-box 54.9 vs centre 18.0
- Right-answer-wrong-reason rate [TODO explicit]
### 4.5 Faithfulness (Metrics 1, 2, 6)
- Black flip vs floor per model [fig: flip vs floor with CIs]; GLM only model clearing floor (37.2 vs 22.7, n=44)
- Token removal flips below floor in every tier where it applies (Gemma n/a: 1-D positions)
- Attention beats area null 88–98% (32B 87.8; Gemma 61.9); sink-free; rule_3 at 32B 59.6→92.8% sink-free
- Completeness supported shares
### 4.6 Stability (Metric 3) — unanimous 10.5% (LLaVA-1.5) → 87.1% (Qwen3-VL); overturns; flicker; LLaVA-OV halted
### 4.7 Efficiency (Metric 4) — 0.3 s (LLaVA-1.5) → 10.6 s (GLM); 32B on 2 GPUs
### 4.8 Robustness (Metric 5) [tab+fig: per-perturbation heatmap]
- Blur hardest for all; Llama least robust; Molmo/LLaVA-OV "robust" = YES bias; desaturation reading for PPE
### 4.9 Scale, generation, precision (Qwen ladder) — 3B/7B/32B; Qwen2.5→3→3.5; 4-bit vs bf16 vs fp32 check
### 4.10 Audit results — annotation error rate; model agreement with adjudicated labels
### 4.11 Per-rule and per-quality-tier breakdowns [TODO collate]
### 4.12 Headline summary table (11 main + appendix), as in model_summary_table

## 5. Discussion
### 5.1 Answers to RQ1–RQ5 (one paragraph each)
### 5.2 Faithfulness × correctness cross-tab per model (right for right reason / wrong region used / right region unused / neither) [TODO compute]
### 5.3 Naming the hazard ≠ locating it (hazard >96%, IoU often <30%)
### 5.4 The YES bias and what it does to every other metric (robustness, completeness, stability read through bias)
### 5.5 Is masking evidence trustworthy? artefact floors, black vs tokens, attention as weaker attentional claim
### 5.6 Model-design effects: tiling, thinking models, point vs box, cross-attention (Llama)
### 5.7 Practical implications for site deployment: which profile is acceptable; cost vs quality
### 5.8 Limitations
- Annotation reference imperfect (47% poor info; audit); rare classes (rule_4 n=70); single prompt; greedy only; English only
- Automatic correctness judge (MiniLM) vs expert; IoU 0.3 permissive; one region per reply
- Attention ≠ causation; tiled models no attention; GLM budget deviation; quantisation arms pending
- Zero-shot only; no fine-tuning; no closed models
### 5.9 Falsification check against pre-stated criteria (arch doc §10.4)
### 5.10 Future work — 8-bit/4-bit arms, closed APIs, prompt variants, fine-tuning, human expert judge

## 6. Conclusion

## Appendices
- A Prompts verbatim + parser rules · B Per-model adapter notes & box conventions · C Full per-model reports
- D Stage 0 sheets · E Audit protocol & pages · F Reproducibility (commits, SHAs, envs, job IDs) · G Superseded results
