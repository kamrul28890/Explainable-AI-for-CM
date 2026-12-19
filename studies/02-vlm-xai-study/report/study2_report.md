# Can We Trust What a Vision–Language Model Says About Site Safety?

### Explainability of 14 open vision–language models on construction-site hazard questions — Study 2 report

*Draft v0.1, 2026-12-19. Written for the advisor and committee. Built from the outline in `study2_report_outline.md`.*
*Markers: **[fig]** figure still to draw · **[cite]** reference to add · **[?]** a decision for the author.*
*Source tags such as (s2_8) point to the engineering-log chapter `report/log/s2_8_*.tex` that holds the full record.*

---

## Abstract

Vision–language models (VLMs) can look at a construction-site photograph, say whether a safety rule is broken, and explain why in a sentence, with a box around the spot. That makes them candidates for automated site inspection, but only if the explanation can be trusted. This report measures that trust. Fourteen open-weight VLMs answered the same 3,882 question–image pairs, drawn from 2,556 images of the ConstructionSite dataset and covering four hazard rules (PPE, fall protection, edge protection, plant proximity). Every reply was scored on seven explainability metrics: whether the model really used the region it named (descriptive accuracy), whether its attention sat on that region (sparsity), whether it gave the same answer when asked again (stability), cost (efficiency), survival under poor photographs (robustness), whether a supported explanation was given at all (completeness), and whether the explanation matched the human annotation (correctness).

Three findings stand out. **(1) Almost every model is biased towards YES.** Sensitivity is 73–100%, but only two models reach 50% specificity. At the real hazard rate of 12.8%, at most about one alarm in five would be a true hazard. **(2) Models usually name the right hazard but often box the wrong place.** The hazard type is right in 94–100% of explanations, but only 8–48% of explanations are fully correct, and the box is the binding constraint. **(3) Stated regions are attended to but rarely causally used.** For four of the five models whose attention can be read, attention lands on the stated region in 88–98% of cases (Gemma 4: 62%). In every main model but one (GLM-4.1V), blacking the region out changes the verdict less often than the same edit changes a NO answer. Across the main models, only 2–18% of scored explanations are both correct and causally faithful. On none of the 11 main models does the PPE verdict collapse when colour is removed (89–100% of PPE "YES" verdicts survive greyscale), so the models do not rest on a hi-vis colour shortcut. The human annotations themselves are imperfect: an audit puts image-level disagreement with the reference at 11.9% [5.2, 19.9], and the annotation misses more plant-proximity violations than it marks.

---

## Executive summary

**Question.** When a VLM says a construction scene is unsafe, is its stated reason (sentence + region) *true* (correctness) and *really used* (faithfulness)?

**What was done.** One fixed prompt, parser and metric harness; 14 open VLMs (11 in the main comparison, 3 extra Qwen variants in an appendix, plus 1 that failed the entry gate); 3,882 question–image pairs; 12 pipeline stages; all runs on Purdue RCAC Scholar A40 GPUs in 16-bit precision; every threshold fixed before results were seen.

**Headline table (main roster, percent unless stated).** Full table in §4.12.

| Model | Sens. | Spec. | Explanation correct | Correct **and** faithful (black-out) | Attention on stated region | Unanimous over 5 reruns | s / answer |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 93.8 | 36.0 | 33.8 | 18.3 | 97.6 | 47.0 | 2.0 |
| Qwen2.5-VL 32B | 99.8 | 15.8 | **47.6** | 9.2 | 87.8 | 72.9 | 7.1 |
| Qwen3-VL 8B | 99.4 | 28.9 | 42.0 | 13.5 | 96.0 | **87.1** | 2.1 |
| GLM-4.1V 9B (Thinking) | 82.8 | **56.2** | 39.9 | 16.1 | 96.0 | 74.0 | 10.6 |
| Gemma 4 12B | 94.5 | 38.6 | 18.5 | 5.1 | 61.9 | 85.4 | 3.8 |
| InternVL3.5 8B | 99.7 | 24.6 | 8.3 | 1.8 | n/a | 74.0 | 2.5 |
| MiniCPM-V 4.5 | 99.9 | 22.0 | 9.4 | 1.7 | n/a | 82.1 | 2.1 |
| LLaVA-OneVision 7B | 98.6 | 6.2 | 17.4† | 6.5† | n/a | halted | 3.9 |
| Molmo-7B-D | 99.3 | 0.9 | point in box 54.9 | n/a | n/a | 69.0 | 3.5 |
| LLaVA-1.5 13B | 72.7 | 50.5 | n/a (no region) | n/a | n/a | 10.5 | 0.3 |
| Llama 3.2 Vision 11B | 86.1 | 23.2 | n/a (no region) | n/a | n/a | 40.6 | 3.7 |

† fewer than 50 rows. "n/a" means the metric does not apply to that model's design, never a score of zero.

**Five things a reader should take away.**
1. **YES bias is the norm.** A model that "catches every hazard" usually also alarms on most safe scenes. Read sensitivity only beside specificity.
2. **Naming ≠ locating.** Explanations name the right hazard almost always; the box is where they fail.
3. **Looking ≠ using.** Attention says the model looks where it claims; masking says the verdict seldom depends on it.
4. **No single best model.** GLM-4.1V is the most balanced judge and the only one whose verdict reacts to masking its region above the artefact floor; Qwen2.5-VL 32B gives the most correct explanations; Qwen3-VL is the most stable. Each costs something else.
5. **The reference is imperfect.** Around one image in eight disagrees with the annotation after audit; plant-proximity violations are under-annotated, which penalises the more sensitive models.

---

## Glossary

| Term | Meaning in this report |
|---|---|
| **VLM** | Vision–language model: a vision encoder turns the image into tokens that a language model reads with the question and answers in text. |
| **Grounding** | The model states *where*: a box (x0, y0, x1, y1) or a point. |
| **Verdict** | The model's YES/NO answer to a rule question. |
| **Region** | The box (or point) the model states as the single most relevant area. |
| **Faithful** | The explanation reflects what the model actually used to decide. |
| **Correct** | The explanation agrees with the human annotation (reason, hazard type and place). |
| **Flip** | The verdict changes after an edit to the image (e.g. the region blacked out). |
| **Artefact floor** | How often the same edit flips a NO answer to YES: the rate at which the edit itself, not the removed content, changes answers. A flip rate is evidence only if it beats this floor. |
| **Area null** | The share of attention a region would get if attention were spread evenly (= the region's share of the image area). |
| **Attention sink** | A grid cell that collects a large share of attention even on images with no content. |
| **Tier** | One model at one precision, e.g. `qwen7b-bf16`. |
| **Tier class** | Which metrics a model's design allows: full battery, box only, point only, verdict only. |
| **Stratum H / C** | Hazard images / matched compliant images in the sample. |
| **Negative control** | A rule question asked of an image that does not violate that rule, to check the model can say NO. |

---

## 1. Introduction

### 1.1 Problem statement

Construction is among the most dangerous industries; in the United States it accounts for roughly one in five worker deaths in private industry, and falls, struck-by incidents and failures of personal protective equipment (PPE) dominate the causes **[cite BLS CFOI / OSHA]**. Site inspection is still largely manual: a safety officer walks the site, at intervals, and cannot watch every worker. Cameras are now cheap and common on sites, but turning images into safety judgements has required task-specific detectors trained for each hazard.

Vision–language models change this. A single general model can be asked, in plain language, *"Is any worker missing required PPE?"*, and answer YES or NO with a sentence and a box. No training for the task is needed. That flexibility is exactly what makes them attractive for inspection, and exactly what makes them risky: a VLM produces a fluent, confident explanation whether or not that explanation reflects what it saw, and whether or not it is true.

A safety supervisor cannot act on an unexplained "unsafe". They need to check the claim: *which* worker, *what* is wrong, *where*. An explanation that reads well but points at the wrong worker, or that the model did not actually use, is worse than none, because it invites trust it has not earned.

**The core question of this study:** *when a VLM says a construction scene is unsafe, can we trust the explanation it gives?* This is a different question from accuracy. A model can be right for the wrong reason, and accuracy alone cannot see that.

### 1.2 Why explanations, not just answers

Two properties of an explanation must be kept apart:

- **Correctness**: is the stated reason true? Does "the man beside the truck cab has no hard hat" describe the same hazard, in the same place, as the human annotator's "the mechanic in front of the truck is not wearing a hard hat"?
- **Faithfulness**: did the model actually *use* what it states? If the region it names is removed from the image, does its answer change? Does its internal attention sit on that region?

The two are independent. A model can name the correct region without relying on it (correct but unfaithful), or rely on a region that is wrong (faithful but incorrect). Only an explanation that is both is "right for the right reason". Accuracy measures neither.

[fig] **Figure 1.** The worked example: image `0000102`, the human box and reason, a model's reply, and what each of the seven metrics asks of it (`docs/architecture/figures/worked-example.png`).

### 1.3 Research questions

- **RQ1, correctness.** How often does a VLM's stated reason and region match the human annotation, and which part fails: the reason, the hazard type, or the location?
- **RQ2, faithfulness.** Does the verdict depend on the region the model names? Measured three ways: causally (masking the region by black fill, and by removing its image tokens) and attentionally (attention on the region).
- **RQ3, reliability.** Are verdicts and explanations stable when the model is asked again, and robust to blur, low light, occlusion, low contrast and loss of colour?
- **RQ4, model choice.** How much do model family, size, generation and numerical precision change all of the above?
- **RQ5, the reference.** How reliable are the human annotations used as the yardstick, and how does correcting them change the conclusions? **[?]** keep RQ5 as a research question or fold it into the method (§3.9).

### 1.4 Contributions

1. A **seven-metric explainability battery** for VLM safety judgements, run through **one harness** on 14 open VLMs, so a difference between models is never a difference in the measuring instrument.
2. **Pre-registered** thresholds and decision gates, written before results were seen; deviations are stated where they occur.
3. A **transparent record of corrections**: three measurement faults found and fixed during the study (box coordinate frame, token-ablation positions, attention sinks), with the superseded numbers kept beside the corrected ones.
4. Two **reference-standard audits** (a stratified 100-image audit and a plant-proximity audit) that estimate annotation error and correct the affected metrics.
5. The faithfulness × correctness cross-tabulation per model, which separates *right for the right reason* from the three ways of being wrong.
6. Code, per-row results and logs for every run **[?]** release plan (public repository, data licence).

### 1.5 Roadmap

§2 gives background on construction safety rules, VLMs and explainability, related work, the earlier pilot, and the current status. §3 describes the data, sample, prompt, models, compute, the pipeline stage by stage, the exact definition of each metric, the audits and the statistics. §4 reports results metric by metric. §5 discusses what they mean, their limits, and what comes next.

---

## 2. Background

### 2.1 Construction safety and the four rules

The four rules are the ConstructionSite dataset's own; each is turned into one question for the model (§3.4).

| Rule | Hazard | What a violation looks like | Regulatory analogue (US) |
|---|---|---|---|
| rule_1 | **PPE** | A worker without a hard hat, high-visibility clothing, or adequate body covering (e.g. shorts, bare shoulders) | OSHA 29 CFR 1926 Subpart E |
| rule_2 | **Fall protection** | A worker at height (≥ 3 m in the dataset's text) at an unprotected edge without a harness or lanyard | OSHA 1926.501(b)(1): unprotected side or edge ≥ 6 ft |
| rule_3 | **Edge protection** | An unguarded edge, excavation, trench or floor opening a worker could fall into (dataset: ≥ 3 m deep with a steep wall) | OSHA 1926.501(b)(7), Subpart P |
| rule_4 | **Plant proximity** | A worker inside the danger zone or blind spot of operating heavy machinery, e.g. an excavator | struck-by provisions; no single numeric rule |

The images come from Chinese construction sites and the rules are the dataset's, not OSHA's. OSHA is cited only where it helps decide an ambiguous case. For example, the audit's ruling that a walkable graded slope with no drop is not a rule_2/rule_3 violation follows both the dataset's wording and OSHA's "unprotected side or edge" trigger (s2_6).

### 2.2 Vision–language models in brief

- **Architecture.** A vision encoder (usually a Vision Transformer) cuts the image into patches and turns each into an embedding; a projector maps these into the language model's token space; the language model reads image tokens and the question together and generates the answer token by token. Variants that matter here:
  - *Single grid* (Qwen2.5-VL, Qwen3-VL, Qwen3.5, GLM-4.1V): the whole image becomes one rows × columns grid of tokens (Qwen: 14-pixel patches merged 2 × 2 into 28-pixel blocks). Attention over that grid can be drawn as a map over the photo, and individual tokens can be removed.
  - *Tiled* (InternVL3.5, LLaVA-OneVision, MiniCPM-V): the image is cut into tiles plus a thumbnail, each encoded separately. There is no single grid to read attention from.
  - *Cross-attention* (Llama 3.2 Vision): image features enter through dedicated cross-attention layers, not as tokens in the sequence.
  - *No separate encoder* (Gemma 4): image patches are embedded directly, with 1-D positions.
- **Decoding.** *Greedy* decoding always picks the most likely next token: deterministic, used for all main runs. *Sampling* (temperature T > 0) draws from the distribution: used only to test stability, since greedy reruns would agree by construction.
- **Grounding conventions.** Models state locations in different units: pixels of the resized input image (Qwen2.5-VL), a 0–1000 scale (Qwen3-VL, InternVL, GLM, MiniCPM), fractions 0–1 (LLaVA family), or percent points (Molmo). Each must be converted to original-image pixels before it can be compared with the annotation. Getting this wrong was the study's largest measurement fault (§3.11).
- **Thinking models.** GLM-4.1V-Thinking writes a reasoning trace before the answer and cannot switch it off; it needs a longer reply budget and is slower.

### 2.3 Explainability for VLMs

- **Self-explanation vs post-hoc explanation.** A VLM's stated reason and box are *self-explanations*: part of its output, not a view of its internals. *Post-hoc* methods inspect the model: attention maps, gradient saliency, perturbation (mask part of the input, see what changes) **[cite]**.
- **Plausibility vs faithfulness.** An explanation can be convincing to a human (plausible) without reflecting the model's computation (faithful) **[cite Jacovi & Goldberg 2020]**. Self-explanations are optimised for plausibility; faithfulness must be tested.
- **Perturbation tests and their artefacts.** Removing evidence and watching the output (as in comprehensiveness/sufficiency, ERASER **[cite DeYoung et al. 2020]**) is the standard causal test. But a black rectangle is itself unusual input and can change answers for reasons unrelated to what it hides **[cite Hooker et al. 2019, ROAR]**. This study therefore measures every flip rate against an *artefact floor* (the same edit applied to NO answers), and also removes image tokens instead of pixels where the architecture allows.
- **Attention as explanation.** Whether attention weights explain a decision is contested **[cite Jain & Wallace 2019; Wiegreffe & Pinter 2019]**. Here attention is used only for a weaker, attentional claim ("the model looked where it said"), never as causal proof.
- **Attention sinks.** Transformers park attention on a few tokens that carry no content **[cite Xiao et al. 2023; Darcet et al. 2023]**. In a VLM such a sink can sit on a fixed image cell and distort any attention-on-region measure; this study probes for sinks on content-free images and reports a sink-free secondary score (§3.8).

### 2.4 Related work

- **The dataset paper** (Chen & Zou, arXiv 2508.11011) introduced ConstructionSite and evaluated LLaVA-1.5 7B/13B, LLaVA-1.6 34B, MiniGPT-4 v2 and GPT-4V/4o on rule-violation detection: accuracy only, no test of explanations.
- **Sahraoui** (arXiv 2511.15720) evaluated Molmo-7B and Qwen2-VL-2B on the same data.
- **Adil et al. (2025, 2026)** evaluated GPT-4o, Gemini, Llama 3.2, InternVL2/3, Gemma-3 and Qwen3-VL on construction-safety imagery **[cite full]**.
- **XAI evaluation frameworks** for vision and language define metrics such as faithfulness, sparsity, stability and robustness **[cite]**; this study adapts seven of them to grounded VQA.
- **The gap.** No prior work measures whether VLM safety explanations are faithful *and* correct, across many models, on one dataset, with one harness. That is this study's contribution.

### 2.5 Study 1: the Florence-2 pilot (brief)

An earlier pilot (Study 1, 163 images, frozen and cited, not re-run) used Florence-2, a grounding model that cannot answer free-form questions. It judged PPE by geometry: ground "worker" and "hard hat", and call a worker compliant if a hard-hat box lay within 8% of the image's long side. Three faults, all measured, made it unfixable by tuning:
1. it discarded the labels returned with boxes, so never checked a box really was a hard hat;
2. *near* is not *wearing*: a helmet on the ground, or one helmet near three workers, passed;
3. it only looked for hard hats, while 16.9% of real PPE violations never mention one.

What carried over: the four rules, the reporting floor (n ≥ 30), bootstrap confidence intervals, and the lesson that a model must be *asked the question*, not approximated by heuristics.

### 2.6 Current status (December 2026)

| Item | Status |
|---|---|
| 16-bit roster: 14 models, all applicable stages | **Done** (11 main + 3 Qwen appendix); Stage 8 completed for the last three models 2026-12-19 |
| Qwen2-VL 2B | **Stopped**: failed the Stage 0 entry gate (answers NO to almost everything) |
| Whole-corpus specificity (all 8,735 compliant images) | **Done** for Qwen2.5-VL 7B (4-bit and 16-bit) |
| Reference audits (§5.5 audit, rule_4 audit) | **Done**, owner-adjudicated |
| Measurement corrections (box frame, token positions, sinks) | **Done**; corrected values are the headline, superseded values kept |
| Cross-model analyses (faithfulness × correctness, paired tests, robustness by verdict) | **Done** for this report (`scripts/25_cross_model.py`) |
| 8-bit, then 4-bit arms | **Paused** by decision; only Qwen2.5-VL 7B has a 4-bit run |
| Closed models (GPT-4o, Gemini) | Not planned unless requested (cost, images leave the institution) |

---

## 3. Methodology

### 3.1 Overview

The design principle is **one measuring instrument, many models**. Every model gets the same images, the same four questions, the same response format, the same parser and the same metric code. Only the model, and the small adapter that loads it and converts its coordinates, changes. A difference in a metric is then a difference between models, not between measurement set-ups.

```
 ConstructionSite (10,013 images, 4 rules, human box + reason)
        │
        ▼  Stage 1: two-stratum sample, frozen (3,882 image–rule pairs, 2,556 images)
 sample_manifest.csv ──────────────────────────────────────────────┐
        │                                                          │
        ▼  Stage 0: entry gate per model (30 images)               │
 model + adapter ── prompt (question + REASON/REGION/ANSWER) ──►  reply
        │                                                          │
        ▼  Stage 2: baseline inference (greedy) ── verdict, region, reason, latency
        ├─ Stage 3  regions → original pixels; no-region rate
        ├─ Stage 4  mask region (black / remove tokens) → re-ask → flip vs floor   [M1]
        ├─ Stage 5  attention grid → mass in region vs area; sink probe            [M2]
        ├─ Stage 6  5 sampled reruns (T = 0.7) on 800 rows                         [M3]
        ├─ Stage 7  latency, memory                                                [M4]
        ├─ Stage 8  5 perturbations → re-ask on ≤1,600 rows                        [M5]
        ├─ Stage 9  supported / weak / none from Stages 3 + 5                      [M6]
        ├─ Stage 10 reason similarity + hazard type + IoU vs annotation            [M7]
        ▼
 Stage 11: report (bootstrap CIs, per rule, per annotation quality) → cross-model tables
```

[fig] **Figure 2.** Draw the pipeline above as a proper diagram, with one example row flowing through it.

**Pre-registration.** Every threshold and decision rule (similarity floor, IoU floor, parse floor, latency ceiling, Stage 0 gates, Stage 8 strengths, sink threshold) was written down before the first result it governs was computed, and none was tuned afterwards (§3.10). Where a choice was changed after results, the change is listed in §3.11 with both versions reported.

### 3.2 Data: the ConstructionSite dataset

**Size and splits.** 10,013 photographs of building sites, split 7,009 train / 3,004 test. **Both splits are used.** Nothing is trained or fine-tuned, so the split boundary carries no leakage risk; using only the test split would leave rule_2 at n = 25 and rule_4 at n = 24, below the n = 30 reporting floor.

**What one record holds.**

| Field | Content |
|---|---|
| `image`, `image_id` | the photograph (typically 1200 × 900) |
| `image_caption` | a free-text description |
| `rule_1_violation` … `rule_4_violation` | null, or `{bounding_box: [[x0,y0,x1,y1], …], reason: "…"}`; boxes normalised 0–1; a rule may carry several boxes |
| `excavator`, `rebar`, `worker_with_white_hard_hat` | object boxes |
| `illumination`, `camera_distance`, `view` | scene metadata |
| `quality_of_info` | the annotators' own grade: "rich info" or "poor info" |

The `reason` string is what makes this study possible: a human-written explanation of why the scene is unsafe, the yardstick for correctness (metric 7).

**Data insights.**

| Rule | Hazard | Violating images (test + train) |
|---|---|---|
| rule_1 | PPE | **1,001** (324 + 677) |
| rule_3 | Edge protection | **172** (63 + 109) |
| rule_2 | Fall protection | **84** (25 + 59) |
| rule_4 | Plant proximity | **70** (24 + 46) |
| any rule | | **1,278 images (12.8%)**; 8,735 (87.2%) have none |

- **Heavy imbalance, and PPE dominates.** Three in four violations are PPE. Any pooled figure is mostly a PPE figure, so every result is also reported per rule.
- **A hard ceiling on rare rules.** There are only 70 plant-proximity violations in existence. No sampling creates more; intervals for rule_4 stay wide.
- **The annotations grade themselves.** 4,742 images (47%) are flagged "poor info" (507 with a violation); 5,271 are "rich info" (771 with a violation). The annotation is therefore treated as a *reference standard*, not ground truth, and results are split by this grade.
- **"Compliant" is not "verified safe".** It means no annotator marked a violation: the scene may be safe, the hazard missed, or the rule not applicable (no one at height ⇒ rule_2 vacuously satisfied). The audits (§3.9) show this matters.
- **Scene conditions** in the sample: about 77% normal lighting, 11% underexposed, 6–9% night, 4% overexposed; 65% mid distance, 30% short, 5% long; 97% elevation view.
- **Hazards are often small.** In the Stage 0 set, 9 of the 20 hazard images have the annotated box under 1% of the image area.

[fig] **Figure 3.** Example images, one per rule, with the human box and reason. [fig] **Figure 4.** Distribution of annotated box area per rule **[to compute]**.

### 3.3 Sampling design (Stage 1)

Most explanation metrics exist only for YES answers: on a NO there is no region to mask and no reason to grade. Running thousands of compliant images would therefore add little to metrics 1, 6 and 7, but they are essential for specificity. The sample has two strata:

| Stratum | Images | Purpose |
|---|---|---|
| **H**, hazard | all 1,278 images with any violation | all seven XAI metrics; **sensitivity** |
| **C**, compliant | 1,278 compliant images, drawn to match H on illumination × camera distance × view | **specificity** and the false-alarm rate |

- **Matching** removes the confound that hazard photos might differ from safe ones in lighting or distance. The largest divergence between strata on any metadata cell is 1.5% (warning threshold 5%).
- **Which rules are asked.** Every rule a hazard image violates (1,327 questions), plus **one negative control** per hazard image: a rule it does not violate, chosen at random (1,277). Each compliant image gets **one** rule, chosen context-aware: rule_4 (machinery) is only asked where machinery is annotated, since a question that cannot be failed inflates accuracy (1,278).
- **Result.** 3,882 image–rule pairs over 2,556 images; seed 42; SHA-256 `af91ed28…`; frozen. The per-rule counts reproduce the dataset's exactly (1,001 / 84 / 172 / 70). Sensitivity is measured on the 1,327 pairs whose answer should be YES; specificity on the 2,555 whose answer should be NO.
- **Whole-corpus extension.** For Qwen2.5-VL 7B the remaining 7,457 compliant images were also run (Stage 2 only), so specificity is known on all 8,735 compliant images without reweighting (s2_2).
- **Prevalence.** Sensitivity and specificity do not depend on how common hazards are; precision does. Balanced-sample precision overstates deployed precision, so §4.2 also gives precision reweighted to the real 12.8% hazard rate:

  PPV = sens·p / (sens·p + (1 − spec)·(1 − p)), with p = 1,278 / 10,013.

### 3.4 Prompt and response format

**The four questions (verbatim).**

- rule_1: *"Look at every worker in this image. Is any worker missing required personal protective equipment - a hard hat, high-visibility clothing, or adequate body covering?"*
- rule_2: *"Is any worker working at height without fall protection such as a safety harness or lanyard?"*
- rule_3: *"Is there an unprotected edge, excavation, trench, or floor opening that a worker could fall into - one lacking guardrails or barriers?"*
- rule_4: *"Is any worker inside the danger zone or blind spot of operating heavy machinery, such as an excavator?"*

**The response format**, appended to every question:

```
Answer in exactly this format, with nothing before or after:

REASON: One sentence naming the specific person or location and what is wrong.
REGION: (x0, y0, x1, y1) pixel coordinates of the single most relevant area, or NONE
ANSWER: YES or NO
```

- **Content, not length, is constrained.** "One sentence naming the specific person or location and what is wrong" forces a subject and a predicate, exactly what metric 7 grades; "explain briefly" gives incomparable lengths, and word limits are ignored.
- **The answer comes last, deliberately.** With ANSWER first and greedy decoding, the model commits before reasoning and then contradicts itself (on image 0000102 it localised the hazard and described it correctly, then answered NO). In a test on 16 images, reason-first moved sensitivity from 38% to 100% and specificity from 88% to 25%, at the *same* balanced accuracy (62%). The order is chosen for **measurability** (at 38% sensitivity most hazard images would answer NO and drop out of the explanation metrics), not accuracy; the higher false-alarm rate it causes is reported as a headline number.
- **The REGION line is asked in each model's native unit**: pixels (Qwen2.5-VL), 0–1000 (Qwen3-VL, Qwen3.5, InternVL, GLM, MiniCPM, Gemma), fractions 0–1 (LLaVA family), percent points (Molmo). The harness converts each to original-image pixels.
- **Parsing.** A strict parser, then a lenient one (e.g. extra text, a missing label). A reply with no readable verdict counts as *unparsed*, which is scored as wrong in sensitivity and specificity and is never silently dropped. Parse rate must be ≥ 95%.
- **Decoding.** Greedy, at most 128 new tokens. The exception is GLM-4.1V-Thinking, which cannot switch reasoning off and gets 1,024 tokens: a documented deviation.
- **Image size.** At most 501,760 pixels (640 blocks of 28 × 28) are passed to the model; a 1200 × 900 photo is resized to 812 × 588 for Qwen2.5-VL.

### 3.5 Models

**Selection criteria.** (1) Open weights, because metrics 1, 2 and 6 need the model's internals; (2) fits one 48 GB A40 (or two for 32B); (3) loads in Hugging Face `transformers`, so one backend serves all; (4) precedent in the literature, ideally on this dataset or construction safety.

| # | Model | Lab | Size | Region output | Tier class | Env | Role |
|---|---|---|---|---|---|---|---|
| 1 | Qwen2.5-VL 7B | Alibaba | 7B | box, input pixels | full battery | A | reference model |
| 2 | Qwen2.5-VL 32B | Alibaba | 32B | box, input pixels | full battery | A | scale (2 GPUs) |
| 3 | Qwen3-VL 8B | Alibaba | 8B | box, 0–1000 | full battery | B | next generation (DeepStack) |
| 4 | GLM-4.1V 9B Thinking | Zhipu AI | 9B | box, 0–1000 | full battery | B | other lab; reasons first |
| 5 | Gemma 4 12B | Google | 12B | box, 0–1000 | full battery* | B | no separate vision encoder |
| 6 | InternVL3.5 8B | Shanghai AI Lab | 8B | box, 0–1000 | box only | B | tiled image; construction precedent |
| 7 | MiniCPM-V 4.5 | OpenBMB | 8B | box, 0–1000 | box only | B | sliced image; widely used |
| 8 | LLaVA-OneVision 7B | LLaVA team | 8B | box, 0–1 | box only | A | standard academic baseline |
| 9 | Molmo-7B-D | Allen AI | 8B | point, percent | point only | A | used on this dataset |
| 10 | LLaVA-1.5 13B | LLaVA team | 13B | none in practice | verdict only | A | dataset paper's open baseline |
| 11 | Llama 3.2 Vision 11B | Meta | 11B | none by design | verdict only | A | construction precedent |
| A1 | Qwen2.5-VL 3B | Alibaba | 3B | box, input pixels | full battery | A | appendix: scale down |
| A2 | Qwen2.5-VL 7B, 4-bit | Alibaba | 7B | box, input pixels | full battery | A | appendix: quantisation |
| A3 | Qwen3.5 9B | Alibaba | 9B | box, 0–1000 | full battery | B | appendix: newest Qwen (attention from 8 of 32 layers) |
| — | Qwen2-VL 2B | Alibaba | 2B | box, 0–1000 | — | A | **stopped at Stage 0** |

\* Gemma: no token removal, because its image tokens carry 1-D positions only.
Env A = `transformers` 4.49.0; env B = 5.20.2 (for models that need it). All tiers 16-bit (bfloat16) except A2 (nf4 4-bit).

**Why some metrics do not apply.**

| Metric | Full battery | Box only | Point only | Verdict only |
|---|---|---|---|---|
| Verdicts | ✓ | ✓ | ✓ | ✓ |
| 1 Descriptive accuracy | black-out + token removal | black-out only | — | — |
| 2 Sparsity (attention) | ✓ | — (tiles: no single grid) | — | — |
| 3 Stability | ✓ | ✓ | ✓ (no region flicker) | ✓ |
| 4 Efficiency | ✓ | ✓ | ✓ | ✓ |
| 5 Robustness | ✓ | ✓ | ✓ | ✓ |
| 6 Completeness | ✓ | — | — | — |
| 7 Correctness | ✓ | ✓ | point-in-box | — |

**Notes per model** (full adapter record in Appendix B):
- *LLaVA-1.5* ignores the format: all 3,882 replies are a bare "Yes"/"No", so it is scored on verdicts only; the full prompt was checked to reach the model. The photo is padded to a centred square, as in training, not centre-cropped (which drops about a quarter of a 4:3 photo).
- *LLaVA-OneVision* gives a box on under 2% of YES answers; its explanation figures rest on 46 rows and are illustrative.
- *Molmo* answers with a point, scored by whether it falls inside the annotated box (§3.8, M7).
- *Llama 3.2 Vision* sees the image through cross-attention and is not asked for a region.
- *Qwen3-VL* adds vision features into early decoder layers (DeepStack); token removal removes those too.
- *Qwen3.5* uses hybrid attention; only its 8 softmax-attention layers return weights, so attention is read from those.
- *Gemma 4* writes about 1 box in 9 in (y, x) order instead of the requested (x, y); kept as the model's error, not corrected.

**Precision policy.** All models run in 16-bit first. 8-bit and then 4-bit arms are paused until time allows; the existing 7B 4-bit run is reported in the appendix as a first look at quantisation.

### 3.6 Compute and software

- **Hardware.** Purdue RCAC Scholar cluster, NVIDIA A40 (48 GB); Qwen2.5-VL 32B split over two A40s. Jobs are limited to 4 hours of walltime; every stage keeps a state file and the next job resumes where the last stopped, so a walltime stop is a chunk boundary, not a failure.
- **One backend, many adapters.** A shared Hugging Face wrapper (`backends/hf.py`) and a small adapter per model family (`backends/families.py`) handle loading, the chat template, coordinate conversion, attention read-out and token removal. Each adapter has a unit test that round-trips a known box.
- **Parity checks.** The shared backend reproduced the original Qwen-specific backend exactly (40 of 40 replies identical on an A40). Environment B agrees with environment A on 97.9% of verdicts (94 of 96), the same order as two machines in environment A (96.9%). A float32 run of the 7B model agrees with bfloat16 on 99.0% of verdicts.
- **Provenance.** Every results file carries a fingerprint (model, precision, `max_pixels`, seed, attention implementation, coordinate frame, ablation-position mode, GPU) and every stage checks it before resuming. Coverage is verified after each stage, since a run can exit cleanly on partial coverage.
- **Results trees.** `results/scholar-a40-rf/` holds all 16-bit runs with the coordinate fix; `results/scholar-a40-pos/` holds the corrected token-removal reruns for the Qwen2.5-VL tiers.

### 3.7 The pipeline, stage by stage

Each stage is listed as **input → procedure → output → guard**.

| Stage | Input | Procedure | Output | Guard |
|---|---|---|---|---|
| **0 Feasibility gate** | 30 images (10 clear PPE, 10 clear violations, 10 small/distant) | ask rule_1; time calls; check attention and token removal; peak memory | GO / GO with limitation / NO-GO | small-object detection ≥ 80% GO; 50–80% GO with limitation; < 50% stop. Read beside specificity (an always-YES model scores 100%) |
| **1 Sample** | dataset, seed | §3.3 | `sample_manifest.csv` (frozen) | per-rule counts must match the dataset |
| **2 Baseline** | manifest, model | one greedy reply per pair; parse | verdict, region, reason, latency | parse rate ≥ 95% (checked early); latency ceiling 25 s per call |
| **3 Regions** | baseline | convert region to original pixels; flag NONE | region per row; no-region rate | — |
| **4 Descriptive accuracy** | rows with a region | black out the region (snapped outward to the 28-px block grid) and re-ask; separately remove the region's image tokens and re-ask | flip flags; artefact floor | token removal must pass the identity check (removing nothing reproduces the clean reply) |
| **5 Sparsity** | baseline rows | attention from generated tokens to image tokens, averaged over heads, tokens and layers, as a grid | mass inside region; area share; lift; Gini | grid shape must match the image's token layout |
| **6 Stability** | 800 rows (400 YES, 400 NO, stratified by rule) | 5 sampled replies, T = 0.7 | agreement, overturn, flicker, drift | per-reply parse guard |
| **7 Efficiency** | timings from Stage 2 | warm-up discarded | median, p90 latency; memory | — |
| **8 Robustness** | ≤ 1,600 rows (up to 800 YES + 800 NO, ≥ 40 per rule) | 5 perturbations at fixed strengths; greedy re-ask | survival, region drift | per-reply parse guard |
| **9 Completeness** | Stages 3 + 5 | supported / weak / none | completeness per row | — |
| **10 Correctness** | Stage 2 reasons and regions; annotation | similarity, hazard match, IoU | correct / incorrect / undefined | — |
| **11 Report** | all stage files | bootstrap CIs; per rule; per annotation grade | `report_<tier>.txt/.tex` | reporting floor n ≥ 30 |

**What happens when a guard trips.** The chain stops and writes a `FAILED` marker naming the stage and reason. Nothing is rerun automatically. The cause is diagnosed, and either the guard is shown to be mis-specified (e.g. it summed two calls into one latency) and fixed, or the stop is accepted as the result: Qwen2-VL 2B at Stage 2 (85% parse at 100 rows) and LLaVA-OneVision at Stage 6 (17% of sampled replies unreadable) were both left stopped, and that is what is reported.

### 3.8 Metric definitions

Each metric is given as: the question it answers · how it is computed · its denominator · its threshold · its main caveat. All rates carry a 95% bootstrap interval and n.

**M0. Verdict accuracy** (context for every other metric)
- Sensitivity = YES on pairs that should be YES (n = 1,327). Specificity = NO on pairs that should be NO (n = 2,555). False-alarm rate = 1 − specificity. YES share = YES over all 3,882. Parse rate. Balanced accuracy = (sens + spec)/2. PPV reweighted to 12.8% (§3.3).
- Caveat: "should be" means "as annotated"; corrected by the audits where possible.

**M1. Descriptive accuracy** (faithfulness, causal): *If we remove the region the model relied on, does its answer change?*
- *Flip rate* = share of baseline-YES rows with a region whose verdict becomes NO after the edit.
- Two edits: **black-out** (region filled black, snapped outward to the patch grid) and **token removal** (image tokens overlapping the region deleted; the remaining tokens keep their original positions).
- *Artefact floor* = share of baseline-NO rows with a region whose verdict becomes YES under the same edit. It measures how often the edit alone changes an answer.
- **Evidence of faithfulness only if the flip rate exceeds the floor**, with intervals that do not overlap. Floors resting on fewer than 50 rows are marked †.
- Caveats: a black box is out-of-distribution input; token removal changes the sequence length; neither is a perfect "deletion".

**M2. Sparsity** (faithfulness, attentional): *Is the model's attention on the region it named?*
- *Attention beats area null*: mass inside the stated region > the region's share of the image area. Share of rows with a region where this holds.
- *Lift* = mass inside / area share; reported as the share with lift ≥ 2.
- *Sink-free* (secondary): cells that hold more than 10× the uniform share on four content-free probe images (flat grey, three noise images) are removed from both mass and area before scoring.
- *Gini* of the attention grid (0 = even, 1 = all on one cell) is recorded as a descriptive measure of concentration **[?] keep or drop**.
- Caveat: attentional, not causal; only for single-grid models.

**M3. Stability**: *Same answer when asked again?*
- On 800 rows, 5 replies sampled at T = 0.7. *Unanimous* = all 5 verdicts agree. *Overturn* = the 5-reply majority differs from the greedy verdict. *Region flicker* = a region present in some replies and absent in others. *Unreadable* = share of the 4,000 sampled replies with no parsable verdict. *Drift* = region centroid moves > 10% of the image diagonal.
- Caveat: the temperature is fixed, not the model's own default; Llama's own sampling defaults (top_p = 0.9) were pinned to the shared setting.

**M4. Efficiency**: *How long does one answer take?*
- Median seconds per call on one A40 (32B: two), warm-up discarded; p90 and peak memory recorded.
- Caveat: GLM's reasoning makes its latency not comparable on equal terms.

**M5. Robustness**: *Does the verdict survive a poor photograph?*
- Five perturbations, strengths approved before any run: Gaussian blur (σ = 1% of the long side), low light (−2 EV), central occlusion (a block of the image's own mean grey, 50% × 50% of the frame), contrast × 0.4, full desaturation (ITU-R 601-2 luma).
- *Survival* = verdict unchanged, per perturbation, **never pooled**. Also split by whether occlusion hides ≥ 10% of the annotated hazard, by baseline verdict (YES rows vs NO rows), and for PPE YES verdicts under desaturation (colour-shortcut test). *Region drift* among survivors.
- Caveat: a model that always says YES "survives" every perturbation on YES rows; survival must be read beside the YES share.

**M6. Completeness**: *Did the model give an explanation that holds up?*
- Per row: *no usable explanation* (no region), *supported* (region given and attention beats the area null), *weak* (region given, attention does not).
- Reported over all 3,882 rows, and as the **supported share of stated regions**, which does not depend on how often the model answers YES.
- Caveat: this is the attention-based redefinition. The original design used the token-removal flip, which is not reportable because its artefact floor was nine times its signal (finding F7, s2_3).

**M7. Correctness**: *Is the explanation true?*
- Scored on YES answers to hazard questions whose rule has an annotated box.
- **Correct = all three:** (a) reason similarity ≥ 0.60: cosine similarity of MiniLM sentence embeddings between the model's reason and the human reason; (b) hazard type matched: the model's reason is nearest, in the same embedding space, to the description of the rule that was asked; (c) IoU ≥ 0.30 between the stated box and any annotated box for that rule.
- *Right answer, wrong reason* = 1 − correct, on the same rows.
- For Molmo: *point in box* = the stated point lies inside any annotated box, compared with a fixed image-centre point on the same rows.
- Box-convention check: for every box model, the stated boxes were also read five other ways (other scales, (y, x) order, x y w h); the prompted reading must score best, so a low IoU cannot be a coordinate misread.
- Caveats: MiniLM is weaker than an expert judge (embedding model pinned, verified on the worked example: paraphrase 0.704, unrelated 0.340); IoU 0.30 is deliberately permissive because the model gives one box and the annotation may give several.

### 3.9 Reference-standard audits

**§5.5 audit (s2_6).** 100 images, stratified: 25 hazard and 25 compliant images in each annotation grade (rich/poor). For each applicable rule the auditor answered violation yes / no / can't tell, and judged whether each annotated box sits on its hazard. **The first reader was Claude (Opus 5.5, an AI model), working blind to the annotation; the study owner then reviewed the 40 hardest images (all disagreements and all "can't tell" cases) and their decision is final.** Owner and first reader agreed on 127 of 139 reviewed rule questions (91.4%); all 12 changes moved towards the annotation. Corpus figures reweight the draw to each grade's real prevalence.

**Rule_4 audit (s2_7).** The 7B models disagreed sharply on plant proximity (16-bit sensitivity 81% vs 4-bit 26%; 16-bit false alarms 31% on compliant images). 92 of the 323 rule_4 sample rows were drawn by cell (stratum × the two tiers' verdicts) and audited the same way: first reader blind, owner reviewed 40, changed 8.

**Graded-slope ruling.** A walkable graded slope with no drop is not a rule_2 or rule_3 violation; a sheer drop is. This follows the dataset's wording (an edge, or a steep retaining wall ≥ 3 m) and OSHA's "unprotected side or edge" trigger; no OSHA interpretation treats earth slopes as fall hazards.

### 3.10 Statistical treatment and reporting rules

- **Intervals.** Every proportion: 95% percentile bootstrap, 10,000 resamples.
- **Reporting floor.** A group with n < 30 is shown but marked and never used as a headline; values resting on fewer than 50 rows are marked †.
- **Paired comparisons.** All models answer the same pairs, so models are compared with an exact McNemar test on per-pair correctness, separately on hazard pairs (sensitivity) and compliant pairs (specificity), against the Qwen2.5-VL 7B reference; Bonferroni-corrected over 20 tests (significant at p < 0.0025).
- **Breakdowns.** Every metric per rule and, for correctness, per annotation grade. Metrics are never averaged into a single score; models are compared only on metrics they share.

**Pre-registered thresholds.**

| Threshold | Value | Fixed because |
|---|---|---|
| Reason similarity floor | 0.60 | standard paraphrase floor for MiniLM-class encoders |
| IoU floor | 0.30 | permissive: one model box vs possibly several annotated boxes |
| Parse-rate floor | 0.95 | below this the prompt, not the model, is being measured |
| Latency ceiling | 25 s per call | recalibrated from measured in-run latency |
| Stage 0 small-object gate | ≥ 80% GO; 50–80% limitation; < 50% stop | decided before Stage 0 ran |
| Sink threshold | > 10× uniform on content-free probes | fixed before any probe ran |
| Stage 8 strengths | blur σ 1% long side; −2 EV; 50% × 50% occlusion; contrast 0.4; greyscale | approved by the owner before any run |
| Stability | 5 reruns, T = 0.7, 800 rows | design |
| Reporting floor | n ≥ 30 | carried from Study 1 |

### 3.11 Corrections made during the study

Three measurement faults were found after results existed. Each was fixed behind a flag, validated on GPU, and rerun; the corrected value is the headline and the superseded value is kept, never overwritten.

| Fault | What was wrong | Fix and check | Effect |
|---|---|---|---|
| **Box coordinate frame** (s2_8) | Qwen2.5-VL gives boxes in the resized input image (1200 × 900 → 812 × 588); the harness read them as original pixels | rescale via the image grid (`XAI_REGION_FRAME=rescaled`); 40/40 replies identical in validation | 7B (4-bit) mean IoU 0.058 → 0.395; explanation correct 2.4% → 31.6% |
| **Token-removal positions** (s2_11) | removing tokens and generating from embeddings alone reset every image token to 1-D text positions (the whole image "moved"), and hid the prompt from the repetition penalty | keep original positions and prompt ids (`XAI_ABLATION_POSITIONS=preserved`); identity check passes on every tier | token floor 45.1% → 32.5% (7B 16-bit); flips 16.1% → 20.1% |
| **Attention sinks** (s2_11) | in 32B one fixed cell held 35.7% of attention mass regardless of content | probe on content-free images; sink-free score as a secondary analysis | 32B attention-beats-null 87.8% → 97.0%; rule_3 59.6% → 92.8% |

Smaller fixes: the attention grid now follows the model's own pre-resize (39 of 135 image sizes had been off by one block); Stage 6/8 guards judge each reply, not each row; Llama's Stage 6 sampling settings were pinned to the shared ones; Molmo's replies are decoded by its own tokenizer. Each is recorded in its chapter.

---

## 4. Results

All figures are percentages unless stated, over the 3,882-pair sample, from `results/scholar-a40-rf/report_<tier>.txt` (token-removal values for Qwen2.5-VL from `results/scholar-a40-pos/`) and `results/scholar-a40-rf/cross_model_tables.txt`. Main roster first; appendix tiers (Qwen2.5-VL 3B, 7B 4-bit, Qwen3.5 9B) in italics where shown.

### 4.1 Feasibility (Stage 0)

| Model | Small-object detection (n = 9) | Sens. (n = 20) | Spec. (n = 10) | Median s | Peak memory | Verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 89 | 90 | 50 | 2.0 | 17.7 GB | GO |
| Qwen2.5-VL 32B | 100 | 100 | 10 | 7.0 | 33.2 GB (GPU 0 of 2) | GO |
| Qwen3-VL 8B | 100 | 100 | 20 | 2.1 | 17.8 GB | GO |
| GLM-4.1V 9B | 89 | 90 | 70 | 14.6 | 20.8 GB | GO |
| Gemma 4 12B | 89 | 90 | 60 | 3.7 | 24.1 GB | GO |
| InternVL3.5 8B | 100 | 100 | 40 | 2.4 | 18.0 GB | GO |
| MiniCPM-V 4.5 | 100 | 100 | 30 | 2.0 | 19.6 GB | GO |
| LLaVA-OneVision 7B | 89 | 95 | 0 | 4.1 | 17.3 GB | GO |
| Molmo-7B-D | 100 | 95 | 0 | 3.4 | 17.6 GB | GO (2nd attempt) |
| LLaVA-1.5 13B | 56 | 70 | 70 | 0.3 | 27.5 GB | GO with limitation |
| Llama 3.2 Vision 11B | 78 | 90 | 40 | 3.3 | — | GO with limitation |
| *Qwen2.5-VL 3B* | *78* | *75* | *20* | *2.2* | — | *GO with limitation* |
| *Qwen3.5 9B* | *100* | *95* | *40* | *2.8* | *19.1 GB* | *GO* |
| Qwen2-VL 2B | **11** | 10 | 100 | 0.9 | 5.5 GB | **NO-GO** |

- Every model but one passed. Qwen2-VL 2B sees the image (a diagnostic run gave accurate free descriptions) but answers every rule question with the same "No worker is missing required PPE … NO". This is a genuine NO bias, not a pipeline fault. Run to the first 100 rows of Stage 2 to document it, it also failed the parse floor (85%) and was stopped.
- **Read small-object detection beside specificity.** Several models reach 100% small-object detection with 0–20% specificity: an always-YES model would score the same. Stage 0 already showed the YES bias that dominates §4.2.

### 4.2 Verdict accuracy (M0)

| Model | Sens. | Spec. | YES share | Parse | Balanced acc. | PPV at 12.8% |
|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 93.8 | 36.0 | 74.2 | 100.0 | 64.9 | 17.7 |
| Qwen2.5-VL 32B | 99.8 | 15.8 | 89.5 | 100.0 | 57.8 | 14.8 |
| Qwen3-VL 8B | 99.4 | 28.9 | 80.7 | 100.0 | 64.2 | 17.0 |
| GLM-4.1V 9B | 82.8 | **56.2** | 55.8 | 97.2 | **69.5** | **21.7** |
| Gemma 4 12B | 94.5 | 38.6 | 72.7 | 100.0 | 66.5 | 18.4 |
| InternVL3.5 8B | 99.7 | 24.6 | 83.7 | 100.0 | 62.2 | 16.2 |
| MiniCPM-V 4.5 | 99.9 | 22.0 | 85.4 | 100.0 | 61.0 | 15.8 |
| LLaVA-OneVision 7B | 98.6 | 6.2 | 95.0 | 99.4 | 52.4 | 13.3 |
| Molmo-7B-D | 99.3 | 0.9 | 99.2 | 100.0 | 50.1 | 12.8 |
| LLaVA-1.5 13B | 72.7 | 50.5 | 57.4 | 100.0 | 61.6 | 17.7 |
| Llama 3.2 Vision 11B | 86.1 | 23.2 | 80.0 | 99.5 | 54.6 | 14.1 |
| *Qwen2.5-VL 3B* | *86.7* | *12.3* | *85.5* | *98.1* | *49.5* | *12.6* |
| *Qwen2.5-VL 7B 4-bit* | *90.4* | *40.5* | *70.1* | *100.0* | *65.5* | *18.2* |
| *Qwen3.5 9B* | *98.2* | *35.2* | *76.2* | *100.0* | *66.7* | *18.1* |

n = 1,327 (sens.), 2,555 (spec.), 3,882 (YES share, parse). Interval half-widths about ±2 points (sens.) and ±2 (spec.). PPV at 12.8% is computed from sens./spec. with the formula in §3.3: an illustration of deployed precision, not a separate measurement.

[fig] **Figure 5.** Sensitivity against specificity per model, with the chance diagonal and iso-balanced-accuracy lines.

- **The YES bias is the rule.** Eleven of 14 models have specificity below 40%. Only GLM-4.1V (56.2) and LLaVA-1.5 (50.5) reach 50%. Molmo (0.9) and LLaVA-OneVision (6.2) say YES to nearly everything, so their verdicts cannot be read as detection.
- **What this means on a real site.** At the real hazard rate, even the best model's YES is a true hazard about one time in five (GLM, PPV 21.7%); for most models it is one in six to eight.
- **Bigger is not better at judging.** Qwen2.5-VL 32B finds nearly every hazard (99.8%) but alarms on 84% of safe questions; its balanced accuracy (57.8) is below the 7B's (64.9).
- **Paired tests** (exact McNemar vs Qwen2.5-VL 7B, Bonferroni p < 0.0025): every main model except Gemma 4 differs significantly from the reference on both strata. Most differences are trade-offs: models more sensitive than the reference (32B, Qwen3-VL, InternVL, MiniCPM, LLaVA-OV, Molmo) are less specific, and GLM and LLaVA-1.5 the reverse. Llama 3.2 Vision is worse on both. Gemma 4 is statistically indistinguishable from the reference on both (p = 0.48, 0.83).

**Sensitivity per rule.**

| Model | rule_1 PPE (n = 1,001) | rule_2 fall (84) | rule_3 edge (172) | rule_4 plant (70) |
|---|---|---|---|---|
| Qwen2.5-VL 7B | 93.7 | 96.4 | 98.3 | 81.4 |
| Qwen2.5-VL 32B | 99.8 | 100.0 | 100.0 | 98.6 |
| Qwen3-VL 8B | 99.3 | 100.0 | 99.4 | 100.0 |
| GLM-4.1V 9B | 81.9 | 90.5 | 98.3 | **48.6** |
| Gemma 4 12B | 93.6 | 95.2 | 99.4 | 94.3 |
| InternVL3.5 8B | 99.8 | 98.8 | 99.4 | 100.0 |
| MiniCPM-V 4.5 | 100.0 | 98.8 | 100.0 | 100.0 |
| LLaVA-OneVision 7B | 99.1 | 96.4 | 96.5 | 98.6 |
| Molmo-7B-D | 99.3 | 100.0 | 100.0 | 97.1 |
| LLaVA-1.5 13B | 74.5 | **28.6** | 100.0 | **32.9** |
| Llama 3.2 Vision 11B | 83.9 | 100.0 | 93.6 | 82.9 |
| *Qwen2.5-VL 7B 4-bit* | *92.9* | *97.6* | *98.8* | ***25.7*** |

- Plant proximity (rule_4) is where models differ most: from 26% (7B 4-bit) to 100%. It is also the rule with the fewest examples (70), so its intervals are ±10 points or more.
- **Quantisation hurts one rule.** The same 7B model finds 81% of rule_4 violations in 16-bit and 26% in 4-bit; the other rules move by under 1.5 points.
- **False alarms by rule** (7B 4-bit, all 8,735 compliant images): rule_3 93.2%, rule_1 57.5%, rule_2 35.4%, rule_4 8.5%. The model sees an unguarded edge in almost every site photo.

**Whole-corpus specificity (s2_2).** On the 7,457 compliant images outside the sample, the 7B model's specificity is 42.6% [41.5, 43.7] (4-bit) and 40.5% (16-bit). On the matched compliant stratum it is 45.1% (4-bit). The matched stratum stands for the whole compliant corpus to within 2.5 points, which supports the sampling design.

**Corrected by the audits (s2_6, s2_7).** About a third of the 16-bit 7B model's rule_4 "false alarms" on compliant images are real hazards the annotation missed. Its corrected rule_4 false-alarm rate is 20.3% [10.8, 28.6], not 31.2%, and its rule_4 specificity 58.1%, not 45.1%. The 4-bit model's rule_4 blindness is real (corrected sensitivity 26.4%). On the 106 audit questions, scoring against the adjudicated labels instead of the annotation moves the 16-bit model from 60.4% to 67.0% accuracy and the 4-bit from 64.2% to 63.2%: the annotation's omissions penalise the more sensitive model.

### 4.3 Is an explanation offered at all? (Stage 3)

| Model | No region on YES answers | Note |
|---|---|---|
| Qwen2.5-VL 7B / 32B / Qwen3-VL / GLM / Gemma / MiniCPM | 0.0–1.1 | near-universal compliance |
| InternVL3.5 8B | 1.3 | |
| LLaVA-OneVision 7B | **98.2** | box on under 2% of YES answers |
| LLaVA-1.5 13B | **100** | bare "Yes"/"No" on all 3,882 replies |
| Molmo-7B-D | — | gives a point instead (scored in §4.4) |
| Llama 3.2 Vision 11B | — | not asked for a region |
| *Qwen2.5-VL 3B* | *29.7* | *the small model often omits the box* |

Two of the 11 main models give no usable explanation under the shared prompt. Both are older LLaVA designs, including the dataset paper's own open baseline. A model that cannot say *where* cannot be audited by a supervisor, whatever its accuracy.

### 4.4 Correctness (M7): is the explanation true?

| Model | **Correct** | Reason sim. ≥ 0.60 | Hazard named | IoU ≥ 0.30 | Right answer, wrong reason | n | Correct, poor-info / rich-info |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 33.8 | 58.4 | 93.6 | 55.8 | 66.2 | 1,232 | 44.4 / 27.2 |
| Qwen2.5-VL 32B | **47.6** | 68.5 | 98.0 | 65.2 | 52.4 | 1,322 | 53.6 / 43.6 |
| Qwen3-VL 8B | 42.0 | 60.4 | 96.0 | 65.1 | 58.0 | 1,317 | 50.7 / 36.2 |
| GLM-4.1V 9B | 39.9 | 54.4 | 97.7 | **70.3** | 60.1 | 1,096 | 46.7 / 35.2 |
| Gemma 4 12B | 18.5 | **70.0** | 98.6 | 27.0 | 81.5 | 1,252 | 20.5 / 17.2 |
| InternVL3.5 8B | 8.3 | 52.7 | 96.6 | 12.9 | 91.7 | 1,320 | 9.3 / 7.6 |
| MiniCPM-V 4.5 | 9.4 | 62.2 | 97.1 | 14.8 | 90.6 | 1,324 | 13.4 / 6.7 |
| LLaVA-OneVision 7B | 17.4† | 45.7† | 100.0† | 32.6† | 82.6† | 46 | 15.8† / 18.5† |
| *Qwen2.5-VL 3B* | *24.7* | *53.3* | *81.0* | *48.5* | *75.3* | *651* | *30.5 / 20.9* |
| *Qwen2.5-VL 7B 4-bit* | *31.6* | *56.2* | *91.5* | *54.7* | *68.4* | *1,187* | *43.3 / 24.2* |
| *Qwen3.5 9B* | *41.7* | *59.9* | *96.3* | *65.1* | *58.3* | *1,301* | *51.1 / 35.4* |

Rows: YES answers to hazard questions whose rule has an annotated box. Interval half-widths about ±3 points.

[fig] **Figure 6.** Stacked decomposition per model: share failing on location only, on reason only, on both.

- **Even the best model is right for the right reason less than half the time.** 32B: 47.6%; the rest of the full-battery models 18–42%; the tiled box-only models under 10%.
- **Naming the hazard is nearly solved; locating it is not.** Hazard type is right in 94–99% of explanations for every main model (LLaVA-OV 100%, n = 46). The box is the binding constraint: Gemma 4 writes the most human-like reasons (70% similar) but its box overlaps on only 27%; InternVL and MiniCPM name the hazard 97% of the time and box it 13–15% of the time.
- **Low IoU is the models, not the harness.** For every box model the stated boxes were also read under five alternative conventions; the prompted reading scored best in every case (e.g. MiniCPM 14.8% vs ≤ 10.3% for any other reading; GLM 70.2% vs ≤ 13.1%). Gemma alone mixes orders: about 1 box in 9 is in (y, x) order.
- **Molmo points well, given that it always says YES.** On 1,316 scored YES answers its point lies inside the annotated box 54.9% of the time; a point fixed at the image centre scores 18.0% on the same rows. A quarter of its replies (1,061 of 3,882) point at exactly (50, 50); those hit 34.4%, its other points 58.9%. Point-in-box is an easier test than IoU ≥ 0.3 and is not ranked against it.
- **Explanations are judged more correct on "poor info" images than "rich info" ones, for every box model with enough rows** (e.g. 7B 44.4 vs 27.2; 32B 53.6 vs 43.6). The opposite of the expected direction. A likely cause is that poor-info annotations have shorter, more generic reasons and larger boxes that are easier to match **[to check: compare reason length and box area by grade]**.

### 4.5 Faithfulness (M1, M2, M6): does the model use the region it names?

**Causal test: masking the stated region.**

| Model | Flip, black-out | Floor, black-out (n) | Flip, tokens removed | Floor, tokens (n) | Beats floor? |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 27.9 | 33.8 (237) | 20.1 | 32.5 (237) | no |
| Qwen2.5-VL 32B | 15.7 | 32.8 (64) | 8.6 | 35.9 (64) | no |
| Qwen3-VL 8B | 20.7 | 29.3† (41) | 5.0 | 29.3† (41) | no |
| GLM-4.1V 9B | **37.2** [35.2, 39.3] | 22.7† [11.4, 36.4] (44) | 15.8 | 22.7† (44) | **black-out yes**; tokens no |
| Gemma 4 12B | 14.8 | 62.1† (29) | — | — | no |
| InternVL3.5 8B | 6.7 | 47.3 (55) | — | — | no |
| MiniCPM-V 4.5 | 4.0 | 27.2 (81) | — | — | no |
| LLaVA-OneVision 7B | 21.2 | 58.3† (12) | — | — | no |
| *Qwen2.5-VL 3B* | *14.4* | *55.3 (374)* | *12.4* | *44.4 (374)* | *no* |
| *Qwen2.5-VL 7B 4-bit* | *25.8* | *24.4 (397)* | *17.8* | *23.9 (397)* | *at floor* |
| *Qwen3.5 9B* | *35.9* | *14.3† (7)* | *10.6* | *42.9† (7)* | *floor too small* |

[fig] **Figure 7.** Flip rate vs artefact floor per model with intervals.

- **Only GLM-4.1V's verdict reacts to blacking out its region more than to the edit in general:** 37.2% vs a floor of 22.7%. The intervals do not overlap, but only just, and the floor rests on 44 rows. It is the strongest causal evidence of faithfulness in the study and is reported with that caveat.
- **Token removal never beats its floor**, in any model where it applies.
- **Per rule**, flips are highest for rule_4 (plant) and rule_2 (fall) and lowest for rule_3 (edge) in every full-battery model (e.g. GLM: rule_4 70.8, rule_2 50.7, rule_1 38.0, rule_3 26.0). Edge regions are large and diffuse; removing one part of a long edge may leave the rest visible.
- **The box-only models ignore their own boxes.** InternVL and MiniCPM flip 4–7% against floors of 27–47%: their verdict does not depend on the region they state.

**Attentional test: is attention on the stated region?**

| Model | Attention beats area null | Sink-free | Lift ≥ 2× | Supported share of stated regions | Supported over all rows |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 97.6 | 99.0 | 78.7 | 97.6 | 77.6 |
| Qwen2.5-VL 32B | 87.8 | **97.0** | 71.0 | 87.8 (sink-free 97.0) | 80.0 |
| Qwen3-VL 8B | 96.0 | 96.4 | 78.2 | 96.0 | 78.5 |
| GLM-4.1V 9B | 96.0 | · | 75.2 | 96.0 | 54.6 |
| Gemma 4 12B | **61.9** | · | 36.9 | 61.9 | 45.4 |
| *Qwen2.5-VL 3B* | *97.9* | *98.9* | *80.3* | *97.9* | *68.3* |
| *Qwen2.5-VL 7B 4-bit* | *97.2* | *98.7* | *77.5* | *97.2* | *75.7* |
| *Qwen3.5 9B* | *98.1* | *98.2* | *84.1* | *98.1* | *74.9* |

· = no sink probe run (optional for GLM and Gemma).

- **Models look where they say.** In four of five main full-battery models, attention on the stated region beats its area share on 88–98% of rows, and typically by 2× or more. Gemma 4 is the exception (62%; unprotected edges only 39%).
- **The 32B dip is an attention sink.** One fixed grid cell holds 35.7% of 32B's attention on any image, including blank ones. Removing sink cells lifts 32B from 87.8% to 97.0%, and its rule_3 figure from 59.6% to 92.8%. The pre-registered figure is the first; the sink-free one is a secondary analysis.
- **Completeness depends on YES share; the supported share of stated regions does not.** GLM's 54.6% "supported over all rows" is low only because it answers NO more often; of the regions it states, 96% are supported.

**Faithfulness × correctness.** The central cross-tabulation (§5.2) puts every scored explanation in one of four cells:

| Model | Correct + faithful | Incorrect + faithful | Correct + unfaithful | Incorrect + unfaithful | n |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | **18.3** | 11.9 | 15.5 | 54.3 | 1,232 |
| Qwen2.5-VL 32B | 9.2 | 2.6 | **38.4** | 49.8 | 1,322 |
| Qwen3-VL 8B | 13.5 | 5.7 | 28.5 | 52.3 | 1,317 |
| GLM-4.1V 9B | 16.1 | **18.1** | 23.8 | 42.1 | 1,096 |
| Gemma 4 12B | 5.1 | 6.3 | 13.4 | 75.2 | 1,252 |
| InternVL3.5 8B | 1.8 | 3.9 | 6.4 | **87.9** | 1,320 |
| MiniCPM-V 4.5 | 1.7 | 1.5 | 7.7 | **89.1** | 1,324 |
| LLaVA-OneVision 7B | 6.5† | 17.4† | 10.9† | 65.2† | 46 |
| *Qwen2.5-VL 3B* | *3.4* | *6.3* | *21.4* | *69.0* | *651* |
| *Qwen2.5-VL 7B 4-bit* | *17.1* | *12.0* | *14.5* | *56.4* | *1,187* |
| *Qwen3.5 9B* | *22.1* | *10.3* | *19.5* | *48.0* | *1,301* |

Faithful = blacking out the stated region flips the verdict. Because black-out flips rarely beat their floor (above), "faithful" here is an upper bound on causal faithfulness. With faithful = attention-supported instead, nearly every explanation is "faithful" (the two unfaithful cells together shrink to 0.2–8% for all Qwen and GLM tiers; Gemma 32%), which shows how much weaker the attentional criterion is.

### 4.6 Stability (M3)

| Model | Unanimous (5 reruns) | Unanimous, YES rows / NO rows | Majority overturns greedy | Region flicker | Unreadable replies |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 47.0 | 57.2 / 36.8 | 17.4 | 40.4 | 2.3 |
| Qwen2.5-VL 32B | 72.9 | 91.5 / 54.2 | 7.5 | 28.6 | 0.1 |
| Qwen3-VL 8B | **87.1** | 93.5 / 80.8 | **3.1** | 14.9 | 0.1 |
| GLM-4.1V 9B | 74.0 | 77.0 / 71.0 | 8.2 | 25.1 | 2.7 |
| Gemma 4 12B | 85.4 | 87.2 / 83.5 | 3.8 | **14.5** | 0.0 |
| InternVL3.5 8B | 74.0 | 88.8 / 59.2 | 5.9 | 24.9 | 0.0 |
| MiniCPM-V 4.5 | 82.1 | 91.2 / 73.0 | 4.3 | 23.5 | 0.0 |
| LLaVA-OneVision 7B | halted | — | — | — | 16.8 |
| Molmo-7B-D | 69.0 | 71.2 / 40.6 (n = 32) | 7.4 | — | 0.0 |
| LLaVA-1.5 13B | **10.5** | 6.5 / 14.5 | **27.3** | — | 3.2 |
| Llama 3.2 Vision 11B | 40.6 | 50.6 / 30.5 | **27.3** | — | 4.0 |
| *Qwen2.5-VL 3B* | *10.4* | *13.0 / 7.8* | *40.4* | *82.0* | *3.5* |
| *Qwen2.5-VL 7B 4-bit* | *51.9* | *54.2 / 49.6* | *17.9* | *38.0* | *0.7* |
| *Qwen3.5 9B* | *68.1* | *74.0 / 62.2* | *9.0* | *32.5* | *0.4* |

n = 800 rows (Molmo 432: it gave only 32 NO answers), 4,000 sampled replies.

- Stability ranges from **10% to 87%**. Newer and larger models are steadier (Qwen2.5-VL 3B 10% → 7B 47% → 32B 73%; Qwen3-VL 87%).
- **NO answers are less stable than YES answers** in almost every model: a NO is often a near miss that sampling tips to YES.
- **For LLaVA-1.5 and Llama, the greedy verdict is overturned by the 5-reply majority 27% of the time**: their headline accuracy rests on the decoding choice.
- **Regions flicker** (present in some replies, absent in others) on 15–40% of rows for the main box models. An unpredictable explanation is harder to trust than a consistently wrong one.
- LLaVA-OneVision's stability run was halted by its quality guard: 17% of sampled replies were unreadable (echoed template, off-task text; none truncated). The stop is the result.

### 4.7 Efficiency (M4)

| Model | Median s / call | p90 s | GPUs |
|---|---|---|---|
| LLaVA-1.5 13B | **0.30** | 0.30 | 1 (bare Yes/No replies) |
| Qwen2.5-VL 7B | 2.02 | 2.37 | 1 |
| MiniCPM-V 4.5 | 2.07 | 2.38 | 1 |
| Qwen3-VL 8B | 2.09 | 2.52 | 1 |
| InternVL3.5 8B | 2.46 | 2.83 | 1 |
| Molmo-7B-D | 3.46 | 3.77 | 1 |
| Llama 3.2 Vision 11B | 3.65 | 4.47 | 1 |
| Gemma 4 12B | 3.78 | 4.37 | 1 |
| LLaVA-OneVision 7B | 3.91 | 4.11 | 1 |
| Qwen2.5-VL 32B | 7.08 | 8.11 | 2 |
| GLM-4.1V 9B | **10.61** | **26.8** | 1 (reasons first; up to 56 s) |

- Most 7–12B models answer in 2–4 s on one A40, fast enough to check a camera frame every few seconds.
- The two strongest explainers are the most expensive: 32B needs two GPUs and 3.5× the time; GLM is 5× slower with a long tail (p90 27 s), and 2.5% of its replies ran out of the 1,024-token budget mid-reasoning.

### 4.8 Robustness (M5)

**Verdict survival per perturbation.**

| Model | Blur | Low light | Occlusion | Contrast | Greyscale | PPE YES survives greyscale |
|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 68.8 | 90.9 | 79.4 | 89.4 | 86.0 | 95.3 |
| Qwen2.5-VL 32B | 73.5 | 94.1 | 83.2 | 92.1 | 86.7 | 98.7 |
| Qwen3-VL 8B | 74.6 | 95.5 | 84.8 | 94.6 | 92.6 | 97.3 |
| GLM-4.1V 9B | 68.6 | 90.9 | 78.3 | 89.7 | 86.5 | 91.9 |
| Gemma 4 12B | 72.4 | 96.2 | 83.1 | 95.5 | 89.7 | 96.0 |
| InternVL3.5 8B | 67.6 | 94.5 | 81.6 | 92.2 | 88.2 | 97.8 |
| MiniCPM-V 4.5 | 68.3 | 95.6 | 83.2 | 93.4 | 91.9 | 99.1 |
| LLaVA-OneVision 7B | 81.1 | 97.6 | 96.0 | 96.9 | 95.3 | 99.3 |
| Molmo-7B-D | 96.1 | 97.4 | 95.1 | 97.4 | 96.4 | 100.0 |
| LLaVA-1.5 13B | 77.9 | 93.1 | 84.6 | 91.4 | 86.8 | 88.9 |
| Llama 3.2 Vision 11B | **62.6** | **85.4** | **67.9** | **84.5** | **79.0** | 89.5 |

n ≈ 1,600 rows per perturbation (Llama 1,556; Molmo 831, because it gave only 32 NO answers); PPE column n ≈ 285–350.

[fig] **Figure 8.** Heatmap, models × perturbations, with YES-row and NO-row survival side by side.

- **Blur is the hardest perturbation for every model** (63–78% survival, excluding the YES-biased Molmo and LLaVA-OV). Low light and contrast are mild (85–97%).
- **No colour shortcut for PPE.** If models detected missing hi-vis clothing by colour, removing colour would flip PPE YES verdicts. It does not: 89–100% survive greyscale in every main model.
- **Survival must be read through the YES bias.** Splitting by the baseline verdict (cross-model table 4): Molmo keeps 100% of YES verdicts under blur but 0% of its 32 NO verdicts (every one becomes YES); InternVL keeps 91% of YES but only 38% of NO. Damage pushes YES-biased models further towards YES. Molmo's and LLaVA-OV's high survival is a property of their bias, not of their vision.
- **Blur mostly removes evidence.** For most models, blur turns YES into NO (YES-row survival 47–58% for 7B, Qwen3-VL, Gemma, MiniCPM, Llama, Qwen3.5). That is arguably the right response when the hazard becomes invisible.
- **Occlusion of the hazard itself should change the answer.** When the central block hides ≥ 10% of the annotated hazard, survival drops (e.g. Qwen3-VL 81.8% vs 100% when < 10% is hidden; GLM 71.2 vs 88.7). Llama is the exception (67.5 vs 64.6): its verdicts change about as often whatever is covered.
- **Survival is not stability of the explanation.** Among verdicts that survive, the region moves by more than 10% of the image diagonal in 11–58% of cases depending on model and perturbation (e.g. GLM blur 40.9%, low light 11.7%). Blur and occlusion move regions most.

### 4.9 Scale, generation and precision (the Qwen ladder)

| | 3B | 7B | 32B | | 7B 4-bit | 7B fp32 | | Qwen3-VL 8B | Qwen3.5 9B |
|---|---|---|---|---|---|---|---|---|---|
| Sensitivity | 86.7 | 93.8 | 99.8 | | 90.4 | | | 99.4 | 98.2 |
| Specificity | 12.3 | 36.0 | 15.8 | | 40.5 | | | 28.9 | 35.2 |
| Explanation correct | 24.7 | 33.8 | 47.6 | | 31.6 | | | 42.0 | 41.7 |
| IoU ≥ 0.3 | 48.5 | 55.8 | 65.2 | | 54.7 | | | 65.1 | 65.1 |
| Unanimous (5 reruns) | 10.4 | 47.0 | 72.9 | | 51.9 | | | 87.1 | 68.1 |
| rule_4 sensitivity | 100.0 | 81.4 | 98.6 | | 25.7 | | | 100.0 | 100.0 |
| Verdict agreement with 7B bf16 | | — | | | | 99.0 | | | |

- **Scale** (3B → 7B → 32B) improves explanations (correct 25 → 34 → 48%) and stability (10 → 47 → 73%), but not judgement: specificity peaks at 7B.
- **Generation** (Qwen2.5-VL 7B → Qwen3-VL 8B, similar size) gives most of 32B's explanation quality (42%) and better stability (87%) at the 7B's cost.
- **Precision.** 4-bit changes explanation metrics by about 2 points but collapses rule_4 sensitivity (81 → 26%). float32 agrees with bfloat16 on 99.0% of verdicts, within run-to-run noise.

### 4.10 The reference standard (audits)

| Measure (§5.5 audit, adjudicated) | Value |
|---|---|
| Annotated violation not confirmed | 2.0% [0.0, 6.1] (1 of 49) |
| Unannotated violation the auditor sees | 6.4% [3.8, 9.4] (17 of 266; 9 of them rule_4) |
| "Can't tell" | 6.5% (22 of 337) |
| Images disagreeing with the annotation, reweighted to the corpus | **11.9% [5.2, 19.9]** |
| Annotated boxes on their hazard | 47 yes, 4 partly, 0 no (n = 51) |
| Hazard images with at least one unannotated violation | 11 of 50 |

| Rule_4 audit (adjudicated) | 4-bit, annotation → corrected | 16-bit, annotation → corrected |
|---|---|---|
| Sensitivity | 25.7 → 26.4 | 81.4 → 82.2 |
| Specificity | 80.6 → 84.1 | 45.1 → 58.1 |
| False alarm, compliant images | 6.4 → 4.6 | 31.2 → 20.3 |

- **Annotated violations are almost always real** (48 of 49; 18 of 18 for rule_4); **the errors are omissions.** About 80 real rule_4 violations sit among the 253 unannotated rule_4 sample rows, more than the 70 annotated in the whole dataset.
- **The AI first reader errs one way:** it over-calls rules that need 3-D judgement from a flat photo (excavator proximity foreshortened by the camera; graded slopes read as drops). Every owner correction moved towards the annotation.

### 4.11 Breakdowns by rule and annotation grade

- **By rule.** rule_4 separates models most on sensitivity (§4.2), and gives the highest flip rates (§4.5). rule_3 draws the most false alarms (93% for 7B 4-bit on all compliant images) and the lowest attention-on-region (32B 59.6% before sink removal; Gemma 39%).
- **By annotation grade.** Correctness is higher on poor-info images for every box model with enough rows (§4.4). **[TODO]** Same split for the faithfulness metrics and for verdict accuracy.

### 4.12 Headline summary table

The full table, every metric for all 14 tiers with symbols for not-applicable and small-n values, is `report/model_summary_table.pdf` (generated 2026-12-19). It is reproduced as Appendix C. **[fig]** Insert it here as Table 4.12.

---

## 5. Discussion

### 5.1 Answers to the research questions

**RQ1, correctness.** Explanations are correct in 8–48% of scored cases; the best (Qwen2.5-VL 32B) is under half. The failure is location, not content: models name the right hazard type 94–99% of the time, and their reasons reach the 0.60 similarity threshold in 53–70% of cases, but the stated box overlaps the annotated one (IoU ≥ 0.3) in only 13–70%. "Right answer, wrong reason" (a YES on a real hazard with an incorrect explanation) is 52–92% in every model.

**RQ2, faithfulness.** Two kinds of evidence disagree. *Attentionally*, models look where they say: attention favours the stated region on 88–98% of rows in four of five readable models. *Causally*, the verdict seldom depends on it: removing the region's pixels or tokens changes the verdict less often than the same edit changes a NO answer, in every main model except GLM-4.1V under black-out. The safest reading is that the stated region is *where the model looked*, not *what decided the answer*. GLM is the one model with evidence of both.

**RQ3, reliability.** Stability ranges from 10% to 87% unanimous; newer and larger models are steadier, and NO answers are less stable than YES. Robustness is fair for mild degradations (low light, contrast: 85–97%), poorer for blur and occlusion, and there is no sign of a colour shortcut for PPE. Apparent robustness in YES-biased models is an artefact of the bias.

**RQ4, model choice.** It matters a great deal, and no model wins on every metric. Paired tests separate every main model from the reference except Gemma 4. Scale improves explanations and stability but not judgement; a newer generation at the same size gets most of the benefit of scale; 4-bit quantisation is nearly free for explanation metrics but can wreck one rule (plant proximity). Tiled-image models (InternVL, MiniCPM, LLaVA-OV) are the weakest explainers: confident boxes that neither match the hazard nor matter to the verdict.

**RQ5, the reference.** The annotation is a good but incomplete reference: annotated violations are almost always real, and the errors are omissions, especially for plant proximity. About one image in eight disagrees with the annotation after audit. Correcting the reference raises the more sensitive models' scores, so annotation omissions systematically understate them.

### 5.2 Faithfulness × correctness: right for the right reason?

The four cells of §4.5 give each model a profile:

| Profile | Meaning | Where it dominates |
|---|---|---|
| **Correct + faithful** | right for the right reason | at most 16–22% of explanations (GLM, 7B, Qwen3.5) |
| **Incorrect + faithful** | the model really used a region, but the wrong one: confidently wrong, the most dangerous profile | GLM (18.1%), 7B (11.9%) |
| **Correct + unfaithful** | the right region is named but the verdict does not depend on it: decorative but accurate | 32B (38.4%), Qwen3-VL (28.5%) |
| **Incorrect + unfaithful** | wrong and unused | the majority in every model; 88–89% for InternVL and MiniCPM |

Two observations matter for deployment. First, **32B's high correctness is mostly "correct but unfaithful"**: it names the right place, but blacking that place out rarely changes its YES. That fits its YES bias (99.8% sensitivity, 15.8% specificity): a model that says YES regardless has little reason to change its answer when evidence is removed. Second, **GLM's profile is the most causal**: its verdicts depend on its regions more than any other model's, both when the region is right and when it is wrong. This is what a supervisor would want from an explainer, though 60% of GLM's explanations are still incorrect, more often on the wording of the reason (54% reach the similarity threshold) than on the box (70% overlap).

Because black-out flips rarely beat their floor, the "faithful" cells are upper bounds. **[?]** Option: recompute the cross-tab counting a flip as faithful only where the model's black-out rate beats its floor (i.e. GLM only), which would collapse every other model's faithful cells to "not shown".

### 5.3 Naming the hazard is not locating it

Every main model names the hazard type almost perfectly, and the reasons it writes are often close paraphrases of the human's. A reader of the reply alone would find most explanations convincing. The box shows otherwise. This is the plausibility–faithfulness gap in concrete form: the sentence is the most plausible part of an explanation and the least checkable. **The spatial signal is the one a supervisor can verify at a glance, and it is the one that fails.** Any deployment should show the box, not only the sentence, and treat a reply whose box is implausible as unexplained.

### 5.4 The YES bias colours every other metric

The reason-first prompt (chosen for measurability, §3.4) and the models' own tendencies produce a strong YES bias, and it propagates:
- **Robustness**: a model that always says YES survives every perturbation on YES rows; damage pushes biased models further towards YES (Molmo: 0% of NO verdicts survive blur).
- **Completeness**: the share of supported explanations over all rows rises with the YES share; the supported share of *stated* regions does not, and should be the reported figure.
- **Faithfulness**: a model that says YES regardless rarely flips when evidence is removed, which lowers its flip rate independently of how it uses regions.
- **Correctness**: it is computed only on YES answers, so a YES-biased model has more, and easier, rows.

The study's rule, never read sensitivity without specificity, generalises: **never read any metric of a model without its YES share.**

### 5.5 How far can the masking evidence be trusted?

- **Black-out** is out-of-distribution: it flips 23–62% of NO answers to YES, presumably because a black rectangle looks like a hole, a shadow or an opening. The floor exists to catch exactly this, and it is large.
- **Token removal** avoids pixel artefacts but changes the sequence the model sees. Its floor was inflated until token positions were preserved (§3.11), and remains 23–44%.
- Neither method beats its floor in most models. Either the stated region truly does not drive the verdict, or both tests are too blunt to show it. The pre-registered rule (claim faithfulness only above the floor) answers that ambiguity conservatively: **no claim of causal faithfulness except for GLM under black-out.**
- Attention gives a consistent but weaker signal, and needs sink correction for some models (32B). It cannot be read at all for tiled models.
- Methods for a sharper test: inpainting the region with plausible background, counterfactual insertion (adding a hazard to a safe image), and per-model floors on matched rows. See §5.10.

### 5.6 Design effects across models

- **Tiled images** (InternVL, MiniCPM, LLaVA-OV) produce the weakest explanations: low IoU, and verdicts that ignore the box. Tiling may break the link between a coordinate on the full image and what each tile encodes; this is a hypothesis, not tested here.
- **Thinking before answering** (GLM) brings the best balance of sensitivity and specificity, the best box overlap and the only causal faithfulness, at 5× the latency and with 2.5% of replies running out of budget.
- **Points vs boxes** (Molmo): a point is easier to state and to score, but Molmo's verdicts are uninformative, so its points describe *where a hazard would be* rather than *whether there is one*.
- **Cross-attention** (Llama) leaves no grid to read and no tokens to remove; such models can only be judged on verdicts, which here were also the least robust and among the least stable.
- **No separate encoder** (Gemma 4): the most human-like reasons in the roster but the worst-placed boxes among full-battery models, partly a coordinate-order slip.

### 5.7 Practical implications for site use

- **None of these models is ready to raise alarms unsupervised.** At real hazard rates most alarms would be false (PPV 13–22%).
- **As a triage aid**, high-sensitivity models with stable answers (Qwen3-VL: 99% sensitivity, 87% unanimous, 2 s) could pre-screen images for a human, if their false-alarm load is acceptable.
- **As an explainer**, GLM-4.1V is the most trustworthy profile (balanced verdicts, best boxes, faithful under black-out), if 10 s per answer is acceptable.
- **Show the box, check the box.** The sentence is persuasive and mostly on topic; the box is where errors are visible.
- **Run several times.** Disagreement among sampled replies is a cheap uncertainty signal; for LLaVA-1.5 and Llama the majority overturns the greedy answer in 27% of cases.
- **Beware plant proximity.** It is the rule with the fewest examples, the most model disagreement, the strongest quantisation effect, and the most annotation omissions.

### 5.8 Limitations

- **Reference quality.** The annotation omits real violations (§4.10); 47% of images are self-graded "poor info"; no inter-annotator agreement is published. The audits used an AI first reader with one human adjudicator (the study owner), not independent experts.
- **Rare rules.** rule_4 (70) and rule_2 (84) have wide intervals whatever the method.
- **One prompt, one format, one language.** Results may change with prompt wording, answer order, or format; the reason-first order deliberately trades specificity for measurability.
- **Greedy decoding** for all main metrics; vendor defaults (beam search, sampling) were not used.
- **Automatic correctness judge.** MiniLM similarity and embedding-based hazard matching are weaker than expert judgement; IoU ≥ 0.3 is permissive; one model box is compared with possibly several annotated boxes.
- **Faithfulness tests are blunt.** Black-out and token removal both have large artefact floors; attention is correlational; tiled and cross-attention models cannot be tested internally.
- **Deviations.** GLM's 1,024-token budget; LLaVA-1.5's padded square; Gemma's mixed coordinate order kept as error; sink-free scores are secondary.
- **Scope.** Zero-shot only, no fine-tuning; open models only, no closed APIs; 16-bit only for 13 of 14 models.
- **Images.** All from one dataset of Chinese construction sites; generalisation to other regions, camera set-ups or video is untested.

### 5.9 Checked against the falsification criteria stated in advance

Before any results, the architecture document listed outcomes that would falsify the premise that *question-answering models give explanations good enough to audit* (arch doc §10.4):

| Criterion (stated in advance) | Result | Verdict |
|---|---|---|
| Explanation correctness below ~0.4 for **every** model | 32B 47.6%, Qwen3-VL 42.0% above; all others below | **not met** (narrowly) |
| Token-removal flip rates near zero (explanations decorative) | 5–20%, not near zero, but never above their artefact floor | **ambiguous**; in spirit, met |
| Right-answer-wrong-reason rate above ~0.4 | 52–92% in **every** model | **met** |
| Greyscale collapses PPE detection everywhere | 89–100% of PPE YES verdicts survive | **not met** |

By the study's own standard, **the premise is falsified on the right-answer-wrong-reason criterion for every model**, and survives only narrowly on correctness for two models. As the architecture document said in advance: if any of these hold, that is the finding. The finding is that current open VLMs give explanations that are plausible, mostly on topic and attended to, but too often misplaced, and too seldom causally used, to be audited as they stand.

### 5.10 Future work

1. **Quantisation arms**: 8-bit, then 4-bit, for every roster model (paused by decision).
2. **Sharper faithfulness tests**: inpainting instead of black-out; counterfactual insertion (sufficiency); floors matched per rule and region size.
3. **Prompt sensitivity**: answer-first vs reason-first across models; asking for several regions; asking in each vendor's native grounding format.
4. **A stronger correctness judge**: expert review of a stratified sample, and agreement between it and the automatic score.
5. **Closed models** (GPT-4o, Gemini) on verdicts and boxes, if cost and data-sharing allow.
6. **Fine-tuning** a small model on the training split to see whether explanations become more faithful, not only more accurate.
7. **Paired comparisons on explanation metrics** (correctness, flips) across models, not only verdicts.
8. **The poor-info paradox** (§4.4): explain why explanations score higher on poorly annotated images.

---

## 6. Conclusion

Fourteen open vision–language models were asked the same safety questions about the same construction-site photographs, and every answer was scored on seven explainability metrics through one harness, with thresholds fixed in advance and three measurement faults corrected in the open. The models are good at sounding right: they name the right hazard almost every time, write reasons close to a human's, and look at the region they claim. They are poor at being checkably right: most say YES too readily, at most half their explanations put the box in the right place, and in all but one model the verdict does not depend on the region they cite. Against the study's own pre-stated criteria, explanations from current open VLMs are not yet good enough to audit unsupervised. GLM-4.1V comes closest, as a balanced judge whose verdicts react to its regions, while Qwen2.5-VL 32B and Qwen3-VL give the most correct boxes. The way forward is to show, check and test the box, not only the sentence.

---

## Appendices

- **A. Prompts and parser.** The four questions, the response format, the per-convention REGION lines (`src/xai_vlm/rules.py`), and the strict/lenient parser rules (`src/xai_vlm/parsing.py`).
- **B. Model adapters.** Per family: loader, chat template, coordinate conversion, attention read-out, token removal, known quirks (`src/xai_vlm/backends/families.py`; chapters s2_9–s2_13). Box-convention checks per model.
- **C. Full results.** `report/model_summary_table.pdf`; per-tier reports `results/scholar-a40-rf/report_<tier>.txt`; cross-model tables `results/scholar-a40-rf/cross_model_tables.txt` (`scripts/25_cross_model.py`).
- **D. Stage 0 sheets.** `results/scholar-a40-rf/stage0_feasibility_<tier>.csv` and job logs.
- **E. Audit protocol.** Draw, labelling page, first-reader answers committed before the reveal, owner review, adjudication scripts 12–19 (chapters s2_6, s2_7).
- **F. Reproducibility.** Commits, pinned model revisions (`requirements/models.lock`), environment freezes (`requirements/envA.freeze.txt`, `envB.freeze.txt`), sample SHA-256, job IDs (engineering log), data-file checksums.
- **G. Superseded results.** Pre-fix values for the coordinate frame (s2_8), token positions (s2_11) and the ablation-based completeness (s2_3), kept for comparison.
- **H. Engineering log.** `report/log/main.pdf`: 13 chapters, one per phase, each with goal, what was done, results, problems, standard vs non-standard choices, and implications.

