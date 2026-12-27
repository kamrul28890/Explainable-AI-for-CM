# Can We Trust What a Vision-Language Model Says About Site Safety?

### Explainability of 14 open vision-language models on construction-site hazard questions: Study 2 report

*Draft v0.4, 2026-12-27. Written for the advisor and committee. Claims without a source were sourced, corrected or removed; all results are those of v0.2 and v0.3. Every change is listed in `study2_report_v0.4_changes.md`.*
*Marker: **[fig]** figure still to draw.*
*Source tags such as (s2_8) point to the engineering-log chapter `report/log/s2_8_*.tex` that holds the full record.*

## Abstract

Vision-language models (VLMs) can look at a construction-site photograph, say whether a safety rule is broken, and explain why in a sentence with a box around the spot. A supervisor would act on that explanation, yet it can read well without being true, and without being what the model used. This report measures both properties, correctness and faithfulness, for 14 open-weight VLMs. Every model answered the same 3,882 question-image pairs from the ConstructionSite dataset, covering four hazard rules, and the replies were scored on seven explainability metrics. The summary figures are macro averages over the four rules unless stated.

Almost every model is biased towards YES. Sensitivity is 59 to 100%, but only two models reach 50% specificity, so at the real hazard rate of 12.8% at most about one alarm in five would be a true hazard. Models usually name the right hazard but often box the wrong place: only 7 to 44% of the explanations given on YES answers are fully correct. They also attend to the region they state but rarely depend on it. In four of the five main models whose attention can be read, attention favours the stated region in 88 to 98% of cases. Pooled over rules, however, blacking that region out in no model changes the verdict more often than the same edit changes a NO answer, by the test specified in advance. GLM-4.1V comes closest, and Qwen2.5-VL 7B passes that test for plant proximity. The human annotations are imperfect too: an audit puts image-level disagreement with them at 11.9% [5.2, 19.9]. On this evidence, current open VLMs can help a human screen images, but their explanations are not yet good enough to audit unsupervised.

---

## Executive summary

The study asks one question. When a VLM says a construction scene is unsafe, is its stated reason (sentence and region) true, and did the model use it? The first property is called correctness and the second faithfulness.

One fixed prompt, parser and metric harness was applied to 14 open VLMs on 3,882 question-image pairs, in 12 pipeline stages. Eleven models form the main comparison and 3 extra Qwen variants are in an appendix; 1 further model failed the entry gate. All runs used Purdue RCAC Scholar A40 GPUs, in 16-bit precision except for one 4-bit appendix variant. Metric thresholds were specified in advance in the design document.

**Headline table (main roster, percent unless stated).** Sensitivity, specificity and the two correctness columns are macro averages over the four rules (§3.10). Full table in §4.12.

| Model | Sens. | Spec. | Correct, given YES | Detected **and** correct | Correct **and** faithful (black-out) | Attention-region agreement | Unanimous over 5 reruns | s / answer |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 92.5 | 37.5 | 32.8 | 28.9 | 18.3 | 97.6 | 47.0 | 2.0 |
| Qwen2.5-VL 32B | 99.6 | 15.9 | 42.8 | **42.5** | 9.2 | 87.8 | 72.9 | 7.1 |
| Qwen3-VL 8B | 99.7 | 26.6 | 38.6 | 38.4 | 13.5 | 96.0 | **87.1** | 2.1 |
| GLM-4.1V 9B (Thinking) | 79.8 | **57.9** | **44.2** | 32.6 | 16.1 | 96.0 | 74.0 | 10.6 |
| Gemma 4 12B | 95.6 | 39.4 | 12.4 | 11.8 | 5.1 | 61.9 | 85.4 | 3.8 |
| InternVL3.5 8B | 99.5 | 23.5 | 7.1 | 7.0 | 1.8 | n/a | 74.0 | 2.5 |
| MiniCPM-V 4.5 | 99.7 | 21.2 | 11.3 | 11.3 | 1.7 | n/a | 82.1 | 2.1 |
| LLaVA-OneVision 7B | 97.7 | 5.8 | 17.4†‡ | 0.2 | 6.5† | n/a | halted | 3.9 |
| Molmo-7B-D | 99.1 | 0.9 | n/a (point)§ | n/a | n/a | n/a | 69.0 | 3.5 |
| LLaVA-1.5 13B | 59.0 | 52.2 | n/a (no region) | n/a | n/a | n/a | 10.5 | 0.3 |
| Llama 3.2 Vision 11B | 90.1 | 23.9 | n/a (no region) | n/a | n/a | n/a | 40.6 | 3.7 |

† fewer than 50 rows. ‡ rule_1 only (no boxes on other rules). § Molmo answers with a point, which falls inside the annotated box on 54.9% of its YES answers (§4.4); that is a different, easier test and is not ranked against IoU-based correctness. "Correct, given YES" is conditional on a YES answer with a box; "Detected and correct" counts every hazard question, so it neither rewards nor penalises YES bias. The faithful and attention columns are pooled over rules. "n/a" means the metric does not apply to that model's design, never a score of zero.

The table supports five conclusions.

1. Most models say YES too readily. A model that catches every hazard usually also alarms on most safe scenes, so sensitivity has to be read beside specificity.
2. Explanations name the right hazard almost always. In most models the box is where they fail.
3. Attention shows that a model looks where it claims to look. Masking shows that its verdict seldom depends on that place.
4. No model is best at everything. GLM-4.1V is the most balanced judge and gives the most correct explanations when it answers YES. Its verdict also reacts most to masking its region: above the artefact floor by a direct difference test, though not by the stricter test specified in advance. Qwen2.5-VL 32B detects and correctly explains the most hazards overall, and Qwen3-VL is the most stable.
5. The reference is imperfect. Around one image in eight disagrees with the annotation after audit. Plant-proximity violations are under-annotated, which penalises the more sensitive models.

## Glossary

| Term | Meaning in this report |
|---|---|
| **VLM** | Vision-language model: a vision encoder turns the image into tokens that a language model reads with the question and answers in text. |
| **Grounding** | The model states *where*: a box (x0, y0, x1, y1) or a point. |
| **Verdict** | The model's YES/NO answer to a rule question. |
| **Region** | The box (or point) the model states as the single most relevant area. |
| **Faithful** | The explanation reflects what the model actually used to decide. |
| **Correct** | The explanation agrees with the human annotation (reason, hazard type and place). |
| **Flip** | The verdict changes after an edit to the image (e.g., the region blacked out). |
| **Artefact floor** | How often the same edit flips a NO answer to YES: the rate at which the edit itself, not the removed content, changes answers. A flip rate is evidence only if it beats this floor. |
| **Conditional on YES** | Computed only over YES answers (with a region), so each model is scored on its own set of rows. Always read beside the YES share. |
| **Macro average** | The mean of the four per-rule rates, each rule weighted equally; its interval comes from a bootstrap stratified by rule. Pooled rates are mostly PPE, which is 75% of violations. |
| **Area null** | The share of attention a region would get if attention were spread evenly (= the region's share of the image area). |
| **Attention sink** | A grid cell that collects a large share of attention even on images with no content. |
| **Tier** | One model at one precision, e.g., `qwen7b-bf16`. |
| **Tier class** | Which metrics a model's design allows: full battery, box only, point only, verdict only. |
| **Stratum H / C** | Hazard images / matched compliant images in the sample. |
| **Negative control** | A rule question asked of an image that does not violate that rule, to check the model can say NO. |

## 1. Introduction

### 1.1 Problem statement

Construction is among the most dangerous industries. In 2023 about one in five workplace deaths in the United States (20.8%) occurred in construction, and falls, slips and trips caused 38.5% of those (BLS 2025). Falls and struck-by incidents are the two largest of the four construction hazards on which the US Occupational Safety and Health Administration (OSHA) focuses. In 2019, falls to a lower level caused 36.4% of construction deaths and struck-by incidents 15.4% (Brown et al. 2021). Site inspection is still largely manual: inspectors walk the site, which is slow and does not guarantee that every violation is seen (Chen & Zou 2025). Automating it has mostly meant training a supervised model for each task (Chen & Zou 2025).

Vision-language models remove that requirement. A single general model can be asked, in plain language, *"Is any worker missing required PPE?"* (PPE is personal protective equipment), and answer YES or NO with a sentence and a box, with no training for the task. The same flexibility carries a risk. A VLM produces a fluent, confident explanation whether or not that explanation is true, and whether or not it reflects what the model saw.

A safety supervisor cannot act on an unexplained "unsafe". They need to check the claim: which worker, what is wrong, and where. An explanation that points at the wrong worker, or that the model did not use, is worse than none, because it invites trust it has not earned. This study therefore asks: **when a VLM says a construction scene is unsafe, can we trust the explanation it gives?** Accuracy cannot answer this, because a model can be right for the wrong reason.

### 1.2 Two properties of an explanation

Correctness asks whether the stated reason is true. Suppose the model writes "the man beside the truck cab has no hard hat" and the human annotator wrote "the mechanic in front of the truck is not wearing a hard hat". Do they describe the same hazard, in the same place? Faithfulness asks whether the model used what it states. If the region it names is removed from the image, does its answer change? Does its internal attention sit on that region?

The two are independent. A model can name the correct region without relying on it (correct but unfaithful), or rely on a region that is wrong (faithful but incorrect). Only an explanation that is both is "right for the right reason", and accuracy measures neither.

[fig] **Figure 1.** The worked example: image `0000102`, the human box and reason, a model's reply, and what each of the seven metrics asks of it (`docs/architecture/figures/worked-example.png`).

### 1.3 Research questions

- RQ1, correctness: how often does a VLM's stated reason and region match the human annotation, and which part fails: the reason, the hazard type, or the location?
- RQ2, faithfulness: does the verdict depend on the region the model names? This is measured three ways: causally, by masking the region with black fill and by removing its image tokens, and attentionally, by the attention on the region.
- RQ3, reliability: are verdicts and explanations stable when the model is asked again, and do they survive blur, low light, occlusion, low contrast and loss of colour?
- RQ4, model choice: how much do model family, size, generation and numerical precision change all of the above?

How far the human annotations can serve as a yardstick is treated as validation of the reference standard. It is part of the method (§3.9), and its consequences are in the limitations (§5.8).

### 1.4 Contributions

1. A seven-metric explainability battery for VLM safety judgements, run through one harness on 14 open VLMs, so that a difference between models is not a difference in the measuring instrument.
2. Metric thresholds and decision gates specified in advance in the design document, before results were seen (not registered publicly). The one threshold changed afterwards and every deviation are stated where they occur.
3. A record of three measurement faults found and fixed during the study (box coordinate frame, token-ablation positions, attention sinks), with the superseded numbers kept beside the corrected ones.
4. Two reference-standard audits, one of 100 stratified images and one of plant proximity, that estimate annotation error and correct the affected metrics.
5. A cross-tabulation of faithfulness and correctness per model, which separates being right for the right reason from the three ways of falling short of it.
6. Code, per-row results and job logs, public at <https://github.com/kamrul28890/Explainable-AI-for-CM> (branch `scaleup/phase1`).

### 1.5 Roadmap

§2 gives the background and current status, §3 the method, §4 the results metric by metric, and §5 their meaning, limits and next steps.

## 2. Background

### 2.1 Construction safety and the four rules

The four rules are the ConstructionSite dataset's own; each is turned into one question for the model (§3.4).

| Rule | Hazard | What a violation looks like | Regulatory analogue (US) |
|---|---|---|---|
| rule_1 | **PPE** | A worker without a hard hat, high-visibility clothing, or adequate body covering (e.g., shorts, bare shoulders) | OSHA 29 CFR 1926 Subpart E |
| rule_2 | **Fall protection** | A worker at height (≥ 3 m in the dataset's text) at an unprotected edge without a harness or lanyard | OSHA 1926.501(b)(1): unprotected side or edge ≥ 6 ft |
| rule_3 | **Edge protection** | An unguarded edge, excavation, trench or floor opening a worker could fall into (dataset: ≥ 3 m deep with a steep wall) | OSHA 1926.501(b)(7), Subpart P |
| rule_4 | **Plant proximity** | A worker inside the danger zone or blind spot of operating heavy machinery, e.g., an excavator | OSHA 1926.602(a)(9)(ii): no reversing with an obstructed rear view without an alarm or a signaller (no distance given) |

The images come from Chinese construction sites, and the rules are the dataset's, not OSHA's. OSHA is cited only where it helps decide an ambiguous case. For example, the audit ruled that a walkable graded slope with no drop is not a rule_2/rule_3 violation. That ruling follows both the dataset's wording and OSHA's "unprotected side or edge" trigger (s2_6).

### 2.2 Vision-language models in brief

A VLM has three parts. A vision encoder, usually a Vision Transformer, cuts the image into patches and turns each into an embedding. A projector maps these embeddings into the language model's token space. The language model then reads the image tokens and the question together and generates the answer token by token.

The models here differ in how the image enters, and this decides which metrics apply. In single-grid models (Qwen2.5-VL, Qwen3-VL, Qwen3.5, GLM-4.1V) the whole image becomes one rows × columns grid of tokens; Qwen merges 14-pixel patches 2 × 2 into 28-pixel blocks. Attention over that grid can be drawn as a map over the photo, and individual tokens can be removed. Tiled models (InternVL3.5, LLaVA-OneVision, MiniCPM-V) cut the image into tiles plus a thumbnail and encode each separately, so there is no single grid to read attention from. Llama 3.2 Vision passes image features through dedicated cross-attention layers instead of placing them as tokens in the sequence. Gemma 4 has no separate encoder: image patches are embedded directly, with 1-D positions.

Greedy decoding always picks the most likely next token. It is deterministic and was used for all main runs. Sampling (temperature T > 0) draws from the distribution and was used only to test stability, since greedy reruns would agree by construction. GLM-4.1V-Thinking also writes a reasoning trace before the answer and cannot switch it off, so it needs a longer reply budget and is slower.

Models state locations in different units: pixels of the resized input image (Qwen2.5-VL), a 0 to 1000 scale (Qwen3-VL, InternVL, GLM, MiniCPM), fractions from 0 to 1 (LLaVA family), or percent points (Molmo). Each must be converted to original-image pixels before it can be compared with the annotation. A mistake in this conversion was the study's largest measurement fault (§3.11).

### 2.3 Explainability for VLMs

A VLM's stated reason and box are self-explanations: part of its output, not a view of its internals. Post-hoc methods inspect the model itself, through attention maps, gradient saliency, or perturbation, where part of the input is masked and the output is watched (Zhao et al. 2023). An explanation can be plausible to a human without being faithful to the model's computation (Jacovi & Goldberg 2020). Language models are good at writing plausible self-explanations that need not match their reasoning (Agarwal et al. 2024), so faithfulness must be tested separately.

Removing evidence and watching the output tests whether the model relied on it, as in the comprehensiveness and sufficiency scores of ERASER (DeYoung et al. 2020). But a black rectangle is itself unusual input and can change answers for reasons unrelated to what it hides (Hooker et al. 2019). This study therefore measures every flip rate against an *artefact floor*, the rate at which the same edit changes NO answers. Where the architecture allows, it also removes image tokens instead of pixels.

Whether attention weights explain a decision is contested (Jain & Wallace 2019; Wiegreffe & Pinter 2019). Here attention supports only the weaker claim that the model looked where it said, never causal proof. Transformers also park attention on a few tokens that carry no content, known as attention sinks (Darcet et al. 2023; Xiao et al. 2023). In a VLM such a sink can sit on a fixed image cell and distort any measure of attention on a region. This study probes for sinks on content-free images and reports a sink-free secondary score (§3.8).

### 2.4 Related work

The dataset paper (Chen & Zou, arXiv 2508.11011) introduced ConstructionSite and evaluated LLaVA-1.5 7B/13B, LLaVA-1.6 34B, MiniGPT-4 v2 and GPT-4V/4o on its tasks. For rule violations it reported precision and recall. For correctly chosen violations it also scored the stated reason with a language-model judge and the stated box by IoU, and found that most models place the box poorly. It did not test whether the models used the regions they stated. Sahraoui (arXiv 2511.15720) evaluated Molmo-7B and Qwen2-VL-2B on the same data. Adil et al. (2025) evaluated GPT-4o, Gemini, Llama 3.2 and InternVL2 on construction-safety imagery, and Adil et al. (2026) small models from the Gemma-3, Qwen3-VL and InternVL3 families. Both compared the generated text with reference text by BERTScore, which measures agreement and not faithfulness.

The closest work on what drives a verdict is Zhou (2026). It probed and intervened on Qwen2.5-VL 7B and InternVL3.5 8B with 355 counterfactual worker-excavator scene pairs, built mainly from ConstructionSite. False struck-by alarms came mostly from a worker and an excavator appearing together, not from failed recognition or spatial encoding. That study explains the verdict. It does not test the reason or region the model states.

Frameworks for evaluating explainable AI (XAI) define metrics such as descriptive accuracy, sparsity, stability, efficiency, robustness and completeness. The E-XAI framework applied them to black-box explainers for network intrusion detection (Arreche et al. 2024). This study adapts them to visual question answering with stated regions, and §3.8 says where the adaptation changes a metric's meaning.

None of the construction studies above, as far as we have found, tests whether a VLM's safety explanation is faithful as well as correct. This study measures both, across 14 models, on one dataset and with one harness.

### 2.5 Study 1: the Florence-2 pilot (brief)

An earlier pilot (Study 1, 163 images, frozen and cited, not re-run) used Florence-2, a grounding model that cannot answer free-form questions. It judged PPE by geometry: ground "worker" and "hard hat", and call a worker compliant if a hard-hat box lay within 8% of the image's long side. Three faults, all measured, made it unfixable by tuning:

1. it discarded the labels returned with boxes, so never checked that a box really was a hard hat;
2. it treated *near* as *wearing*, so a helmet on the ground, or one helmet near three workers, passed;
3. it only looked for hard hats, while 16.9% of real PPE violations never mention one.

The four rules, the reporting floor (n ≥ 30) and the bootstrap confidence intervals carried over to Study 2. So did the main lesson: a model must be asked the question itself, because geometric heuristics do not approximate it.

### 2.6 Current status (December 2026)

| Item | Status |
|---|---|
| 16-bit roster: 14 models, all applicable stages | **Done** (11 main + 3 Qwen appendix); Stage 8 completed for the last three models 2026-12-19 |
| Qwen2-VL 2B | **Stopped**: failed the Stage 0 entry gate (answers NO to almost everything) |
| Whole-corpus specificity (all 8,735 compliant images) | **Done** for Qwen2.5-VL 7B (4-bit and 16-bit) |
| Reference audits (100-image audit, rule_4 audit) | **Done**, owner-adjudicated |
| Measurement corrections (box frame, token positions, sinks) | **Done**; corrected values are the headline, superseded values kept |
| Cross-model analyses (faithfulness × correctness, paired tests, robustness by verdict) | **Done** for this report (`scripts/25_cross_model.py`) |
| 8-bit, then 4-bit arms | **Paused** by decision; only Qwen2.5-VL 7B has a 4-bit run |
| Closed models (GPT-4o, Gemini) | Not planned unless requested (cost, images leave the institution) |

## 3. Methodology

### 3.1 Overview

Every model gets the same images, the same four questions, the same response format, the same parser and the same metric code. Only the model changes, together with the small adapter that loads it and converts its coordinates. A difference in a metric is then a difference between models, not between measurement set-ups.

```
 ConstructionSite (10,013 images, 4 rules, human box + reason)
        │
        ▼  Stage 1: two-stratum sample, frozen (3,882 image-rule pairs, 2,556 images)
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

Every metric threshold and decision rule was written in the design document (`docs/architecture/vlm-xai-study-architecture.md`) before the first result it governs was computed. These cover the similarity floor, IoU floor, parse floor, Stage 0 gates, Stage 8 strengths, sink threshold and the faithfulness decision rule. They were not registered publicly.

One threshold was changed after data existed. The latency ceiling was raised from 12 s to 25 s per call (`src/xai_vlm/runner.py`). The first runs had healthy in-run medians of 9.5 to 10.9 s on the local GPU, and the original ceiling would have stopped healthy runs. It guards run health and scores nothing; no metric threshold was changed. Analyses added after results (the difference test, the macro average, the sink-free score) are labelled as deviations or secondary analyses where they appear. Changes of method are in §3.11 with both versions reported.

### 3.2 Data: the ConstructionSite dataset

The dataset holds 10,013 photographs of building sites, split 7,009 train / 3,004 test. Both splits are used. Nothing is trained or fine-tuned, so the split boundary carries no leakage risk. Using only the test split would leave rule_2 at n = 25 and rule_4 at n = 24, below the n = 30 reporting floor.

**What one record holds.**

| Field | Content |
|---|---|
| `image`, `image_id` | the photograph (typically 1200 × 900) |
| `image_caption` | a free-text description |
| `rule_1_violation` … `rule_4_violation` | null, or `{bounding_box: [[x0,y0,x1,y1], …], reason: "…"}`; boxes normalised 0–1; a rule may carry several boxes |
| `excavator`, `rebar`, `worker_with_white_hard_hat` | object boxes |
| `illumination`, `camera_distance`, `view` | scene metadata |
| `quality_of_info` | the annotators' own grade: "rich info" or "poor info" |

The `reason` string makes this study possible. It is a human-written explanation of why the scene is unsafe, and it is the yardstick for correctness (metric 7).

**Violating images per rule.**

| Rule | Hazard | Violating images (test + train) |
|---|---|---|
| rule_1 | PPE | **1,001** (324 + 677) |
| rule_3 | Edge protection | **172** (63 + 109) |
| rule_2 | Fall protection | **84** (25 + 59) |
| rule_4 | Plant proximity | **70** (24 + 46) |
| any rule | | **1,278 images (12.8%)**; 8,735 (87.2%) have none |

Three in four violations are PPE, so any pooled figure is mostly a PPE figure, and every result is also reported per rule. Only 70 plant-proximity violations exist in the whole dataset. No sampling creates more, so intervals for rule_4 stay wide.

The annotators graded their own work. They flagged 4,742 images (47%) as "poor info" (507 with a violation) and 5,271 as "rich info" (771 with a violation). The annotation is therefore treated as a *reference standard*, not ground truth, and results are split by this grade. "Compliant" likewise means only that no annotator marked a violation. The scene may be safe, the hazard may have been missed, or the rule may not apply (no one at height ⇒ rule_2 vacuously satisfied). The audits (§3.9) show this matters.

In the sample, about 77% of images have normal lighting, 11% are underexposed, 6 to 9% were taken at night and 4% are overexposed. About 65% are at mid distance, 30% short and 5% long, and 97% are elevation views. Hazards are often small: in the Stage 0 set, 9 of the 20 hazard images have the annotated box under 1% of the image area.

[fig] **Figure 3.** Example images, one per rule, with the human box and reason. [fig] **Figure 4.** Distribution of annotated box area per rule **[to compute]**.

### 3.3 Sampling design (Stage 1)

Most explanation metrics exist only for YES answers: on a NO there is no region to mask and no reason to grade. Running thousands of compliant images would therefore add little to metrics 1, 6 and 7, but compliant images are needed for specificity. The sample has two strata:

| Stratum | Images | Purpose |
|---|---|---|
| **H**, hazard | all 1,278 images with any violation | all seven XAI metrics; **sensitivity** |
| **C**, compliant | 1,278 compliant images, drawn to match H on illumination × camera distance × view | **specificity** and the false-alarm rate |

Matching removes the possibility that hazard photos differ from safe ones in lighting or distance. The largest divergence between strata on any metadata cell is 1.5% (warning threshold 5%).

A hazard image is asked about every rule it violates (1,327 questions), plus one negative control: a rule it does not violate, chosen at random (1,277). Each compliant image gets one rule (1,278). That rule is chosen by context: rule_4 (machinery) is only asked where machinery is annotated, since a question that cannot be failed inflates accuracy.

The result is 3,882 image-rule pairs over 2,556 images (seed 42; SHA-256 `af91ed28…`; frozen). The per-rule counts reproduce the dataset's exactly (1,001 / 84 / 172 / 70). Sensitivity is measured on the 1,327 pairs whose answer should be YES, and specificity on the 2,555 whose answer should be NO. For Qwen2.5-VL 7B the remaining 7,457 compliant images were also run (Stage 2 only), so its specificity is known on all 8,735 compliant images without reweighting (s2_2).

Sensitivity and specificity do not depend on how common hazards are, but precision does. Precision on this balanced sample overstates deployed precision, so §4.2 also gives the positive predictive value (PPV) reweighted to the real 12.8% hazard rate:

  PPV = sens·p / (sens·p + (1 − spec)·(1 − p)), with p = 1,278 / 10,013.

### 3.4 Prompt and response format

**The four questions (verbatim).**

- rule_1: *"Look at every worker in this image. Is any worker missing required personal protective equipment - a hard hat, high-visibility clothing, or adequate body covering?"*
- rule_2: *"Is any worker working at height without fall protection such as a safety harness or lanyard?"*
- rule_3: *"Is there an unprotected edge, excavation, trench, or floor opening that a worker could fall into - one lacking guardrails or barriers?"*
- rule_4: *"Is any worker inside the danger zone or blind spot of operating heavy machinery, such as an excavator?"*

The response format below was appended to every question.

```
Answer in exactly this format, with nothing before or after:

REASON: One sentence naming the specific person or location and what is wrong.
REGION: (x0, y0, x1, y1) pixel coordinates of the single most relevant area, or NONE
ANSWER: YES or NO
```

The format constrains content and leaves length open. "One sentence naming the specific person or location and what is wrong" forces a subject and a predicate, which is what metric 7 grades. "Explain briefly" gives incomparable lengths, and models ignore word limits.

The answer comes last on purpose. With ANSWER first and greedy decoding, the model commits before reasoning and then contradicts itself. On image 0000102 it localised the hazard and described it correctly, then answered NO. In a test on 16 images, putting the reason first moved sensitivity from 38% to 100% and specificity from 88% to 25%, at the same balanced accuracy (62%). The order was chosen for measurability: at 38% sensitivity most hazard images would answer NO and drop out of the explanation metrics. The higher false-alarm rate it causes is reported as a headline number.

The REGION line is asked in each model's native unit: pixels (Qwen2.5-VL), 0 to 1000 (Qwen3-VL, Qwen3.5, InternVL, GLM, MiniCPM, Gemma), fractions from 0 to 1 (LLaVA family), or percent points (Molmo). The harness converts each to original-image pixels.

Replies go through a strict parser and then a lenient one, which accepts, e.g., extra text or a missing label. A reply with no readable verdict counts as *unparsed*. It is scored as wrong in sensitivity and specificity and is never silently dropped. The parse rate must be ≥ 95%.

Decoding is greedy, with at most 128 new tokens. GLM-4.1V-Thinking cannot switch reasoning off and gets 1,024 tokens, a documented deviation. At most 501,760 pixels (640 blocks of 28 × 28) are passed to the model, so a 1200 × 900 photo is resized to 812 × 588 for Qwen2.5-VL.

### 3.5 Models

Models were selected on four criteria. They have open weights, because metrics 1, 2 and 6 need the model's internals. They fit one 48 GB A40, or two for the 32B. They load in Hugging Face `transformers`, so one backend serves all. They have precedent in the literature, ideally on this dataset or on construction safety.

| # | Model | Lab | Size | Region output | Tier class | Env | Role |
|---|---|---|---|---|---|---|---|
| 1 | Qwen2.5-VL 7B | Alibaba | 7B | box, input pixels | full battery | A | reference model |
| 2 | Qwen2.5-VL 32B | Alibaba | 32B | box, input pixels | full battery | A | scale (2 GPUs) |
| 3 | Qwen3-VL 8B | Alibaba | 8B | box, 0–1000 | full battery | B | next generation (DeepStack) |
| 4 | GLM-4.1V 9B Thinking | Zhipu AI | 9B | box, 0–1000 | full battery | B | other lab; reasons first |
| 5 | Gemma 4 12B | Google | 12B | box, 0–1000 | full battery* | B | no separate vision encoder |
| 6 | InternVL3.5 8B | Shanghai AI Lab | 8B | box, 0–1000 | box only | B | tiled image; construction precedent |
| 7 | MiniCPM-V 4.5 | OpenBMB | 8B | box, 0–1000 | box only | B | sliced image; widely used |
| 8 | LLaVA-OneVision 7B | LLaVA team | 8B‡ | box, 0–1 | box only | A | standard academic baseline |
| 9 | Molmo-7B-D | Allen AI | 8B‡ | point, percent | point only | A | used on this dataset |
| 10 | LLaVA-1.5 13B | LLaVA team | 13B | none in practice | verdict only | A | dataset paper's open baseline |
| 11 | Llama 3.2 Vision 11B | Meta | 11B | none by design | verdict only | A | construction precedent |
| A1 | Qwen2.5-VL 3B | Alibaba | 3B | box, input pixels | full battery | A | appendix: scale down |
| A2 | Qwen2.5-VL 7B, 4-bit | Alibaba | 7B | box, input pixels | full battery | A | appendix: quantisation |
| A3 | Qwen3.5 9B | Alibaba | 9B | box, 0–1000 | full battery | B | appendix: newest Qwen (attention from 8 of 32 layers) |
| — | Qwen2-VL 2B | Alibaba | 2B | box, 0–1000 | — | A | **stopped at Stage 0** |

\* Gemma: no token removal, because its image tokens carry 1-D positions only.
‡ Size counts every parameter, vision encoder included; the model's name follows the vendor's, which counts the language model only (7B).
Env A = `transformers` 4.49.0; env B = 5.20.2 (for models that need it). All tiers 16-bit (bfloat16) except A2 (nf4 4-bit).

**Why some metrics do not apply.**

| Metric | Full battery | Box only | Point only | Verdict only |
|---|---|---|---|---|
| Verdicts | ✓ | ✓ | ✓ | ✓ |
| 1 Descriptive accuracy | black-out + token removal | black-out only | — | — |
| 2 Attention-region agreement; sparsity (Gini) | ✓ | — (tiles: no single grid) | — | — |
| 3 Stability | ✓ | ✓ | ✓ (no region flicker) | ✓ |
| 4 Efficiency | ✓ | ✓ | ✓ | ✓ |
| 5 Robustness | ✓ | ✓ | ✓ | ✓ |
| 6 Explanation coverage | ✓ | — | — | — |
| 7 Correctness | ✓ | ✓ | point-in-box | — |

Several models needed special handling (full adapter record in Appendix B).

- LLaVA-1.5 ignores the format: all 3,882 replies are a bare "Yes"/"No", so it is scored on verdicts only. The full prompt was checked to reach the model. The photo is padded to a centred square, as in training, because centre-cropping drops about a quarter of a 4:3 photo.
- LLaVA-OneVision gives a box on under 2% of YES answers. Its explanation figures rest on 46 rows and are illustrative.
- Molmo answers with a point, scored by whether it falls inside the annotated box (§3.8, M7).
- Llama 3.2 Vision sees the image through cross-attention and is not asked for a region.
- Qwen3-VL adds vision features into early decoder layers (DeepStack), and token removal removes those too.
- Qwen3.5 uses hybrid attention. Only its 8 softmax-attention layers return weights, so attention is read from those.
- Gemma 4 writes about 1 box in 9 in (y, x) order instead of the requested (x, y). This was kept as the model's error and not corrected.

All models run in 16-bit first. The 8-bit and then 4-bit arms are paused until time allows. The existing 7B 4-bit run is reported in the appendix as a first look at quantisation.

### 3.6 Compute and software

All runs used the Purdue RCAC Scholar cluster on NVIDIA A40 GPUs (48 GB), with Qwen2.5-VL 32B split over two. Jobs are limited to 4 hours of walltime. Every stage keeps a state file and the next job resumes where the last stopped, so reaching the walltime ends a chunk of work and is not a failure.

A shared Hugging Face wrapper (`backends/hf.py`) and a small adapter per model family (`backends/families.py`) handle loading, the chat template, coordinate conversion, attention read-out and token removal. Each adapter has a unit test that round-trips a known box. The shared backend reproduced the original Qwen-specific backend exactly (40 of 40 replies identical on an A40). Environment B agrees with environment A on 97.9% of verdicts (94 of 96), the same order as two machines in environment A (96.9%). A float32 run of the 7B model agrees with bfloat16 on 99.0% of verdicts.

Every results file carries a fingerprint: model, precision, `max_pixels`, seed, attention implementation, coordinate frame, ablation-position mode and GPU. Every stage checks it before resuming. Coverage is verified after each stage, since a run can exit cleanly on partial coverage. All 16-bit runs with the coordinate fix are in `results/scholar-a40-rf/`, and the corrected token-removal reruns for the Qwen2.5-VL tiers are in `results/scholar-a40-pos/`.

### 3.7 The pipeline, stage by stage

| Stage | Input | Procedure | Output | Guard |
|---|---|---|---|---|
| **0 Feasibility gate** | 30 images (10 clear PPE, 10 clear violations, 10 small/distant) | ask rule_1; time calls; check attention and token removal; peak memory | GO / GO with limitation / NO-GO | small-object detection ≥ 80% GO; 50–80% GO with limitation; < 50% stop. Read beside specificity (an always-YES model scores 100%) |
| **1 Sample** | dataset, seed | §3.3 | `sample_manifest.csv` (frozen) | per-rule counts must match the dataset |
| **2 Baseline** | manifest, model | one greedy reply per pair; parse | verdict, region, reason, latency | parse rate ≥ 95% (checked early); latency ceiling 25 s per call |
| **3 Regions** | baseline | convert region to original pixels; flag NONE | region per row; no-region rate | — |
| **4 Descriptive accuracy** | rows with a region | black out the region (snapped outward to the 28-px block grid) and re-ask; separately remove the region's image tokens and re-ask | flip flags; artefact floor | token removal must pass the identity check (removing nothing reproduces the clean reply) |
| **5 Attention** | baseline rows | attention from generated tokens to image tokens, averaged over heads, tokens and layers, as a grid | mass inside region; area share; lift; Gini | grid shape must match the image's token layout |
| **6 Stability** | 800 rows (400 YES, 400 NO, stratified by rule) | 5 sampled replies, T = 0.7 | agreement, overturn, flicker, drift | per-reply parse guard |
| **7 Efficiency** | timings from Stage 2 | warm-up discarded | median, p90 latency; memory | — |
| **8 Robustness** | ≤ 1,600 rows (up to 800 YES + 800 NO, ≥ 40 per rule) | 5 perturbations at fixed strengths; greedy re-ask | survival, region drift | per-reply parse guard |
| **9 Explanation coverage** | Stages 3 + 5 | supported / weak / none | coverage per row | — |
| **10 Correctness** | Stage 2 reasons and regions; annotation | similarity, hazard match, IoU | correct / incorrect / undefined | — |
| **11 Report** | all stage files | bootstrap CIs; per rule; per annotation grade | `report_<tier>.txt/.tex` | reporting floor n ≥ 30 |

When a guard trips, the chain stops and writes a `FAILED` marker naming the stage and reason. Nothing is rerun automatically. The study owner diagnoses the cause. Either the guard is shown to be mis-specified (e.g., it summed two calls into one latency) and is fixed, or the stop is accepted as the result. Two stops were accepted and are reported as they stand: Qwen2-VL 2B at Stage 2 (85% parse at 100 rows) and LLaVA-OneVision at Stage 6 (17% of sampled replies unreadable).

### 3.8 Metric definitions

All rates carry a 95% bootstrap interval and n. Each metric is defined below with the question it answers, its denominator, its threshold and its main caveat.

**M0. Verdict accuracy** gives the context for every other metric. Sensitivity is the share of YES on pairs that should be YES (n = 1,327), and specificity the share of NO on pairs that should be NO (n = 2,555). The false-alarm rate is 1 − specificity, the YES share is YES over all 3,882, and balanced accuracy is (sens + spec)/2. The parse rate and the PPV reweighted to 12.8% (§3.3) are also reported. "Should be" means "as annotated", corrected by the audits where possible.

**M1. Descriptive accuracy** is the causal test of faithfulness: if we remove the region the model states, does its answer change? The *flip rate* is the share of baseline-YES rows with a region whose verdict becomes NO after the edit. Two edits are used. *Black-out* fills the region with black, snapped outward to the patch grid. *Token removal* deletes the image tokens overlapping the region, while the remaining tokens keep their original positions. The *artefact floor* is the share of baseline-NO rows with a region whose verdict becomes YES under the same edit, so it measures how often the edit alone changes an answer.

The decision rule specified in advance counts a result as evidence of faithfulness only if the flip rate's 95% interval lies wholly above the floor's. This is the primary result. Non-overlap is a much stricter bar than a difference test at α = 0.05 and leans towards "not faithful". The 95% bootstrap interval of (flip − floor) is therefore also reported, as a stated deviation. The difference counts as positive when that interval excludes zero.

The floors rest on few rows. A floor row needs a NO answer that still comes with a region, and most NO answers state REGION: NONE. Floors therefore have 12 to 81 rows for the main models other than the 7B (237), and 7 for Qwen3.5, against 66 to 3,476 flip rows. Per rule, many floors have fewer than 10 rows. Floors under 30 rows are shown but not used as headlines, and floors under 50 are marked †.

The floor is also a weak control, and it errs high, for three reasons. It comes from different rows than the flips. It runs in the opposite direction (NO → YES), which a YES-biased model takes easily whatever is masked. It is drawn from a selected subset, NO answers that came with a region, which are likely near misses, and NO answers are the least stable (§4.6). All three push the floor up, against finding faithfulness. A placebo-mask control, which masks a random region of the same size on the same YES rows, removes all three and is the planned next analysis (§5.10). Neither edit is a perfect deletion: a black box is out-of-distribution input, and token removal changes the sequence length.

**M2. Attention-region agreement and sparsity** are the attentional view of faithfulness, for single-grid models only. *Attention-region agreement* (primary; called "sparsity" in draft v0.1) is the share of rows with a region where the attention mass inside the stated region exceeds the region's share of the image area, i.e., beats the area null. It is closer to a pointing-game score than to the conciseness E-XAI calls sparsity. *Lift* is mass inside divided by area share, reported as the share of rows with lift ≥ 2. A secondary *sink-free* score first removes, from both mass and area, cells that hold more than 10× the uniform share on four content-free probe images (flat grey and three noise images).

*Sparsity* is the Gini coefficient of the attention grid over image tokens (0 = attention spread evenly, 1 = all on one cell), given as the median per model. It is the analogue of E-XAI sparsity, since it measures how concentrated the explanation is. Grids differ in size between models, so it compares models only roughly. None of these scores is causal.

**M3. Stability** asks whether the model gives the same answer again. On 800 rows, 5 replies are sampled at T = 0.7. *Unanimous* means all 5 verdicts agree, and *overturn* means the 5-reply majority differs from the greedy verdict. *Region flicker* is a region present in some replies and absent in others. *Drift* means the region centroid moves > 10% of the image diagonal. *Unreadable* is the share of the 4,000 sampled replies with no parsable verdict. The temperature is fixed and is not each model's own default; Llama's own sampling defaults (top_p = 0.9) were pinned to the shared setting.

**M4. Efficiency** is the median time per call in seconds on one A40 (32B: two), with the warm-up discarded; p90 and peak memory are also recorded. GLM's reasoning trace means its latency is not comparable on equal terms.

**M5. Robustness** asks whether the verdict survives a poor photograph. Five perturbations are used, at strengths approved before any run: Gaussian blur (σ = 1% of the long side), low light (−2 EV), central occlusion (a block of the image's own mean grey, 50% × 50% of the frame), contrast × 0.4, and full desaturation (ITU-R 601-2 luma). *Survival* means the verdict is unchanged. It is reported per perturbation and never pooled, and *region drift* is measured among survivors.

Survival is also split three ways: by whether occlusion hides ≥ 10% of the annotated hazard, by baseline verdict (YES rows vs NO rows), and for PPE YES verdicts under desaturation, which tests for a colour shortcut. A model that always says YES "survives" every perturbation on YES rows, so survival must be read beside the YES share.

**M6. Explanation coverage** (called "completeness" in draft v0.1) asks how often, over all questions, the model gives a region that its attention supports. A row has *no usable explanation* (no region), a *supported* one (region given and attention beats the area null) or a *weak* one (region given, attention does not). Coverage is the supported share over all 3,882 rows. Among rows that state a region, the supported share is exactly M2's attention-region agreement, so it is not reported again. Coverage adds only the no-region rate (Stage 3) and the YES share, which is why it falls with the share of NO answers.

The original completeness metric failed. The design defined completeness causally, by the token-removal flip, and that version cannot be reported because its artefact floor was nine times its signal (finding F7, s2_3). Coverage is an attention-based replacement and not the E-XAI metric.

**M7. Correctness** asks whether the explanation is true. It is scored on YES answers to hazard questions whose rule has an annotated box. It is therefore conditional on YES, and each model is scored on its own rows. Paired comparisons use only the rows both models scored (§3.10). An explanation is correct when all three of these hold:

1. the reason similarity is ≥ 0.60, measured as the cosine similarity of MiniLM sentence embeddings between the model's reason and the human reason;
2. the hazard type is matched, as described below;
3. the IoU is ≥ 0.30 between the stated box and any annotated box for that rule.

The hazard type is matched against four fixed sentences, one per rule, that describe each hazard as the dataset would. For rule_2 the sentence is "A worker is at height without fall protection such as a harness or lanyard" (`src/xai_vlm/metrics/correctness.py`). The model's reason is embedded with the same MiniLM model, and the hazard counts as matched when the nearest of the four sentences belongs to the rule that was asked. These sentences are worded differently from the questions but describe the same hazard, and a model that answers YES usually restates the question's hazard. **This component is therefore near ceiling by construction** (94 to 100% for every main model). It catches only gross category errors, such as answering a PPE question by describing a trench.

*Detected and correctly explained* is the unconditional figure. Over all 1,327 hazard pairs, it is the share where the model answered YES and its explanation is correct; a NO, an unreadable reply or a missing box counts as not explained. It is roughly sensitivity × correctness, neither rewards nor penalises YES bias, and is the figure a site manager cares about. *Right answer, wrong reason* is 1 − correct, on the same rows.

For Molmo, *point in box* means the stated point lies inside any annotated box, compared with a fixed image-centre point on the same rows. For every box model, the stated boxes were also read five other ways (other scales, (y, x) order, x y w h). The prompted reading must score best, so a low IoU cannot be a coordinate misread.

The automatic judge has limits. MiniLM is weaker than an expert judge. The 0.60 similarity floor was fixed in advance and marks rough equivalence, not close paraphrase. On the STS-B sentence-similarity benchmark, pairs that the same encoder (all-MiniLM-L6-v2) scores from 0.6 to 0.7 have a median human rating of 0.60 on a 0 to 1 scale, "roughly equivalent but differ in important information" (Tomašević et al. 2025). On this study's own text the floor has been checked only on the worked example (paraphrase 0.704, unrelated 0.340). A human validation on about 100 reason pairs, reporting agreement between human judgement and the automatic score, is planned. IoU 0.30 is deliberately permissive, because the model gives one box and the annotation may give several.

**Mapping to the E-XAI metrics.** Six metrics take their names from the E-XAI framework (Arreche et al. 2024), which evaluates post-hoc explainers (SHAP and LIME) of tabular intrusion-detection models. A VLM's self-explanation is a sentence and a box, not a feature ranking, so some meanings shift.

| Metric | E-XAI definition | VLM adaptation here | What changes in meaning |
|---|---|---|---|
| M1 Descriptive accuracy | accuracy drops when the top features an explainer ranks highest are removed | verdict flips when the stated region is masked (black-out, token removal), against an artefact floor | the explanation is one region the model states itself, not a feature ranking; the edit is out-of-distribution, hence the floor |
| M2 Sparsity | the explanation concentrates on few features | Gini of the attention grid | attention stands in for the explanation's weights; grid sizes differ by model |
| M2 Attention-region agreement | (none) | attention mass on the stated region beats its area share | new: agreement between internal attention and the stated region, a pointing-game-style score |
| M3 Stability | the same input gives the same explanation across runs | five sampled replies at T = 0.7: verdict agreement, region flicker and drift | variation comes from sampling, not from an explainer's own randomness |
| M4 Efficiency | the explainer's run time | seconds per answer | the explanation comes with the answer, so its cost is the model's cost |
| M5 Robustness | the explanation survives small input perturbations | the verdict (and region) survive five photographic degradations | the perturbations are realistic photo faults, not adversarial noise |
| M6 Explanation coverage | completeness: a correct explanation is given for every possible sample, including corner cases | a region is given and supported by attention, over all questions | the causal version failed its floor (F7); coverage is an attention-based replacement, not E-XAI completeness |
| M7 Correctness | (none) | reason similarity, hazard type and box overlap against the human annotation | new: possible because the dataset has human reasons and boxes |

### 3.9 Validating the reference standard (audits)

The annotation is the yardstick for verdicts and correctness, so its reliability is part of the method. Two audits estimate how often it is wrong and correct the metrics it affects. The limitations (§5.8) discuss the consequences.

The first is the 100-image audit (s2_6). Its images are stratified: 25 hazard and 25 compliant images in each annotation grade (rich/poor). For each applicable rule the auditor answered violation yes / no / can't tell, and judged whether each annotated box sits on its hazard. **The first reader was Claude (Opus 5.5, an AI model), working blind to the annotation; the study owner then reviewed the 40 hardest images (all disagreements and all "can't tell" cases) and their decision is final.** Owner and first reader agreed on 127 of 139 reviewed rule questions (91.4%), and all 12 changes moved towards the annotation. Corpus figures reweight the draw to each grade's real prevalence.

This design leaves a gap. No human checked the 60 images on which the first reader agreed with the annotation. There is no second human rater, so no inter-rater agreement can be reported, and the owner's review covered only the hardest cases. A second human rater on a stratified subsample, with Cohen's κ against the adjudicated labels, is planned before publication.

The second is the rule_4 audit (s2_7), done because the 7B models disagreed sharply on plant proximity (16-bit sensitivity 81% vs 4-bit 26%; 16-bit false alarms 31% on compliant images). From the 323 rule_4 sample rows, 92 were drawn by cell (stratum × the two tiers' verdicts) and audited the same way: first reader blind, owner reviewed 40, changed 8.

One ruling applied throughout. A walkable graded slope with no drop is not a rule_2 or rule_3 violation; a sheer drop is. This follows the dataset's wording (an edge, or a steep retaining wall ≥ 3 m) and OSHA's "unprotected side or edge" trigger. We found no OSHA interpretation that treats earth slopes as fall hazards.

### 3.10 Statistical treatment and reporting rules

Every proportion has a 95% percentile bootstrap interval from 10,000 resamples. A group with n < 30 is shown but marked and never used as a headline, and values resting on fewer than 50 rows are marked †.

Results are reported per rule as the primary result, especially for faithfulness, where the conclusion changes by rule. Three in four violations are PPE, so a pooled rate is essentially a PPE rate. The one-number summary is the macro average: the mean of the four per-rule rates, each rule weighted equally, with a 95% interval from a bootstrap stratified by rule (each rule resampled on its own). Macro intervals are wide because rule_2 (84 violations) and rule_4 (70) are small. Pooled figures are kept for reference, labelled as essentially PPE results, and pooled specificity is still used for precision at the real hazard rate (§3.3).

Metrics computed only on YES answers (correctness, flip rate, attention-region agreement) are labelled conditional and read beside the YES share. The unconditional "detected and correctly explained" figure is given beside them. Every metric is broken down per rule and, for correctness, per annotation grade. Metrics are never averaged into a single score, and models are compared only on metrics they share.

All models answer the same pairs, so models are compared with an exact McNemar test on per-pair correctness against the Qwen2.5-VL 7B reference. Hazard pairs (sensitivity) and compliant pairs (specificity) are tested separately, with a Bonferroni correction over 20 tests (significant at p < 0.0025). The faithfulness difference test, a stated deviation, takes the 95% bootstrap interval of (flip − floor) with the two groups resampled independently. The rule specified in advance, non-overlapping intervals, stays primary.

**Thresholds specified in advance** (in the design document; not registered publicly).

| Threshold | Value | Fixed because |
|---|---|---|
| Reason similarity floor | 0.60 | rough equivalence of two sentences for this encoder (§3.8) |
| IoU floor | 0.30 | permissive: one model box vs possibly several annotated boxes |
| Parse-rate floor | 0.95 | below this the prompt, not the model, is being measured |
| Latency ceiling | 25 s per call | run-health guard; raised from 12 s after the first runs, the one value changed after data (§3.1) |
| Stage 0 small-object gate | ≥ 80% GO; 50–80% limitation; < 50% stop | decided before Stage 0 ran |
| Sink threshold | > 10× uniform on content-free probes | fixed before any probe ran |
| Stage 8 strengths | blur σ 1% long side; −2 EV; 50% × 50% occlusion; contrast 0.4; greyscale | approved by the owner before any run |
| Stability | 5 reruns, T = 0.7, 800 rows | design |
| Reporting floor | n ≥ 30 | carried from Study 1 |

### 3.11 Corrections made during the study

Three measurement faults were found after results existed. Each was fixed behind a flag, validated on GPU, and rerun. The corrected value is the headline, and the superseded value is kept.

| Fault | What was wrong | Fix and check | Effect |
|---|---|---|---|
| **Box coordinate frame** (s2_8) | Qwen2.5-VL gives boxes in the resized input image (1200 × 900 → 812 × 588); the harness read them as original pixels | rescale via the image grid (`XAI_REGION_FRAME=rescaled`); 40/40 replies identical in validation | 7B (4-bit) mean IoU 0.058 → 0.395; explanation correct 2.4% → 31.6% |
| **Token-removal positions** (s2_11) | removing tokens and generating from embeddings alone reset every image token to 1-D text positions (the whole image "moved"), and hid the prompt from the repetition penalty | keep original positions and prompt ids (`XAI_ABLATION_POSITIONS=preserved`); identity check passes on every tier | token floor 45.1% → 32.5% (7B 16-bit); flips 16.1% → 20.1% |
| **Attention sinks** (s2_11) | in 32B one fixed cell held 35.7% of attention mass regardless of content | probe on content-free images; sink-free score as a secondary analysis | 32B attention-beats-null 87.8% → 97.0%; rule_3 59.6% → 92.8% |

Four smaller fixes are recorded in their chapters. The attention grid now follows the model's own pre-resize (39 of 135 image sizes had been off by one block). Stage 6/8 guards judge each reply, not each row. Llama's Stage 6 sampling settings were pinned to the shared ones. Molmo's replies are decoded by its own tokenizer.

## 4. Results

All figures are percentages unless stated, over the 3,882-pair sample. They come from `results/scholar-a40-rf/report_<tier>.txt` (token-removal values for Qwen2.5-VL from `results/scholar-a40-pos/`) and `results/scholar-a40-rf/cross_model_tables.txt`. The main roster comes first, and appendix tiers (Qwen2.5-VL 3B, 7B 4-bit, Qwen3.5 9B) are in italics where shown.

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

Every model but one passed. Qwen2-VL 2B sees the image (a diagnostic run gave accurate free descriptions) but answers every rule question with the same "No worker is missing required PPE … NO". This is a genuine NO bias and not a pipeline fault. It was run to the first 100 rows of Stage 2 to document the bias, where it also failed the parse floor (85%) and was stopped.

Small-object detection has to be read beside specificity. Several models reach 100% small-object detection with 0 to 20% specificity, and an always-YES model would score the same. The YES bias that dominates §4.2 was already visible here.

### 4.2 Verdict accuracy (M0)

| Model | Sens., macro | Spec., macro | Sens., pooled | Spec., pooled | YES share | Parse | Balanced acc. (pooled) | PPV at 12.8% |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 92.5 | 37.5 | 93.8 | 36.0 | 74.2 | 100.0 | 64.9 | 17.7 |
| Qwen2.5-VL 32B | 99.6 | 15.9 | 99.8 | 15.8 | 89.5 | 100.0 | 57.8 | 14.8 |
| Qwen3-VL 8B | 99.7 | 26.6 | 99.4 | 28.9 | 80.7 | 100.0 | 64.2 | 17.0 |
| GLM-4.1V 9B | 79.8 | **57.9** | 82.8 | **56.2** | 55.8 | 97.2 | **69.5** | **21.7** |
| Gemma 4 12B | 95.6 | 39.4 | 94.5 | 38.6 | 72.7 | 100.0 | 66.5 | 18.4 |
| InternVL3.5 8B | 99.5 | 23.5 | 99.7 | 24.6 | 83.7 | 100.0 | 62.2 | 16.2 |
| MiniCPM-V 4.5 | 99.7 | 21.2 | 99.9 | 22.0 | 85.4 | 100.0 | 61.0 | 15.8 |
| LLaVA-OneVision 7B | 97.7 | 5.8 | 98.6 | 6.2 | 95.0 | 99.4 | 52.4 | 13.3 |
| Molmo-7B-D | 99.1 | 0.9 | 99.3 | 0.9 | 99.2 | 100.0 | 50.1 | 12.8 |
| LLaVA-1.5 13B | 59.0 | 52.2 | 72.7 | 50.5 | 57.4 | 100.0 | 61.6 | 17.7 |
| Llama 3.2 Vision 11B | 90.1 | 23.9 | 86.1 | 23.2 | 80.0 | 99.5 | 54.6 | 14.1 |
| *Qwen2.5-VL 3B* | *95.1* | *11.9* | *86.7* | *12.3* | *85.5* | *98.1* | *49.5* | *12.6* |
| *Qwen2.5-VL 7B 4-bit* | *78.8* | *47.0* | *90.4* | *40.5* | *70.1* | *100.0* | *65.5* | *18.2* |
| *Qwen3.5 9B* | *98.9* | *34.6* | *98.2* | *35.2* | *76.2* | *100.0* | *66.7* | *18.1* |

n = 1,327 (sens.), 2,555 (spec.), 3,882 (YES share, parse). Macro = mean of the four per-rule rates (§3.10); macro interval half-widths about ±2–4 points, pooled about ±2. Pooled rates are mostly PPE. PPV at 12.8% is computed from the pooled sens./spec. with the formula in §3.3: an illustration of deployed precision, not a separate measurement.

[fig] **Figure 5.** Sensitivity against specificity per model, with the chance diagonal and iso-balanced-accuracy lines.

Eleven of 14 models have specificity below 40%. Among the main models only GLM-4.1V (56.2) and LLaVA-1.5 (50.5) reach 50%. Molmo (0.9) and LLaVA-OneVision (6.2) say YES to nearly everything, so their verdicts cannot be read as detection. At the real hazard rate, even the best model's YES is a true hazard about one time in five (GLM, PPV 21.7%); for most models it is one in six to eight. Size does not fix this. Qwen2.5-VL 32B finds nearly every hazard (99.8%) but alarms on 84% of safe questions, and its balanced accuracy (57.8) is below the 7B's (64.9).

In paired tests (exact McNemar vs Qwen2.5-VL 7B, Bonferroni p < 0.0025), every main model except Gemma 4 differs significantly from the reference on both strata. Most differences are trade-offs. Models more sensitive than the reference (32B, Qwen3-VL, InternVL, MiniCPM, LLaVA-OV, Molmo) are less specific, and GLM and LLaVA-1.5 are the reverse. Llama 3.2 Vision is worse on both. Gemma 4 is statistically indistinguishable from the reference on both (p = 0.48, 0.83).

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

Models differ most on plant proximity (rule_4), from 26% (7B 4-bit) to 100%. It is also the rule with the fewest examples (70), so its intervals are ±10 points or more. Quantisation hurts this rule alone: the same 7B model finds 81% of rule_4 violations in 16-bit and 26% in 4-bit, while the other rules move by under 1.5 points.

**Specificity per rule.**

| Model | rule_1 PPE (n = 502) | rule_2 fall (935) | rule_3 edge (865) | rule_4 plant (253) |
|---|---|---|---|---|
| Qwen2.5-VL 7B | 39.4 | 59.0 | 6.5 | 45.1 |
| Qwen2.5-VL 32B | 13.3 | 29.4 | 1.3 | 19.8 |
| Qwen3-VL 8B | 20.3 | 60.1 | 1.5 | 24.5 |
| GLM-4.1V 9B | **55.8** | 75.8 | **31.6** | 68.4 |
| Gemma 4 12B | 40.4 | 63.2 | 9.2 | 44.7 |
| InternVL3.5 8B | 23.5 | 46.7 | 2.1 | 21.7 |
| MiniCPM-V 4.5 | 15.5 | 45.0 | 0.5 | 23.7 |
| LLaVA-OneVision 7B | 3.2 | 7.6 | 6.6 | 5.9 |
| Molmo-7B-D | 0.4 | 1.5 | 0.5 | 1.2 |
| LLaVA-1.5 13B | 40.8 | **92.2** | 5.3 | **70.4** |
| Llama 3.2 Vision 11B | 31.3 | 29.7 | 11.3 | 23.3 |
| *Qwen2.5-VL 3B* | *14.3* | *12.4* | *12.0* | *8.7* |
| *Qwen2.5-VL 7B 4-bit* | *39.0* | *63.2* | *5.1* | *80.6* |
| *Qwen3.5 9B* | *37.6* | *60.0* | *7.5* | *33.2* |

n = should-be-NO pairs per rule: negative-control questions on hazard images plus the compliant images' questions.

Specificity collapses on unprotected edges (rule_3). Every model but GLM-4.1V answers YES to at least 88% of the rule_3 questions it should answer NO, and GLM reaches 31.6%. On all 8,735 compliant images, the 7B 4-bit model's false-alarm rates are 93.2% for rule_3, 57.5% for rule_1, 35.4% for rule_2 and 8.5% for rule_4. It sees an unguarded edge in almost every site photo. Rule_2 is the easiest NO. Most models reach 45 to 76% there, and LLaVA-1.5 reaches 92% because it rarely says YES to rule_2 at all (sensitivity 29%).

The matched sample stands in well for the whole corpus (s2_2). On the 7,457 compliant images outside the sample, the 7B model's specificity is 42.6% [41.5, 43.7] (4-bit) and 40.5% (16-bit). On the matched compliant stratum it is 45.1% (4-bit), within 2.5 points, which supports the sampling design.

The audits change the picture for rule_4 (s2_6, s2_7). About a third of the 16-bit 7B model's rule_4 "false alarms" on compliant images are real hazards the annotation missed. Its corrected rule_4 false-alarm rate is 20.3% [10.8, 28.6], not 31.2%, and its rule_4 specificity 58.1%, not 45.1%. The 4-bit model's rule_4 blindness is real (corrected sensitivity 26.4%). On the 106 audit questions, scoring against the adjudicated labels instead of the annotation moves the 16-bit model from 60.4% to 67.0% accuracy and the 4-bit from 64.2% to 63.2%. The annotation's omissions therefore penalise the more sensitive model.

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

Two of the 11 main models give no usable explanation under the shared prompt. Both are older LLaVA designs, including the dataset paper's own open baseline. A supervisor cannot check an answer that does not say where the hazard is, whatever the model's accuracy.

### 4.4 Correctness (M7): is the explanation true?

| Model | **Correct, macro** | Correct, pooled | Reason sim. ≥ 0.60 | Hazard named | IoU ≥ 0.30 | n | Correct, poor-info / rich-info | **Detected and correct, macro** | Detected and correct, pooled |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 32.8 | 33.8 | 58.4 | 93.6 | 55.8 | 1,232 | 44.4 / 27.2 | 28.9 | 31.4 |
| Qwen2.5-VL 32B | 42.8 | 47.6 | 68.5 | 98.0 | 65.2 | 1,322 | 53.6 / 43.6 | **42.5** | **47.4** |
| Qwen3-VL 8B | 38.6 | 42.0 | 60.4 | 96.0 | 65.1 | 1,317 | 50.7 / 36.2 | 38.4 | 41.7 |
| GLM-4.1V 9B | **44.2** | 39.9 | 54.4 | 97.7 | **70.3** | 1,096 | 46.7 / 35.2 | 32.6 | 32.9 |
| Gemma 4 12B | 12.4 | 18.5 | **70.0** | 98.6 | 27.0 | 1,252 | 20.5 / 17.2 | 11.8 | 17.5 |
| InternVL3.5 8B | 7.1 | 8.3 | 52.7 | 96.6 | 12.9 | 1,320 | 9.3 / 7.6 | 7.0 | 8.2 |
| MiniCPM-V 4.5 | 11.3 | 9.4 | 62.2 | 97.1 | 14.8 | 1,324 | 13.4 / 6.7 | 11.3 | 9.3 |
| LLaVA-OneVision 7B | — | 17.4† | 45.7† | 100.0† | 32.6† | 46 | 15.8† / 18.5† | 0.2 | 0.6 |
| *Qwen2.5-VL 3B* | *22.5* | *24.7* | *53.3* | *81.0* | *48.5* | *651* | *30.5 / 20.9* | *14.5* | *12.1* |
| *Qwen2.5-VL 7B 4-bit* | *30.3* | *31.6* | *56.2* | *91.5* | *54.7* | *1,187* | *43.3 / 24.2* | *19.5* | *28.3* |
| *Qwen3.5 9B* | *42.2* | *41.7* | *59.9* | *96.3* | *65.1* | *1,301* | *51.1 / 35.4* | *41.7* | *40.8* |

Rows: YES answers to hazard questions whose rule has an annotated box, so every column but the last two is **conditional on YES**. Macro = mean of the four per-rule rates (table below); LLaVA-OneVision gives boxes on rule_1 only, so it has no macro. *Detected and correct* counts all 1,327 hazard pairs: YES with a correct explanation over every hazard question, whatever the model answered. Right answer, wrong reason = 100 − correct (pooled). Interval half-widths about ±3 points pooled, ±4–5 macro.

**Correct explanations per rule** (conditional on YES; n = scored rows).

| Model | rule_1 PPE | rule_2 fall | rule_3 edge | rule_4 plant |
|---|---|---|---|---|
| Qwen2.5-VL 7B | 37.8 (928) | 29.5 (78) | 5.9 (169) | 57.9 (57) |
| Qwen2.5-VL 32B | 53.5 (997) | 46.4 (84) | 7.6 (172) | 63.8 (69) |
| Qwen3-VL 8B | 47.0 (992) | 42.9 (84) | 5.8 (171) | 58.6 (70) |
| GLM-4.1V 9B | 42.4 (817) | **52.6** (76) | **17.2** (169) | **64.7**† (34) |
| Gemma 4 12B | 21.4 (935) | 8.8 (80) | 11.7 (171) | 7.6 (66) |
| InternVL3.5 8B | 9.5 (996) | 2.4 (83) | 0.6 (171) | 15.7 (70) |
| MiniCPM-V 4.5 | 9.6 (999) | 9.6 (83) | 1.7 (172) | 24.3 (70) |
| LLaVA-OneVision 7B | 17.4† (46) | — | — | — |
| *Qwen2.5-VL 3B* | *32.7 (382)* | *26.1 (69)* | *1.4 (146)* | *29.6 (54)* |
| *Qwen2.5-VL 7B 4-bit* | *36.4 (924)* | *30.7 (75)* | *4.1 (170)* | *50.0 (18), below n = 30* |
| *Qwen3.5 9B* | *45.2 (978)* | *54.2 (83)* | *6.5 (170)* | *62.9 (70)* |

Even the best model is right in every component less than half the time. Macro over rules, the best are GLM-4.1V (44.2%) and Qwen2.5-VL 32B (42.8%). The other full-battery main models reach 12 to 39% and the tiled box-only models 7 to 11%. Pooled (mostly PPE), 32B reaches 47.6% and the other full-battery main models 18 to 42%.

The ranking changes with aggregation. Pooled, Qwen2.5-VL 32B gives the most correct explanations. Macro, GLM-4.1V does (44.2 vs 42.8, intervals overlapping), because it is the best on the three rare rules. Counted over all hazard questions (detected and correct), 32B leads again (42.5 macro), because GLM detects fewer hazards (sensitivity 79.8 macro).

[fig] **Figure 6.** Stacked decomposition per model: share failing on location only, on reason only, on both.

Naming the hazard is nearly solved, and locating it is not. The hazard type is right in 94 to 99% of explanations for every main model (LLaVA-OV 100%, n = 46). In five of the seven main models with enough rows, the box is the component that fails most often. Gemma 4 writes the most human-like reasons (70% similar), but its box overlaps on only 27%. InternVL and MiniCPM name the hazard 97% of the time and box it 13 to 15% of the time. The exceptions are GLM-4.1V and Qwen3-VL, whose reasons miss the similarity floor more often than their boxes miss the overlap floor.

The low overlap comes from the models and not from the harness. For every box model the stated boxes were also read under five alternative conventions, and the prompted reading scored best in every case (e.g., MiniCPM 14.8% vs ≤ 10.3% for any other reading; GLM 70.2% vs ≤ 13.1%). Gemma alone mixes orders: about 1 box in 9 is in (y, x) order.

Unprotected edges are almost never explained correctly: 1 to 17% for every model, against 30 to 65% for plant proximity in the Qwen and GLM models. Edge boxes are long and thin, and the model's single box rarely overlaps the annotated stretch of edge.

Molmo points well, given that it always says YES. On 1,316 scored YES answers its point lies inside the annotated box 54.9% of the time, while a point fixed at the image centre scores 18.0% on the same rows. A quarter of its replies (1,061 of 3,882) point at exactly (50, 50); those hit 34.4%, and its other points 58.9%. Point-in-box is an easier test than IoU ≥ 0.3 and is not ranked against it.

Explanations are judged more correct on "poor info" images than on "rich info" ones, for every box model with enough rows (e.g., 7B 44.4 vs 27.2; 32B 53.6 vs 43.6). This is the opposite of what was expected. Both reason similarity and box overlap are higher on poor-info images (7B: similarity ≥ 0.60 on 63.1% vs 55.5%; IoU ≥ 0.3 on 63.9% vs 50.6%). The obvious explanations do not hold. Human reasons are the same length in both grades (median 11 words). Poor-info boxes are somewhat larger (median largest box 2.8% vs 1.9% of the image), but the gap survives within box-size halves (7B, boxes below the median: 54.8% vs 34.8% correct; above: 36.4% vs 18.7%). Larger boxes also score lower, not higher. The paradox stays unexplained (cross-model table 6).

Paired against the reference (exact McNemar on rows both models scored, Bonferroni p < 0.0025), Qwen2.5-VL 32B, Qwen3-VL and Qwen3.5 give correct explanations significantly more often than the 7B, and Gemma 4, InternVL and MiniCPM significantly less often. GLM (40.2% vs 36.5%, p = 0.04), the 7B 4-bit, the 3B and LLaVA-OneVision are not distinguishable from it.

A supervisor would see explanations on false alarms most often, since at the real hazard rate most YES answers are wrong (cross-model table 12).

**Explanations on false alarms.**

| Model | False alarms | Region given | Median box, % of image (false alarm / true positive) | False alarms on hazard images | Box on a real violation of another rule |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 1,635 | 98.8 | 4.1 / 1.4 | 902 | 23.5 [20.8, 26.3] |
| Qwen2.5-VL 32B | 2,152 | 100.0 | 3.2 / 1.2 | 1,123 | 26.4 [23.9, 28.9] |
| Qwen3-VL 8B | 1,815 | 99.9 | 2.8 / 1.2 | 957 | 29.6 [26.8, 32.5] |
| GLM-4.1V 9B | 1,068 | 99.8 | 6.2 / 1.2 | 609 | 27.0 [23.5, 30.6] |
| Gemma 4 12B | 1,568 | 100.0 | 5.4 / 1.3 | 839 | 8.6 [6.8, 10.5] |
| InternVL3.5 8B | 1,927 | 97.8 | 1.0 / 0.5 | 1,018 | 7.6 [6.0, 9.3] |
| MiniCPM-V 4.5 | 1,991 | 99.9 | 1.5 / 1.0 | 1,045 | 8.6 [7.0, 10.3] |
| LLaVA-OneVision 7B | 2,379 | 0.8 | — | 1,215 | — |
| *Qwen2.5-VL 3B* | *2,168* | *77.6* | *3.1 / 1.9* | *1,161* | *35.5 [32.4, 38.6]* |
| *Qwen2.5-VL 7B 4-bit* | *1,520* | *94.5* | *6.0 / 1.5* | *819* | *18.5 [15.8, 21.2]* |
| *Qwen3.5 9B* | *1,656* | *100.0* | *2.1 / 1.0* | *920* | *36.3 [33.3, 39.4]* |

False alarm = YES on a pair that should be NO. Last column: on hazard images (negative-control questions), the stated box has IoU ≥ 0.30 with an annotated violation box of a *different* rule on the same image.

False alarms come with a box, and its presence gives nothing away. Every model that gives regions, except the 3B (77.6%), gives one on 94 to 100% of its false alarms. A supervisor therefore cannot tell a false alarm from a true one by whether a box is present. The false-alarm boxes are 1.5 to 5× larger than boxes on true positives (median 1 to 6% of the image against 0.5 to 1.9%), so the model points at a general area where a true positive would mark a person or an object.

About a quarter of false alarms on hazard images point at a real hazard under the wrong rule (23 to 30% for the main Qwen and GLM models; 8 to 9% for Gemma, InternVL and MiniCPM). There the box marks a genuine violation, but of a different rule from the one asked about. The rest do not match an annotated violation of any other rule at that overlap threshold.

### 4.5 Faithfulness (M1, M2, M6): does the model use the region it names?

The causal test masks the stated region. The per-rule view is primary, because the conclusion changes by rule; pooled figures follow.

**Black-out flip minus artefact floor, per rule** (percentage points, 95% bootstrap CI; floor rows in brackets).

| Model | rule_1 PPE | rule_2 fall | rule_3 edge | rule_4 plant |
|---|---|---|---|---|
| Qwen2.5-VL 7B | −9.3 [−18.8, −0.1] (113) | **+12.2 [0.9, 23.2] (77)** | floor n = 5 | **+26.0 [10.5, 41.2] (42) ✓** |
| Qwen2.5-VL 32B | floor n = 1 | −5.6 [−18.2, 6.4] (57) | floor n = 0 | floor n = 6 |
| Qwen3-VL 8B | floor n = 7 | +10.6 [−5.0, 24.3] (31) | floor n = 1 | floor n = 2 |
| GLM-4.1V 9B | +4.6 [−18.1, 26.3] (18)‡ | floor n = 4 | floor n = 0 | **+57.2 [39.1, 72.6] (22)‡ ✓** |
| Gemma 4 12B | −49.8 [−67.2, −32.0] (29)‡ | floor n = 0 | floor n = 0 | floor n = 0 |
| InternVL3.5 8B | floor n = 7 | −26.9 [−41.3, −12.6] (48) | floor n = 0 | floor n = 0 |
| MiniCPM-V 4.5 | floor n = 0 | −14.1 [−24.5, −4.2] (78) | floor n = 1 | floor n = 2 |
| LLaVA-OneVision 7B | −42.4 [−71.2, −10.6] (11)‡ | floor n = 0 | floor n = 0 | floor n = 1 |
| *Qwen2.5-VL 3B* | *−48.6 [−56.8, −40.3] (150)* | *−28.2 [−38.7, −17.6] (96)* | *−41.5 [−51.3, −31.7] (108)* | *−46.0 [−67.3, −23.3] (20)‡* |
| *Qwen2.5-VL 7B 4-bit* | *−12.4 [−22.0, −2.6] (107)* | ***+20.3 [10.2, 30.1] (103) ✓*** | *−62.9 [−89.4, −35.1] (11)‡* | ***+55.5 [42.8, 67.6] (176) ✓*** |
| *Qwen3.5 9B* | *floor n = 1* | *floor n = 6* | *floor n = 0* | *floor n = 0* |

In the per-rule table, bold = the difference interval excludes zero (difference test, a stated deviation). ✓ = passes the rule specified in advance (flip and floor intervals do not overlap). ‡ floor under 30 rows: shown, not reportable. Floors under 10 rows are not tested. A floor row needs a NO answer that still comes with a region, which models rarely give (§3.8), so most rule × model floors are empty or tiny. An untested cell therefore reflects too few rows and is not a negative result.

**Pooled over rules** (appendix-level figures; about three in four rows are PPE).

| Model | Flip, black-out | Floor, black-out (n) | Flip − floor, black-out [95% CI] | Flip, tokens removed | Floor, tokens (n) | Passes, rule set in advance |
|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 27.9 | 33.8 (237) | −5.9 [−12.2, 0.3] | 20.1 | 32.5 (237) | no |
| Qwen2.5-VL 32B | 15.7 | 32.8 (64) | −17.1 [−28.7, −5.6] | 8.6 | 35.9 (64) | no |
| Qwen3-VL 8B | 20.7 | 29.3† (41) | −8.6 [−23.0, 5.1] | 5.0 | 29.3† (41) | no |
| GLM-4.1V 9B | **37.2** [35.2, 39.3] | 22.7† [11.4, 36.4] (44) | **+14.5 [1.7, 26.5]** | 15.8 | 22.7† (44) | no (intervals overlap by 1.2 points) |
| Gemma 4 12B | 14.8 | 62.1‡ (29) | −47.2 [−64.6, −29.5] | — | — | no |
| InternVL3.5 8B | 6.7 | 47.3 (55) | −40.6 [−53.6, −27.5] | — | — | no |
| MiniCPM-V 4.5 | 4.0 | 27.2 (81) | −23.2 [−33.1, −13.6] | — | — | no |
| LLaVA-OneVision 7B | 21.2 | 58.3‡ (12) | −37.1 [−65.9, −6.1] | — | — | no |
| *Qwen2.5-VL 3B* | *14.4* | *55.3 (374)* | *−40.9 [−46.2, −35.8]* | *12.4* | *44.4 (374)* | *no* |
| *Qwen2.5-VL 7B 4-bit* | *25.8* | *24.4 (397)* | *+1.4 [−3.2, 5.8]* | *17.8* | *23.9 (397)* | *no (at floor)* |
| *Qwen3.5 9B* | *35.9* | *14.3‡ (7)* | *not reportable (floor n = 7)* | *10.6* | *42.9‡ (7)* | *not testable (floor n = 7)* |

† floor under 50 rows; ‡ under 30 rows (not reportable). Flip rates are conditional on a YES answer with a region; read them beside the YES share (§4.2).

[fig] **Figure 7.** Flip rate vs artefact floor per model with intervals.

By rule, the causal test detects reliance where flips are highest. By the rule specified in advance, Qwen2.5-VL 7B passes on plant proximity (16-bit: flips 54.6% [47.4, 61.7] vs floor 28.6% [14.3, 42.9], n = 42; 4-bit: 65.2% vs 9.7%, n = 176), and the 4-bit also on fall protection (45.5% vs 25.2%, n = 103). The difference test adds fall protection for the 16-bit 7B (+12.2 points [0.9, 23.2]). GLM's plant-proximity flips (70.8% vs 13.6%, +57.2 points) also clear their floor, but on 22 floor rows, below the reporting floor. These cases show that the test can pass when a model does rely on its region, which matters for reading the negative results below.

Pooled over rules, no model passes the rule specified in advance. GLM-4.1V comes closest: 37.2% [35.2, 39.3] against a floor of 22.7% [11.4, 36.4]. The intervals overlap by 1.2 points, and the floor rests on only 44 rows. The direct difference test (a stated deviation) puts GLM's flips **14.5 points [1.7, 26.5] above its floor**, the only pooled difference above zero whose interval excludes it. A one-sided Fisher exact test gives p = 0.032. *Correction: an earlier engineering-log chapter (s2_13) read the intervals as not overlapping; they do.*

The floor is a conservative control, for the three reasons in §3.8. Where a model's flips sit below its floor, as in most pooled rows, the floor shows how easily a black box turns a hesitant NO into YES. It does not prove that the region is unused. A placebo-mask control on the same YES rows is the planned fix (§5.10).

Paired against the reference, on the YES-with-region rows both models answered, GLM flips more often than Qwen2.5-VL 7B (35.3% vs 28.2%, exact McNemar p = 2 × 10⁻⁸), as does Qwen3.5 (32.4% vs 26.8%, p = 2 × 10⁻⁸). Every other model flips significantly less, except the 7B 4-bit (24.3% vs 24.1%, p = 0.83) and LLaVA-OneVision (n = 61). Among the main models, GLM's verdicts are the most sensitive to their stated region.

Three patterns hold across models. Token removal never beats its floor, by either test, in any model where it applies (cross-model table 10). In every full-battery model, flips are highest for rule_4 (plant) and rule_2 (fall) and lowest for rule_3 (edge); for GLM they are 70.8, 50.7, 38.0 and 26.0 for rules 4, 2, 1 and 3. Edge regions are large and diffuse, so removing one part of a long edge may leave the rest visible. The tiled models InternVL and MiniCPM flip 4 to 7% against floors of 27 to 47%, so their verdicts show no dependence on the region they state.

**Attentional test: is attention on the stated region?** (M2, pooled over rules; conditional on a stated region)

| Model | Attention-region agreement (beats area null) | Sink-free | Lift ≥ 2× | Sparsity: median Gini | Explanation coverage, all rows (M6) |
|---|---|---|---|---|---|
| Qwen2.5-VL 7B | 97.6 | 99.0 | 78.7 | 0.56 | 77.6 |
| Qwen2.5-VL 32B | 87.8 | **97.0** | 71.0 | 0.71 | 80.0 |
| Qwen3-VL 8B | 96.0 | 96.4 | 78.2 | 0.63 | 78.5 |
| GLM-4.1V 9B | 96.0 | · | 75.2 | 0.46 | 54.6 |
| Gemma 4 12B | **61.9** | · | 36.9 | 0.79 | 45.4 |
| *Qwen2.5-VL 3B* | *97.9* | *98.9* | *80.3* | *0.59* | *68.3* |
| *Qwen2.5-VL 7B 4-bit* | *97.2* | *98.7* | *77.5* | *0.56* | *75.7* |
| *Qwen3.5 9B* | *98.1* | *98.2* | *84.1* | *0.66* | *74.9* |

· = no sink probe run (optional for GLM and Gemma). Gini = concentration of the whole attention grid (0 = even, 1 = one cell), the E-XAI sense of sparsity; grids differ in size between models, so compare roughly. Coverage = supported regions over all 3,882 questions; among rows with a region it equals the agreement column, so only the all-rows figure is shown.

Models look where they say. In four of five main full-battery models, attention on the stated region beats its area share on 88 to 98% of rows, and typically by 2× or more. Gemma 4 is the exception (62%; unprotected edges only 39%).

The lower figure for 32B is an attention sink. One fixed grid cell holds 35.7% of 32B's attention on any image, including blank ones. Removing sink cells lifts 32B from 87.8% to 97.0%, and its rule_3 figure from 59.6% to 92.8%. The figure specified in advance is the first, and the sink-free one is a secondary analysis.

Sparsity does not track agreement. Gemma 4 has the most concentrated attention (Gini 0.79) and the weakest agreement with its stated region (62%), while GLM-4.1V has the most spread attention (0.46) and 96% agreement. Coverage mostly restates the YES share. GLM's 54.6% coverage is low only because it answers NO more often; of the regions it states, 96% are supported.

The central cross-tabulation (§5.2) puts every scored explanation in one of four cells.

**Faithfulness × correctness.**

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

Faithful = blacking out the stated region flips the verdict. Because pooled black-out flips beat their floor in no model by the rule set in advance (above), "faithful" here is an upper bound on causal faithfulness. With faithful = attention-supported instead, nearly every explanation is "faithful": the two unfaithful cells together shrink to 0.2 to 8% for all Qwen and GLM tiers (Gemma 32%). The attentional criterion is that much weaker.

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

Stability ranges from 10% to 87%. Within Qwen2.5-VL, larger models are steadier (3B 10%, 7B 47%, 32B 73%), and Qwen3-VL reaches 87%. NO answers are less stable than YES answers in almost every model, because a NO is often a near miss that sampling tips to YES. For LLaVA-1.5 and Llama, the 5-reply majority overturns the greedy verdict 27% of the time, so their headline accuracy rests on the decoding choice.

Regions flicker (present in some replies, absent in others) on 15 to 40% of rows for the main box models. LLaVA-OneVision's stability run was halted by its quality guard: 17% of sampled replies were unreadable (echoed template, off-task text; none truncated). The stop is the result.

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

Most 7-12B models answer in 2 to 4 s on one A40, fast enough to check a camera frame every few seconds. The two strongest explainers are the most expensive. The 32B needs two GPUs and 3.5× the time. GLM is 5× slower with a long tail (p90 27 s), and 2.5% of its replies ran out of the 1,024-token budget mid-reasoning.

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

Blur is the hardest perturbation for every model except Molmo (63 to 78% survival, excluding the YES-biased Molmo and LLaVA-OV). Low light and contrast are mild (85 to 97%). Blur mostly removes evidence: for most models it turns YES into NO (YES-row survival 47 to 58% for 7B, Qwen3-VL, Gemma, MiniCPM, Llama, Qwen3.5). That is arguably the right response when the hazard becomes invisible.

There is no sign of a colour shortcut for PPE. If models detected missing hi-vis clothing by colour, removing colour would flip PPE YES verdicts, but 89 to 100% of them survive greyscale in every main model.

Survival must be read through the YES bias. Split by the baseline verdict (cross-model table 4), Molmo keeps 100% of YES verdicts under blur but 0% of its 32 NO verdicts (every one becomes YES), and InternVL keeps 91% of YES but only 38% of NO. Damage pushes these YES-biased models further towards YES. The high survival of Molmo and LLaVA-OV is a property of their bias and says little about their vision.

Occluding the hazard itself should change the answer, and it does. When the central block hides ≥ 10% of the annotated hazard, survival drops (e.g., Qwen3-VL 81.8% vs 100% when < 10% is hidden; GLM 71.2 vs 88.7). Llama is the exception (67.5 vs 64.6): its verdicts change about as often whatever is covered.

A surviving verdict can still come with a different explanation. Among verdicts that survive, the region moves by more than 10% of the image diagonal in 11 to 58% of cases, depending on model and perturbation (e.g., GLM blur 40.9%, low light 11.7%). Blur and occlusion move regions most.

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

Scale (3B → 7B → 32B) improves explanations (correct 25 → 34 → 48%) and stability (10 → 47 → 73%) but not judgement: specificity peaks at 7B. A newer generation of similar size (Qwen2.5-VL 7B → Qwen3-VL 8B) gives most of 32B's explanation quality (42%) and better stability (87%) at the 7B's cost. Precision matters for one rule. Going to 4-bit changes conditional explanation metrics by about 2 points but collapses rule_4 sensitivity (81 → 26%). float32 agrees with bfloat16 on 99.0% of verdicts, within run-to-run noise.

### 4.10 The reference standard (audits)

**The 100-image audit (adjudicated).**

| Measure | Value |
|---|---|
| Annotated violation not confirmed | 2.0% [0.0, 6.1] (1 of 49) |
| Unannotated violation the auditor sees | 6.4% [3.8, 9.4] (17 of 266; 9 of them rule_4) |
| "Can't tell" | 6.5% (22 of 337) |
| Images disagreeing with the annotation, reweighted to the corpus | **11.9% [5.2, 19.9]** |
| Annotated boxes on their hazard | 47 yes, 4 partly, 0 no (n = 51) |
| Hazard images with at least one unannotated violation | 11 of 50 |

**The rule_4 audit (adjudicated).**

| Measure | 4-bit, annotation → corrected | 16-bit, annotation → corrected |
|---|---|---|
| Sensitivity | 25.7 → 26.4 | 81.4 → 82.2 |
| Specificity | 80.6 → 84.1 | 45.1 → 58.1 |
| False alarm, compliant images | 6.4 → 4.6 | 31.2 → 20.3 |

Annotated violations are almost always real (48 of 49; 18 of 18 for rule_4), and the errors are omissions. About 80 real rule_4 violations sit among the 253 unannotated rule_4 sample rows, more than the 70 annotated in the whole dataset. The AI first reader errs one way. It over-calls rules that need 3-D judgement from a flat photo: excavator proximity foreshortened by the camera, and graded slopes read as drops. Every owner correction moved towards the annotation.

### 4.11 Breakdowns by rule and annotation grade

By rule, the primary view, the per-rule tables are in §4.2, §4.4 and §4.5, and all values are in cross-model table 9. rule_4 separates models most on sensitivity, gives the highest flip rates, and has most of the causal passes. rule_3 draws the most false alarms (specificity at most 12% for every model but GLM), the fewest correct explanations (1 to 17%), and the lowest attention-region agreement (32B 59.6% before sink removal; Gemma 39%). Because rule_3 is weak on almost every metric and carries a quarter of the macro weight, macro averages sit below pooled ones for correctness and detection-plus-correctness in most models.

By annotation grade (cross-model table 5), poor-info images draw fewer false alarms in almost every model. Specificity rises from rich to poor info by 9 to 17 points for every Qwen tier but the 3B, and for Gemma, InternVL, MiniCPM, LLaVA-1.5 and Llama (e.g., 7B 28.2% → 45.7%). It rises by only about 2 points for GLM and the 3B, and not at all for LLaVA-OneVision or Molmo. Sensitivity changes little, mostly slightly lower on poor-info images (7B 95.3% → 91.5%; Llama 88.7% → 82.3%).

Black-out flips are also more frequent on poor-info images (7B 21.2% → 38.7%; Qwen3-VL 13.9% → 30.9%). Floors tend to be lower there, but they rest on 2 to 203 rows per grade and their intervals are wide. The attention-supported share of stated regions does not depend on the grade (within 5 points). Together with the correctness paradox, this suggests that the models find poor-info images easier, and that the grade describes the annotation more than the photograph.

### 4.12 Headline summary table

The full table, every metric for all 14 tiers with symbols for not-applicable and small-n values, is `report/model_summary_table.pdf` (generated 2026-12-19). It is reproduced as Appendix C. **[fig]** Insert it here as Table 4.12.

## 5. Discussion

### 5.1 Answers to the research questions

**RQ1, correctness.** Explanations given on YES answers are correct in 7 to 44% of cases (macro over rules; 8 to 48% pooled), and the best model (GLM-4.1V macro, Qwen2.5-VL 32B pooled) is under half. Counted over every hazard question, a hazard is detected and correctly explained 7 to 43% of the time (macro), best for 32B. In most models the failure is location and not content. Models name the right hazard type 94 to 99% of the time, and their reasons reach the 0.60 similarity threshold in 53 to 70% of cases. The stated box overlaps the annotated one (IoU ≥ 0.3) in 13 to 70%. "Right answer, wrong reason" (a YES on a real hazard with an incorrect explanation) is 52 to 92% in every model.

**RQ2, faithfulness.** Two kinds of evidence disagree. By attention, models look where they say: attention favours the stated region on 88 to 98% of rows in four of five readable models. Causally, the verdict seldom depends on it. Pooled over rules, in no model does removing the region's pixels or tokens change the verdict more often than the same edit changes a NO answer, by the test specified in advance.

Rule by rule the test does detect reliance: plant proximity in Qwen2.5-VL 7B (16-bit and 4-bit) and fall protection in the 4-bit pass. GLM-4.1V comes closest pooled under black-out (intervals overlapping by 1.2 points). A direct difference test, a stated deviation, puts its flips 14.5 points above the floor, and it flips more than the reference in a paired test. Because the floor errs high (§3.8), the pooled negatives are conservative. The safest reading is that the stated region shows where the model looked, and does not show what decided the answer.

**RQ3, reliability.** Stability ranges from 10% to 87% unanimous. Within the Qwen2.5-VL family larger models are steadier, and NO answers are less stable than YES in almost every model. Verdicts mostly survive mild degradations (low light, contrast: 85 to 97%) and survive blur and occlusion less often, and there is no sign of a colour shortcut for PPE. Apparent robustness in YES-biased models is an artefact of the bias.

**RQ4, model choice.** No model wins on every metric, and paired tests separate every main model from the reference except Gemma 4. Scale improves explanations and stability but not judgement. A newer generation at the same size gets most of the benefit of scale. 4-bit quantisation is nearly free for the conditional explanation metrics but can wreck one rule (plant proximity). Tiled-image models (InternVL, MiniCPM, LLaVA-OV) are the weakest explainers: their boxes seldom match the hazard, and their verdicts show no dependence on them.

The reference standard itself (§3.9) is good but incomplete. Annotated violations are almost always real, and the errors are omissions, especially for plant proximity. About one image in eight disagrees with the annotation after audit. On the audit questions, correcting the reference raised the score of the more sensitive 7B tier (§4.2), so annotation omissions understate such models.

### 5.2 Faithfulness × correctness: right for the right reason?

The four cells of §4.5 give each model a profile.

| Profile | Meaning | Where it dominates |
|---|---|---|
| **Correct + faithful** | right for the right reason | at most 16–22% of explanations (GLM, 7B, Qwen3.5) |
| **Incorrect + faithful** | the model really used a region, but the wrong one: confidently wrong, the most dangerous profile | GLM (18.1%), 7B (11.9%) |
| **Correct + unfaithful** | the right region is named but the verdict does not depend on it: decorative but accurate | 32B (38.4%), Qwen3-VL (28.5%) |
| **Incorrect + unfaithful** | wrong and unused | the largest cell in every model; 88–89% for InternVL and MiniCPM |

Two observations matter for deployment. First, most of 32B's correct explanations are correct but unfaithful. It names the right place, but blacking that place out rarely changes its YES. That fits its YES bias (99.8% sensitivity, 15.8% specificity): a model that says YES regardless has little reason to change its answer when evidence is removed.

Second, GLM's profile is the most causal among the main models. Its verdicts depend on its regions more than the others' (paired test, §4.5), both when the region is right and when it is wrong. Its pooled flips clear the artefact floor by the difference test, though not by the stricter rule specified in advance. A supervisor would want this from an explainer. Even so, 60% of GLM's explanations are incorrect, more often on the wording of the reason (54% reach the similarity threshold) than on the box (70% overlap).

Because no model's pooled black-out flips beat their floor by the rule specified in advance, the "faithful" cells are upper bounds for every model. Gating the cross-tabulation by that rule would leave no model with a demonstrated faithful cell. The cells are kept to compare models' profiles and are not evidence of faithfulness.

### 5.3 Naming the hazard is not locating it

Every main model names the hazard type almost perfectly, and the reasons it writes are often roughly equivalent to the human's. A reader of the reply alone would find most explanations convincing. The sentence is the most plausible part of an explanation and the least checkable. A supervisor can verify the box at a glance, and in most models the box is the part that fails most often. Any deployment should therefore show the box with the sentence, and treat a reply whose box is implausible as unexplained.

### 5.4 The YES bias colours every other metric

The reason-first prompt (chosen for measurability, §3.4) and the models' own tendencies produce a strong YES bias, and it reaches the other metrics in four ways.

- Robustness: a model that always says YES survives every perturbation on YES rows, and damage pushes such models further towards YES (Molmo: 0% of NO verdicts survive blur).
- Explanation coverage: the share of supported explanations over all rows rises with the YES share. Attention-region agreement, computed over stated regions, does not.
- Faithfulness: a model that says YES regardless rarely flips when evidence is removed, which lowers its flip rate independently of how it uses regions.
- Correctness: it is computed only on YES answers, so a YES-biased model is scored on more rows. Those extra rows are not easier. On the rows a model scored but the 7B reference did not (the reference said NO or gave no box), correctness differs from the shared rows by −5 to +7 points, with every interval including zero (cross-model table 11). The unconditional "detected and correctly explained" figure (§4.4) and paired comparisons on rows both models scored remove the issue.

The study's rule about sensitivity and specificity therefore extends to the rest: **never read any metric of a model without its YES share.**

### 5.5 How far can the masking evidence be trusted?

Black-out is out-of-distribution. It flips 23 to 62% of NO answers to YES, presumably because a black rectangle looks like a hole, a shadow or an opening. Token removal avoids pixel artefacts but changes the sequence the model sees. Its floor was inflated until token positions were preserved (§3.11), and remains 23 to 44%.

Pooled, neither method beats its floor in any model by the rule specified in advance. Either the stated region truly does not drive the verdict, or the tests are too blunt to show it, since the floor errs high (§3.8). The rule answers the ambiguity conservatively: **no pooled claim of causal faithfulness for any model**, and per-rule claims for plant proximity in Qwen2.5-VL 7B (plus fall protection in the 4-bit). The difference test adds GLM pooled (+14.5 points) and fall protection for the 16-bit 7B. GLM's plant-proximity pass rests on 22 floor rows.

The placebo-mask control fixes the floor's three confounds. On the same YES rows, it masks a random region of the same size that overlaps neither the stated region nor any annotated hazard, and compares flips pair by pair (McNemar). If stated-region masks flip more often than placebo masks, the model relies on its region beyond the edit itself. It is the next analysis (§5.10). Other routes to a sharper test are inpainting the region with plausible background, counterfactual insertion (adding a hazard to a safe image), and per-model floors on matched rows.

Attention gives a consistent but weaker signal, and needs sink correction for some models (32B). It cannot be read at all for tiled models.

### 5.6 Design effects across models

Tiled-image models (InternVL, MiniCPM, LLaVA-OV) produce the weakest explanations, with low IoU and verdicts that ignore the box. Tiling may break the link between a coordinate on the full image and what each tile encodes; this is a hypothesis, not tested here. GLM, which reasons before answering, has the best balance of sensitivity and specificity, the best box overlap, and the verdicts most sensitive to their stated region among the main models. It pays for this with 5× the latency and 2.5% of replies running out of budget.

A point, as Molmo gives, is easier to state and to score than a box. But Molmo's verdicts are uninformative, so its points describe where a hazard would be and not whether there is one. Llama's cross-attention leaves no grid to read and no tokens to remove. Such models can only be judged on verdicts, which here were also the least able to survive degraded photographs and among the least stable. Gemma 4, with no separate encoder, writes the most human-like reasons in the roster but places its boxes worst among full-battery models, partly through a coordinate-order slip.

### 5.7 Practical implications for site use

None of these models is ready to raise alarms unsupervised, because at real hazard rates most alarms would be false (PPV 13 to 22%). As a triage aid, a high-sensitivity model with stable answers (Qwen3-VL: 99% sensitivity, 87% unanimous, 2 s) could pre-screen images for a human, if its false-alarm load is acceptable. As an explainer, GLM-4.1V has the most trustworthy profile (balanced verdicts, best boxes, verdicts most sensitive to masking its region), if 10 s per answer is acceptable.

Three practices follow for any deployment. Show the box and check it, because the sentence is persuasive and mostly on topic, while errors are visible in the box. Run the model several times, because disagreement among sampled replies is a cheap uncertainty signal; for LLaVA-1.5 and Llama the majority overturns the greedy answer in 27% of cases. Treat plant-proximity answers with extra care: it is the rule with the fewest examples, the most model disagreement, the strongest quantisation effect, and the most annotation omissions.

### 5.8 Limitations

The reference is imperfect. The annotation omits real violations (§4.10), 47% of images are self-graded "poor info", and we know of no published inter-annotator agreement. The audits used an AI first reader with one human adjudicator (the study owner), who reviewed only the 40 hardest images. The first reader's agreements with the annotation were never independently checked, and no inter-rater agreement can be reported. A second human rater on a subsample is planned. Two rules are also rare: rule_4 (70) and rule_2 (84) have wide intervals whatever the method.

The automatic correctness judge is weaker than an expert. The 0.60 similarity floor has not yet been validated against human judgement (planned: about 100 pairs), and hazard matching is near ceiling by construction. IoU ≥ 0.3 is permissive, and one model box is compared with possibly several annotated boxes. The faithfulness tests are blunt. Black-out and token removal both have large artefact floors, built on few rows and confounded upwards. Attention is correlational, and tiled and cross-attention models cannot be tested internally.

The study used one prompt, one format and one language. Results may change with prompt wording, answer order or format, and the reason-first order deliberately trades specificity for measurability. All main metrics use greedy decoding, not vendor defaults (beam search, sampling). Four deviations are on record: GLM's 1,024-token budget, LLaVA-1.5's padded square, Gemma's mixed coordinate order kept as error, and the secondary sink-free scores.

The scope is zero-shot, with no fine-tuning, on open models only, and in 16-bit for 13 of 14 models. All images come from one dataset of Chinese construction sites. Whether the results hold for other regions, camera set-ups or video is untested.

### 5.9 Checked against the falsification criteria stated in advance

Before any results, the architecture document listed outcomes that would falsify the premise that *question-answering models give explanations good enough to audit* (arch doc §10.4).

| Criterion (stated in advance) | Result | Verdict |
|---|---|---|
| Explanation correctness below ~0.4 for **every** model | macro: GLM 44.2%, 32B 42.8% and Qwen3.5 (appendix) 42.2% above; all others below (pooled: 32B 47.6%, Qwen3-VL 42.0% and Qwen3.5 41.7% above) | **not met** (narrowly) |
| Token-removal flip rates near zero (explanations decorative) | 5–20%, not near zero, but never above their artefact floor | **ambiguous**; in spirit, met |
| Right-answer-wrong-reason rate above ~0.4 | 52–92% in **every** model | **met**, but see note |
| Greyscale collapses PPE detection everywhere | 89–100% of PPE YES verdicts survive | **not met** |

The first and third criteria measure the same quantity. Right answer, wrong reason is defined as 1 − correct on the same rows, so "above 0.4" means "correct below 0.6". The third criterion is the first at a looser cut, and it is met because no model reaches 60% correct explanations. Read together, they say that no model's explanations are correct as often as 60% of the time, and that only two main models and one appendix model reach 40% (macro).

By the study's own standard, any criterion met falsifies the premise, so **the premise is falsified for every model**, while correctness alone clears the stricter 0.4 bar narrowly for two main models and one appendix model. Current open VLMs give explanations that are plausible, mostly on topic and attended to. They are too often misplaced, and too seldom causally used, to be audited as they stand.

### 5.10 Future work

1. Placebo-mask control (next; advisor review 2026-12-21): mask a random same-size region on the same YES rows and compare pair by pair with stated-region masks, for every model that gives boxes. It removes the floor's three confounds. It should also settle GLM-4.1V, whose pooled flips miss the rule specified in advance by 1.2 points on a 44-row floor.
2. Validation of the judges: human judgement on about 100 reason pairs against the 0.60 similarity floor, and a second human rater for the audit subsample (Cohen's κ).
3. Sharper faithfulness tests: inpainting instead of black-out, counterfactual insertion (sufficiency), and floors matched per rule and region size.
4. A stronger correctness judge: expert review of a stratified sample, and agreement between it and the automatic score.
5. The poor-info paradox (§4.4, §4.11): reason length and box size do not explain it, so the two grades' photographs should be inspected for what distinguishes them.
6. Prompt sensitivity: answer-first vs reason-first across models, asking for several regions, and asking in each vendor's native grounding format.
7. Quantisation arms: 8-bit, then 4-bit, for every roster model (paused by decision).
8. Closed models (GPT-4o, Gemini) on verdicts and boxes, if cost and data-sharing allow.
9. Fine-tuning a small model on the training split, to see whether explanations become more faithful as well as more accurate.

## 6. Conclusion

Fourteen open vision-language models were asked the same safety questions about the same construction-site photographs, and every answer was scored on seven explainability metrics through one harness. The models are good at sounding right. They name the right hazard almost every time, often write reasons close to a human's, and mostly look at the region they claim. They are poor at being checkably right. Most say YES too readily, fewer than half of any model's explanations are fully correct, and the verdict does not demonstrably depend on the region they cite, outside plant proximity (and, in 4-bit, fall protection) in one model.

These results have a consequence for how such models are evaluated. Fluent reasons and attention maps both make these models look more trustworthy than box overlap and masking show them to be. An evaluation for site use should therefore test the location and the causal role of an explanation, per hazard rule, and report both beside the share of YES answers. The choice of model depends on the use. GLM-4.1V comes closest to a trustworthy explainer, as a balanced judge whose verdicts react to its regions more than any other main model's, while Qwen2.5-VL 32B detects and correctly explains the most hazards overall. The placebo-mask control is the next step, because it decides how much of the remaining doubt about faithfulness belongs to the models and how much to the test.

## References

- Adil, M., Lee, G., Gonzalez, V. A., & Mei, Q. (2025). Using vision language models for safety hazard identification in construction. arXiv:2504.09083.
- Adil, M., Ahmed, M., Aqib, M., Gonzalez, V. A., Lee, G., & Mei, Q. (2026). Integration of object detection and small VLMs for construction safety hazard identification. arXiv:2604.05210.
- Agarwal, C., Tanneru, S. H., & Lakkaraju, H. (2024). Faithfulness vs. plausibility: On the (un)reliability of explanations from large language models. arXiv:2402.04614.
- Arreche, O., Guntur, T. R., Roberts, J. W., & Abdallah, M. (2024). E-XAI: Evaluating black-box explainable AI frameworks for network intrusion detection. *IEEE Access*, 12. doi:10.1109/ACCESS.2024.3365140.
- BLS (2025). Fatal falls in the construction industry in 2023. *The Economics Daily*, US Bureau of Labor Statistics, 9 May 2025. <https://www.bls.gov/opub/ted/2025/fatal-falls-in-the-construction-industry-in-2023.htm>.
- Brown, S., Harris, W., Brooks, R. D., & Dong, X. S. (2021). Fatal injury trends in the construction industry. CPWR Data Bulletin, February 2021. <https://stacks.cdc.gov/view/cdc/115527>.
- Chen, X., & Zou, Z. (2025). Are large pre-trained vision language models effective construction safety inspectors? arXiv:2508.11011. doi:10.1017/dce.2026.10044.
- Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2023). Vision transformers need registers. arXiv:2309.16588.
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A benchmark to evaluate rationalized NLP models. arXiv:1911.03429.
- Hooker, S., Erhan, D., Kindermans, P.-J., & Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. arXiv:1806.10758.
- Jacovi, A., & Goldberg, Y. (2020). Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness? arXiv:2004.03685.
- Jain, S., & Wallace, B. C. (2019). Attention is not explanation. arXiv:1902.10186.
- Sahraoui, I. (2025). Automated hazard detection in construction sites using large language and vision-language models. Master's thesis. arXiv:2511.15720.
- Tomašević, A., Cvetković, D., Major, S., Maletić, S., Anđelković, M., Vranić, A., Stupovski, B., Vudragović, D., Bogojević, A., & Mitrović Dankulov, M. (2025). Towards operational validation of LLM-agent social simulations: A replicated study of a Reddit-like technology forum. arXiv:2508.21740 (version 3, 2026, supplement S4).
- Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. *EMNLP-IJCNLP 2019*, 11-20. doi:10.18653/v1/D19-1002.
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). Efficient streaming language models with attention sinks. arXiv:2309.17453.
- Zhao, H., Chen, H., Yang, F., Liu, N., Deng, H., Cai, H., Wang, S., Yin, D., & Du, M. (2023). Explainability for large language models: A survey. arXiv:2309.01029.
- Zhou, X. (2026). Co-occurrence priors override visual spatial evidence: Understanding false alarms in vision-language models for construction struck-by hazard detection. arXiv:2611.04112.

## Appendices

- Appendix A, prompts and parser: the four questions, the response format, the per-convention REGION lines (`src/xai_vlm/rules.py`), and the strict/lenient parser rules (`src/xai_vlm/parsing.py`).
- Appendix B, model adapters: per family, the loader, chat template, coordinate conversion, attention read-out, token removal and known quirks (`src/xai_vlm/backends/families.py`; chapters s2_9 to s2_13), with box-convention checks per model.
- Appendix C, full results: `report/model_summary_table.pdf`; per-tier reports `results/scholar-a40-rf/report_<tier>.txt`; cross-model tables `results/scholar-a40-rf/cross_model_tables.txt` (`scripts/25_cross_model.py`).
- Appendix D, Stage 0 sheets: `results/scholar-a40-rf/stage0_feasibility_<tier>.csv` and job logs.
- Appendix E, audit protocol: draw, labelling page, first-reader answers committed before the reveal, owner review, and adjudication scripts 12 to 19 (chapters s2_6, s2_7).
- Appendix F, reproducibility: commits, pinned model revisions (`requirements/models.lock`), environment freezes (`requirements/envA.freeze.txt`, `envB.freeze.txt`), sample SHA-256, job IDs (engineering log), and data-file checksums.
- Appendix G, superseded results: pre-fix values for the coordinate frame (s2_8), token positions (s2_11) and the ablation-based completeness (s2_3), kept for comparison.
- Appendix H, engineering log: `report/log/main.pdf`, 13 chapters, one per phase, each with goal, what was done, results, problems, standard vs non-standard choices, and implications.
