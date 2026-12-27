# Study 2 report: changes from draft v0.2 to v0.3

2026-12-27. v0.2 is unchanged (`study2_report.md`, `paper/study2_report.pdf`). v0.3 is `study2_report_v0.3.md` and `paper/study2_report_v0.3.pdf`.

No result changed. Every number in v0.2 is still in v0.3, no number was added, and the result tables were copied by script. Four table cells changed wording: the one in item 4 below, and three under "Wording and layout". Elsewhere in tables only en dashes between words and the style of "e.g.," changed.

## Corrections of substance, please confirm

In each case v0.2 said something that its own tables, or the cited source, contradict.

1. §2.4, the dataset paper. v0.2 said Chen & Zou measured "accuracy only, no test of explanations". The paper does score the stated reasons (0 to 6, with a Llama 3 judge) and the violation boxes (IoU). It does not test faithfulness. The text now says so, and the gap is narrowed to "none of the construction studies above, as far as we have found, tests whether a VLM's safety explanation is faithful as well as correct".
2. §6. v0.2 said at most half of the models' explanations "put the box in the right place". Table §4.4 shows 56 to 70% for four main models. The figure that stays under half is fully correct explanations, so the sentence now says that.
3. §4.4, §5.1, §5.3 and the Figure 6 caption. v0.2 called the box the binding constraint for the models in general. That holds for five of the seven main models with enough rows. GLM-4.1V and Qwen3-VL fail more often on the similarity of the reason.
4. §5.2 table. "Incorrect + unfaithful" was "the majority in every model". It is 42.1% for GLM, 49.8% for 32B and 48.0% for Qwen3.5, so it now reads "the largest cell in every model".
5. §5.1, RQ2. v0.2 said masking changes the verdict less often than the floor in every model. GLM (37.2 vs 22.7) and the 7B 4-bit (25.8 vs 24.4) are above it without passing the test. It now says no model passes.
6. §4.4, false alarms. "Every model that gives regions" gives one on 94 to 100% of false alarms: the 3B gives 77.6%, so it is now named as the exception.
7. §4.8 and the Figure 9 caption. Blur is the hardest perturbation for every model except Molmo (blur 96.1, occlusion 95.1).
8. §4.6 and §5.1. "Newer and larger models are steadier" now covers only size within Qwen2.5-VL, because Qwen3.5 (68.1) is less stable than Qwen3-VL (87.1).
9. Narrower scope words:
   - the runs are 16-bit "except for one 4-bit appendix variant";
   - "metric thresholds" were set in advance, since the latency ceiling changed;
   - rule_3 specificity is "at most 12%", since the 3B is at 12.0;
   - 4-bit is nearly free only for the conditional explanation metrics, since detected-and-correct falls from 28.9 to 19.5 (macro);
   - GLM is the most sensitive to its region "among the main models";
   - "no OSHA interpretation" and "no inter-annotator agreement is published" became "we found no" and "we know of no".
10. §6 has a new second paragraph on what the results mean for evaluating such models. It uses only results already in the report, but the interpretation is new.

## For the author to supply or decide

- §5.9 table, first row: "all others below" is true of the main roster only. Qwen3.5 (appendix) is at 42.2% macro. The table was left as it was.
- §1.1: the "one in five" share is supported by press reports of 2023 BLS data (1,075 of 5,283 deaths, all workers). The private-industry share still needs the BLS table. No source was found for PPE failures as a dominant cause of death, so that part of the sentence may need to go.
- §3.8: no source yet for 0.60 as a common MiniLM paraphrase threshold.
- §2.3: the first **[cite]** (post-hoc methods) names no paper.
- §1.4: the release plan **[?]** is open.
- The placebo-mask pilot (32 rows, one model) is not in the report, which still calls the control the next analysis.
- §4.10 could cite the dataset paper's human baseline. Its human participants also missed violations: their recall was 66.6% for PPE and 65.4% for plant proximity, below their precision (95.6% and 81.0%).

## Citations checked

The markers are unchanged in the text. Title and authors were confirmed for these:

| Marker | Work |
|---|---|
| Chen & Zou | Are Large Pre-trained Vision Language Models Effective Construction Safety Inspectors? arXiv 2508.11011 (evaluation sections read) |
| Sahraoui | Automated Hazard Detection in Construction Sites Using Large Language and Vision-Language Models, arXiv 2511.15720 (listing only; a master's thesis) |
| Adil et al. 2025 | arXiv 2504.09083 (listing only): GPT-4o, Gemini, Llama 3.2, InternVL2 |
| Adil et al. 2026 | Integration of Object Detection and Small VLMs for Construction Safety Hazard Identification, arXiv 2604.05210 (abstract only): Gemma-3 4B, Qwen3-VL 2B/4B, InternVL-3 1B/2B. It also scores explanation text (BERTScore) |
| Arreche et al. 2024 | E-XAI: Evaluating Black-Box Explainable AI Frameworks for Network Intrusion Detection, IEEE Access, doi 10.1109/ACCESS.2024.3365140 (listing only; the definitions in the §3.8 table were not checked against it) |
| Jacovi & Goldberg 2020 | Towards Faithfully Interpretable NLP Systems, arXiv 2004.03685 |
| DeYoung et al. 2020 | ERASER, arXiv 1911.03429 |
| Hooker et al. 2019 | A Benchmark for Interpretability Methods in Deep Neural Networks, arXiv 1806.10758 |
| Jain & Wallace 2019 | Attention is not Explanation, arXiv 1902.10186 |
| Xiao et al. 2023 | Efficient Streaming Language Models with Attention Sinks, arXiv 2309.17453 |
| Darcet et al. 2023 | Vision Transformers Need Registers, arXiv 2309.16588 |

For the last six, only the title and authors were checked. Not confirmed: Wiegreffe & Pinter 2019 (not found in the index used) and OSHA Subpart E and Subpart P. The text of 1926.501(b)(1) and (b)(7) was found and matches. (b)(7) covers wells, pits, shafts and similar excavations 6 ft or more deep.

## Wording and layout

- The abstract went from 491 to 282 words. Its GLM difference-test, greyscale, token-removal and "detected and correct" figures are now only in the body.
- 151 bullets that began with a bold label became paragraphs or plain lists. Section numbers are the same, so §-references still work.
- En dashes in prose became hyphens or "to". Sentences over 35 words were split.
- §1.2 has a new title. The roadmap is one sentence. Repeated explanations of the artefact floor now point to §3.8.
- Future work puts the placebo-mask control first.
- "§5.5 audit" is now "100-image audit", because it pointed to the architecture document and clashed with this report's §5.5. This and the two audit table headers changed table cells in §2.6 and §4.10.
- `paper/build.sh` takes the report name, and the PDF reads its version and date from the draft line. Four figure captions were edited to match the text.
