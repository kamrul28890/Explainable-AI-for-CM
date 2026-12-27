# Study 2 report: changes from draft v0.3 to v0.4

2026-12-27. v0.3 is unchanged (`study2_report_v0.3.md`). v0.4 is `study2_report_v0.4.md` and `paper/study2_report_v0.4.pdf`.

Every claim that v0.3 marked or listed as unsupported was checked against a source. It was kept where the source supports it, corrected where the source says something narrower, and removed where nothing was found. No result of this study changed. The new numbers are the cited accident statistics, the benchmark calibration, the 355 scene pairs of Zhou (2026) and two Qwen3.5 values already in Table §4.4.

## Removed: no source found

| Where | Claim removed |
|---|---|
| §1.1 | PPE failures are among the dominant causes of construction deaths |
| §1.1 | Cameras are now cheap and common on sites |
| §1.1 | A safety officer walks the site "at intervals and cannot watch every worker" (replaced by what Chen & Zou say) |
| §3.8, §3.10 | 0.60 is a "common" or "standard" paraphrase threshold for MiniLM encoders |
| §3.8 table, M6 row | E-XAI completeness covers "the evidence that matters" |
| §2.3 | Removing evidence is "the standard" causal test |
| §2.3 | A self-explanation "is written to read well" (replaced by what Agarwal et al. say) |

## Corrected to what the source says

| Where | v0.3 | v0.4 | Source |
|---|---|---|---|
| §1.1 | one in five worker deaths "in private industry" | one in five of all workplace deaths (20.8%, 2023); 38.5% of them falls, slips and trips | BLS 2025 |
| §1.1 | falls and struck-by "dominate the causes" | 36.4% and 15.4% of construction deaths in 2019 | Brown et al. 2021 (CPWR) |
| §2.1, rule_4 | "struck-by provisions; no single numeric rule" | 1926.602(a)(9)(ii), which gives no distance | regulation text |
| §3.8 | 0.60 as a paraphrase threshold | 0.60 marks rough equivalence for this encoder | Tomašević et al. 2025, supplement S4 (same model, all-MiniLM-L6-v2) |
| §5.3 | reasons are "often close paraphrases" of the human's | "often roughly equivalent", to match the row above | follows from §3.8 |
| §5.9 | only GLM and 32B pass 0.4 | Qwen3.5 (appendix) passes too: 42.2% macro, 41.7% pooled. The verdict "not met" stands | `cross_model_tables.txt` |

## Kept, now with a full reference

- All other **[cite]** markers are replaced by citations, and a reference list precedes the appendices. Each work supports its sentence, checked in the abstract or the text.
- The unnamed **[cite]** for post-hoc methods is Zhao et al. 2023, §3.1.
- Adil et al. 2025 and 2026 are now described separately, with the models each one tested.
- §1.4, contribution 6: the repository is public and holds the code, per-row results and job logs, so the **[?]** is gone and the address is given. The author chose CC BY 4.0 for the repository; the dataset's photographs and annotations stay under its own CC BY-NC 4.0.
- The gap statement in §2.4 stands. Neither Adil paper contains the word "faithful".

## Added

- §2.4: Zhou (2026), arXiv 2611.04112, the closest related work found. It uses the same dataset and two related models, and asks what drives false struck-by alarms. It does not test stated explanations.

## For the author to decide

- The comment in `src/xai_vlm/metrics/correctness.py` (line 18) and the design document still call 0.60 a standard paraphrase floor. They record what was believed when the threshold was fixed, so they were left alone.
- The placebo-mask pilot (32 rows, one model) is still not in the report.
