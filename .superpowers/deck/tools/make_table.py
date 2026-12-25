"""One summary table of every Study 2 model and metric, as a standalone HTML page."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
M = json.load(open(HERE / "metrics.json"))
OUT = Path(sys.argv[1])

# Positions-preserved token ablation for the Qwen2.5-VL tiers (chapter s2_11): (flip, floor, floor n).
TOK_FIXED = {"qwen3b-bf16": (12.4, 44.4), "qwen7b-4bit": (17.8, 23.9),
             "qwen7b-bf16": (20.1, 32.5), "qwen32b-bf16": (8.6, 35.9)}

GROUPS = [
    ("Full battery", "attention read from the model", [
        ("qwen7b-bf16", "Qwen2.5-VL 7B", "16-bit"), ("qwen32b-bf16", "Qwen2.5-VL 32B", "16-bit"),
        ("qwen3vl-8b", "Qwen3-VL 8B", "16-bit"),
        ("glm41v-9b", "GLM-4.1V 9B Thinking", "16-bit"), ("gemma4-12b", "Gemma 4 12B", "16-bit")]),
    ("Box only", "tiled image, no single attention grid", [
        ("internvl35-8b", "InternVL3.5 8B", "16-bit"), ("minicpmv45-8b", "MiniCPM-V 4.5 8B", "16-bit"),
        ("llavaov-7b", "LLaVA-OneVision 7B", "16-bit")]),
    ("Point only", "a point instead of a box", [("molmo-7b", "Molmo-7B-D", "16-bit")]),
    ("Verdict only", "no region in the reply", [
        ("llava15-13b", "LLaVA-1.5 13B", "16-bit"), ("llama32v-11b", "Llama 3.2 Vision 11B", "16-bit")]),
]
APPENDIX = [
    ("Full battery", "attention read from the model", [
        ("qwen3b-bf16", "Qwen2.5-VL 3B", "16-bit"), ("qwen7b-4bit", "Qwen2.5-VL 7B", "4-bit"),
        ("qwen35-9b", "Qwen3.5 9B", "16-bit")]),
]
NA, NC, FEW = "—", "·", 50   # not applicable, not computed, threshold for the small-sample mark


def v(d, key, nkey=None):
    if key not in d:
        return None
    n = d.get(nkey or f"{key}_n", FEW)
    return f"{d[key]:.1f}" + ("<sup>†</sup>" if n < FEW else "")


def row(kind, mid, name, prec):
    d = M[mid]
    full, verdict, point = kind == "Full battery", kind == "Verdict only", kind == "Point only"
    c = [v(d, "sens"), v(d, "spec"), v(d, "yes"), v(d, "parse")]
    # 1 descriptive accuracy
    if verdict or point:
        c += [NA] * 4
    else:
        c += [v(d, "flip_black"), v(d, "floor_black")]
        if mid in TOK_FIXED:
            c += [f"{x:.1f}" for x in TOK_FIXED[mid]]
        elif "flip_tok" in d:
            c += [v(d, "flip_tok"), v(d, "floor_tok")]
        else:
            c += [NA, NA]
    # 2 sparsity
    c += [v(d, "attn"), v(d, "attn_sinkfree") or NC] if full else [NA, NA]
    # 3 stability
    if "unan" not in d:
        c.append('<td colspan="4" class="span">halted: 17% of replies unreadable</td>')
    else:
        c += [v(d, "unan"), v(d, "overturn"), NA if verdict or point else v(d, "flicker"), v(d, "unread")]
    # 4 efficiency
    c.append(f"{d['lat']:.2f}")
    # 5 robustness
    if "blur" in d:
        c += [v(d, k) for k in ("blur", "low_light", "occl", "contrast", "desat")]
    else:
        c.append('<td colspan="5" class="span">running on Scholar</td>')
    # 6 completeness
    c += [v(d, "supported"), v(d, "weak"), v(d, "lift")] if full else [NA] * 3
    # 7 correctness
    if point:
        c += [NA, NC, NC, NA, v(d, "pib"), NA, f"{d['pib_n']:,}"]
    else:
        c += [v(d, "expl"), v(d, "haz"), v(d, "sim"), v(d, "iou")] if not verdict else [NA] * 4
        c += [NA, v(d, "noreg_yes"), f"{d['expl_n']:,}" if "expl_n" in d else NA]
    cells, col = "", 0
    for x in c:
        if x.startswith("<td"):   # a colspan cell starts its group
            cells += x.replace('class="span"', 'class="span first"')
            col += int(x.split('colspan="')[1].split('"')[0])
            continue
        cls = " ".join(k for k, on in (("na", x in (NA, NC)), ("first", col in STARTS)) if on)
        cells += f'<td{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>{x}</td>'
        col += 1
    assert col == NCOL - 1, (mid, col)
    return f'<tr><th scope="row">{name}<span class="p">{prec}</span></th>{cells}</tr>'


HEAD = [("Verdicts", ["Sens.", "Spec.", "Says YES", "Parsed"]),
        ("1 Descriptive accuracy", ["Box masked", "Floor", "Tokens removed", "Floor"]),
        ("2 Attention–region agreement", ["Attn &gt; area", "Sink-free"]),
        ("3 Stability", ["Unan&shy;imous", "Over&shy;turned", "Region flicker", "Unread&shy;able"]),
        ("4 Efficiency", ["s / call"]),
        ("5 Robustness", ["Blur", "Low light", "Occlu&shy;sion", "Con&shy;trast", "Grey"]),
        ("6 Explanation coverage", ["Sup&shy;ported", "Weak", "Lift ≥ 2×"]),
        ("7 Correctness", ["Correct", "Hazard", "Reason sim.", "IoU ≥ 0.3", "Point in box", "YES, no box", "n"])]
NCOL = 1 + sum(len(s) for _, s in HEAD)
STARTS = {sum(len(s) for _, s in HEAD[:i]) for i in range(len(HEAD))}

top = '<th rowspan="2" class="mh" scope="col">Model</th>' + "".join(
    f'<th colspan="{len(s)}" class="g" scope="colgroup">{g}</th>' for g, s in HEAD)
sub = "".join(f'<th scope="col"{" class=gs" if i == 0 else ""}>{h}</th>'
              for _, s in HEAD for i, h in enumerate(s))


def tbody(groups):
    out = ""
    for g, why, ms in groups:
        out += f'<tr class="grp"><th colspan="{NCOL}" scope="rowgroup">{g} <span>({why})</span></th></tr>'
        out += "".join(row(g, *m) for m in ms)
    return out


body, appx = tbody(GROUPS), tbody(APPENDIX)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study 2 model results</title>
<meta name="claude:search" content="A single academic results table comparing eleven vision-language models, plus an appendix of three more, on construction-site safety questions. Rows are models grouped by capability tier; columns are verdict accuracy and seven explainability metrics, each with all of its sub-values. Typeset like a journal table with booktabs rules on white.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a results table for a paper or an advisor meeting
   IDEA the main results table of a journal article, booktabs rules, caption above, notes below
   PICTURE the table itself
   COLOUR white ground, near-black ink, one sober blue for group headings
   TYPE Source Serif 4 throughout, tabular figures
   LAYOUT caption, then the table full width in its own scroller; notes under it */
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#15171a);--ink:light-dark(#16181b,#e7e9ec);--mute:light-dark(#5b6168,#9aa1a9);--rule:light-dark(#16181b,#e7e9ec);--hair:light-dark(#d4d7db,#3a3e44);--blue:light-dark(#1f4e8c,#8fb4e6);--tint:light-dark(#f4f6f9,#1c1f23)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 "Source Serif 4",Georgia,"Times New Roman",serif;overflow-x:clip}}
main{{max-width:2000px;margin:0 auto;padding:clamp(24px,4vw,56px) max(3vw,16px)}}
h1{{font-size:clamp(26px,3vw,34px);line-height:1.1;font-weight:600;margin:0 0 6px;letter-spacing:-.01em}}
.cap{{margin:0 0 20px;max-width:110ch;color:var(--ink)}}
.cap b{{font-weight:600}}
.cap2{{margin-top:36px}}
.scroll{{overflow-x:auto;border-top:2px solid var(--rule);border-bottom:2px solid var(--rule)}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums lining-nums}}
th,td{{padding:5px 5px;text-align:right;white-space:nowrap}}
thead th{{font-weight:600;vertical-align:bottom}}
th.g{{text-align:center;white-space:normal;line-height:1.2;border-bottom:1px solid var(--rule);padding-top:9px}}
thead tr:last-child th{{border-bottom:1px solid var(--rule);font-weight:400;color:var(--mute);white-space:normal;line-height:1.2;min-width:3.4em;max-width:5.5em;hyphens:manual}}
th.mh{{text-align:left;border-bottom:1px solid var(--rule)}}
.g+.g,.gs,td.first{{border-left:1px solid var(--hair)}}
tbody th{{text-align:left;font-weight:400}}
.p{{color:var(--mute);margin-left:.45em;font-size:.92em}}
tr.grp th{{text-align:left;color:var(--blue);font-weight:600;font-style:italic;padding-top:12px;border-top:1px solid var(--hair)}}
tr.grp span{{font-weight:400;color:var(--mute)}}
tbody tr:not(.grp):hover{{background:var(--tint)}}
td.na{{color:var(--mute)}}
td.span{{text-align:center;font-style:italic;color:var(--mute)}}
sup{{font-size:.7em;line-height:0;margin-left:1px}}
th[scope=row],th.mh{{position:sticky;left:0;background:var(--bg);z-index:1}}
tbody tr:not(.grp):hover th{{background:var(--tint)}}
.notes{{margin:14px 0 0;font-size:14px;color:var(--mute);max-width:150ch;line-height:1.5}}
.notes p{{margin:0 0 4px}}
.notes i{{color:var(--ink)}}
@page{{size:A3 landscape;margin:12mm}}
@media print{{main{{max-width:none;padding:0}}.scroll{{overflow:visible}}table{{font-size:10px}}th[scope=row],th.mh{{position:static}}.notes{{max-width:none}}}}
@media(max-width:600px){{table{{font-size:13px}}th,td{{padding:5px 5px}}.p{{display:block;margin:0}}}}
</style>
</head>
<body>
<main>
<h1>Study 2 model results</h1>
<p class="cap"><b>Table 1.</b> Verdict accuracy and the seven explainability metrics for eleven vision–language models answering construction-site safety questions (3,882 question–image pairs over 2,556 images, four hazard rules). Values are percentages unless marked.</p>
<div class="scroll">
<table>
<thead><tr>{top}</tr><tr>{sub}</tr></thead>
<tbody>{body}</tbody>
</table>
</div>
<p class="cap cap2"><b>Table 2 (appendix).</b> Three further Qwen variants, same columns: the 3B end of the size range, the 7B compressed to 4-bit, and Qwen3.5 9B, whose attention is read from 8 of its 32 layers.</p>
<div class="scroll">
<table>
<thead><tr>{top}</tr><tr>{sub}</tr></thead>
<tbody>{appx}</tbody>
</table>
</div>
<div class="notes">
<p><i>Symbols.</i> — not applicable to the tier; · not computed; <sup>†</sup> fewer than {FEW} rows behind the value.</p>
<p><i>Columns.</i> Sens./Spec.: sensitivity and specificity of the YES/NO verdict. Box masked, Tokens removed: verdict flips when the stated region is blacked out or its image tokens are deleted; Floor: NO→YES flip rate under the same edit. Attn &gt; area: attention inside the region exceeds the region’s share of the image; Sink-free: the same with attention-sink cells removed. Unanimous, Overturned: five sampled reruns all agree, and their majority differs from the first answer. s / call: median seconds per answer on one A40 (Qwen2.5-VL 32B on two). Robustness: verdict unchanged under each perturbation. Supported, Weak: share of all questions with a region that attention does or does not back (explanation coverage); Lift ≥ 2×: attention mass at least twice the region’s area share. Correct: reason similar (≥ 0.60), hazard matched and IoU ≥ 0.3, over n YES answers on hazard images; Point in box: the stated point lies inside the annotated box (Molmo; a point fixed at the image centre scores 18.0% on the same rows). YES, no box: YES answers without a region.</p>
<p><i>Source.</i> results/scholar-a40-rf; Qwen2.5-VL token-removal values from the positions-preserved rerun. Generated <span style="white-space:nowrap">2026-12-13</span>.</p>
</div>
</main>
</body>
</html>
"""
OUT.write_text(html, encoding="utf-8")
print("wrote", OUT, NCOL, "columns")
