"""Generate the Study 2 progress deck (Slides type files) from the extracted metrics."""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent   # .superpowers/deck: project/ is what gets published
SL = ROOT / "project" / "slides"
SL.mkdir(parents=True, exist_ok=True)
M = json.load(open(HERE / "metrics.json"))

# Corrected (positions-preserved) token ablation for the Qwen2.5-VL tiers, chapter s2_11.
TOKENS_FIXED = {"qwen3b-bf16": (12.4, 44.4), "qwen7b-4bit": (17.8, 23.9),
                "qwen7b-bf16": (20.1, 32.5), "qwen32b-bf16": (8.6, 35.9)}


def f(x):
    return f"{x:.1f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def p(x):
    return f"{f(x)}%"


# ------------------------------------------------------------------ models
MODELS = [
    dict(appendix=True, id="qwen3b-bf16", name="Qwen2.5-VL 3B", sub="Alibaba · 3B · 16-bit", kind="full", bullets=[
        "Says YES to 85% of questions: it raises a false alarm on 85% of safe images (specificity 12%).",
        "No box on 30% of its YES answers, and only 1 in 4 explanations is fully correct.",
        "The least stable model: 5 reruns of the same question all agree on only 10% of rows.",
        "Where it does give a box, its attention lands there (98%): it looks where it points.",
        "Takeaway: at 3B the model is too small and too erratic to explain reliably."]),
    dict(appendix=True, id="qwen7b-4bit", name="Qwen2.5-VL 7B (4-bit)", sub="Alibaba · 7B · 4-bit, the original primary model", kind="full", bullets=[
        "The study’s first model. A coordinate bug we found and fixed raised its correct explanations from 2.4% to 31.6%.",
        "Blacking out its box flips the verdict 25.8% of the time, about as often as the same edit flips a NO answer to YES (24.4%): no evidence its box drives the answer.",
        "4-bit compression costs one rule badly: excavator-zone sensitivity is 26% (81% at 16-bit).",
        "Half its answers (52%) are unanimous over 5 reruns.",
        "Takeaway: usable baseline, but its explanations cannot be shown to be faithful."]),
    dict(id="qwen7b-bf16", name="Qwen2.5-VL 7B", sub="Alibaba · 7B · 16-bit · the reference model", kind="full", bullets=[
        "The reference model: the size (32B) and generation (Qwen3-VL) comparisons are both made against it.",
        "Says YES to 74% of questions: specificity 36.0%, so about 2 in 3 safe images raise an alarm.",
        "One explanation in three is fully correct (33.8%); 47% of its answers are unanimous over 5 reruns.",
        "Blacking out the box flips 27.9%, below the 33.8% floor: the box is not shown to matter.",
        "A 32-bit check agreed with its verdicts on 99% of rows; the 4-bit version is in the appendix."]),
    dict(id="qwen32b-bf16", name="Qwen2.5-VL 32B", sub="Alibaba · 32B · 16-bit on two GPUs", kind="full", bullets=[
        "Best explainer of the Qwen2.5 family: 47.6% of explanations fully correct, box overlap 65%.",
        "Also the strongest YES bias: specificity 15.8%, so 84% of safe images raise an alarm.",
        "An ‘attention sink’ (fixed grid cells soaking up attention) hid its grounding: 87.8% → 97.0% once removed.",
        "Most stable Qwen2.5 model (73% unanimous), but 3.5× slower (7.1 s per call).",
        "Takeaway: size buys better explanations, not better judgement of safe scenes."]),
    dict(id="qwen3vl-8b", name="Qwen3-VL 8B", sub="Alibaba · 8B · 16-bit · next generation", kind="full", bullets=[
        "Explains almost as well as the 32B (42.0% correct) at a third of the cost (2.1 s per call).",
        "The most stable model tested: 87% of rows unanimous over 5 reruns.",
        "YES bias persists into the new generation: specificity 28.9%.",
        "Removing the box’s image tokens flips only 5% of verdicts: the answer barely depends on that area.",
        "Takeaway: best value so far for explanation quality per second."]),
    dict(appendix=True, id="qwen35-9b", name="Qwen3.5 9B", sub="Alibaba · 9B · 16-bit · newest Qwen, reasoning switched off", kind="full", bullets=[
        "Explains as well as Qwen3-VL (41.7% correct, same 65% box overlap).",
        "Best specificity of the Qwen3 generation (35.2%), still 2 false alarms in 3 safe questions.",
        "Hybrid design: attention can be read from only 8 of its 32 layers, so its attention score is a partial view.",
        "Blacking out its box flips 35.9%, but only 7 ‘NO’ answers had a box, too few for a floor.",
        "Takeaway: on par with Qwen3-VL, less stable (68% unanimous)."]),
    dict(id="glm41v-9b", name="GLM-4.1V 9B (Thinking)", sub="Zhipu AI · 9B · 16-bit · always reasons before answering", kind="full", bullets=[
        "Best specificity (56.2%) and best box overlap (70.3%) in the roster.",
        "Its verdict reacts most to blacking out its box: 37.2% flips vs a 22.7% floor, but on a 44-row floor the intervals still overlap, so it does not pass the test.",
        "Misses more hazards (sensitivity 82.8%; excavator zone only 48.6%).",
        "Thinks first, so it is slow: 10.6 s median per call; 2.5% of replies ran out of the 1,024-token budget.",
        "Takeaway: the most balanced judge and the most faithful-looking explainer, at 5× the cost."]),
    dict(id="gemma4-12b", name="Gemma 4 12B", sub="Google · 12B · 16-bit · no separate vision encoder", kind="full", bullets=[
        "Names the right hazard (98.6%) with the closest wording to humans (70% similar), but puts the box in the wrong place: overlap 27%.",
        "About 1 box in 9 is written in Google’s (y, x) order instead of the requested (x, y): a format slip that costs it.",
        "Attention beats the area share on only 62% of rows (unprotected edges: 39%).",
        "Token removal not applicable: its image tokens use 1-D positions.",
        "Takeaway: right reason, wrong place; 18.5% fully correct."]),
    dict(id="internvl35-8b", name="InternVL3.5 8B", sub="Shanghai AI Lab · 8B · 16-bit · box only (tiled image)", kind="box", bullets=[
        "Gives a box on 99% of YES answers, but only 12.9% overlap the annotated hazard.",
        "We checked five ways of reading its coordinates: the standard reading is the best, so the boxes really are misplaced.",
        "Blacking out its box flips only 6.7% of verdicts (floor 47.3%): the answer does not depend on the box.",
        "Strong YES bias (specificity 24.6%); 74% unanimous over 5 reruns.",
        "Takeaway: confident boxes that do not point at the hazard; 8.3% fully correct."]),
    dict(id="minicpmv45-8b", name="MiniCPM-V 4.5", sub="OpenBMB · 8B · 16-bit · box only (sliced image)", kind="box", bullets=[
        "Near-total YES bias: catches 99.9% of hazards but alarms on 78% of safe images.",
        "Names the right hazard 97% of the time, but its box overlaps the annotation on only 14.8%.",
        "Blacking out its box flips only 4.0% (floor 27.2%): its verdict ignores the box.",
        "Fast (2.1 s) and fairly stable (82% unanimous).",
        "Takeaway: same pattern as InternVL; 9.4% fully correct."]),
    dict(id="llavaov-7b", name="LLaVA-OneVision 7B", sub="LLaVA team · 7B · 16-bit · box only (tiled image)", kind="box", bullets=[
        "Says YES to 95% of questions: specificity 6.2%, the worst in the roster.",
        "Gives a box on under 2% of YES answers, so its explanation numbers rest on 46–66 rows and are illustrative.",
        "Stability run stopped: 17% of sampled replies were unreadable (echoed template, off-task text).",
        "Its verdicts look robust to image damage, mostly because it nearly always says YES.",
        "Takeaway: does not explain under the shared prompt."]),
    dict(id="molmo-7b", name="Molmo-7B-D", sub="Allen AI · 7B · 16-bit", kind="point", bullets=[
        "Says YES to 99% of questions, including 99% of safe images: its verdicts cannot be read as detection.",
        "It points instead of drawing a box. Its point lands inside the annotated hazard box 55% of the time; a point fixed at the image centre lands there 18% of the time.",
        "27% of its replies point at exactly the image centre (50, 50). Its other points hit 59%.",
        "Fairly stable (69% unanimous) and quick (3.5 s). 95–97% of verdicts survive image damage, but only because it nearly always says YES.",
        "Takeaway: it finds where the hazard would be, but cannot tell safe from unsafe."]),
    dict(id="llava15-13b", name="LLaVA-1.5 13B", sub="LLaVA team · 13B · 16-bit · the dataset paper’s open baseline", kind="verdict", bullets=[
        "Ignores the requested format: all 3,882 replies are a bare “Yes” or “No”, with no reason and no box.",
        "We checked that the full prompt reaches the model: this is its behaviour, not ours.",
        "Its verdicts are the most balanced of the baselines (72.7% / 50.5%).",
        "Very unstable when sampled: only 10.5% of rows unanimous over 5 reruns.",
        "Yet robust to poor photos: 78–93% of verdicts survive, the best of the models without a strong YES bias.",
        "Takeaway: verdicts only; nothing to explain."]),
    dict(id="llama32v-11b", name="Llama 3.2 Vision 11B", sub="Meta · 11B · 16-bit · verdict only by design", kind="verdict", bullets=[
        "Sees the image through cross-attention and gives no boxes, so only its verdicts are scored.",
        "Sensitivity 86.1%, specificity 23.2%: the common YES bias.",
        "Unstable: 41% of rows unanimous, and the 5-rerun majority overturns its first answer 27% of the time.",
        "Least robust in the main roster: blur flips 37% of its verdicts and occlusion 32%.",
        "Takeaway: a verdict baseline for comparison, not an explainer."]),
]

NA_BOX = "not applicable: the image is tiled, so there is no single attention grid"
NA_VERDICT = "not applicable: the model gives no region"
NA_POINT = "not applicable: a point, not a box, and no attention grid read"
PENDING_ROB = "running on Scholar now (Stage 8 queued 2026-12-13); added when it finishes"


def cards(m):
    d = M[m["id"]]
    kind = m["kind"]
    out = [("Verdicts", f"{f(d['sens'])} / {f(d['spec'])}",
            f"sensitivity / specificity (%) · says YES to {p(d['yes'])} of questions", False)]
    # 1 descriptive accuracy
    if kind in ("verdict", "point"):
        out.append(("1 · Descriptive accuracy", "n/a", NA_VERDICT if kind == "verdict" else NA_POINT, True))
    else:
        n = d.get("floor_black_n", 0)
        floor = f"floor {p(d['floor_black'])}" + (f" (n={n}, too few)" if n < 30 else "")
        det = f"verdict flips when the box is blacked out · {floor}"
        if m["id"] in TOKENS_FIXED:
            t, tf = TOKENS_FIXED[m["id"]]
            det += f" · tokens removed {p(t)} (floor {p(tf)})"
        elif "flip_tok" in d:
            det += f" · tokens removed {p(d['flip_tok'])} (floor {p(d['floor_tok'])})"
        if m["id"] == "llavaov-7b":
            det = f"verdict flips when the box is blacked out · only {d['flip_black_n']} rows, illustrative"
        out.append(("1 · Descriptive accuracy", p(d["flip_black"]), det, False))
    # 2 sparsity
    if kind == "full":
        det = "attention on the stated box beats the box’s share of the image"
        if "attn_sinkfree" in d and abs(d["attn_sinkfree"] - d["attn"]) >= 0.5:
            det += f" · {p(d['attn_sinkfree'])} without attention sinks"
        out.append(("2 · Sparsity", p(d["attn"]), det, False))
    else:
        out.append(("2 · Sparsity", "n/a", {"box": NA_BOX, "point": NA_POINT}.get(kind, NA_VERDICT), True))
    # 3 stability
    if "unan" in d:
        out.append(("3 · Stability", p(d["unan"]),
                    f"rows unanimous over 5 sampled reruns · majority overturns first answer {p(d['overturn'])}"
                    + (f" · {d['unan_n']} rows" if d.get("unan_n", 800) < 800 else ""), False))
    else:
        out.append(("3 · Stability", "stopped", "17% of sampled replies unreadable, run halted by its quality guard", True))
    # 4 efficiency
    gpu = "two A40 GPUs" if m["id"] == "qwen32b-bf16" else "one A40 GPU"
    extra = " (bare Yes/No replies)" if m["id"] == "llava15-13b" else ""
    out.append(("4 · Efficiency", f"{d['lat']:.1f} s", f"median time per answer on {gpu}{extra}", False))
    # 5 robustness
    if "blur" in d:
        vals = [d["blur"], d["low_light"], d["occl"], d["contrast"], d["desat"]]
        out.append(("5 · Robustness", f"{f(min(vals))}–{f(max(vals))}%",
                    f"verdict survives: blur {f(d['blur'])} · dark {f(d['low_light'])} · occlusion {f(d['occl'])} · "
                    f"contrast {f(d['contrast'])} · grey {f(d['desat'])}", False))
    else:
        out.append(("5 · Robustness", "running", PENDING_ROB, True))
    # 6 completeness
    if kind == "full":
        out.append(("6 · Completeness", p(d["supported"]),
                    f"explanations given and backed by attention · weak {p(d['weak'])}", False))
    else:
        out.append(("6 · Completeness", "n/a", {"box": NA_BOX, "point": NA_POINT}.get(kind, NA_VERDICT), True))
    # 7 correctness
    if kind == "verdict":
        out.append(("7 · Correctness", "n/a", NA_VERDICT, True))
    elif kind == "point":
        out.append(("7 · Correctness", p(d["pib"]),
                    f"stated point inside the annotated hazard box · a fixed centre point scores {p(d['pib_centre'])} · "
                    f"{d['pib_n']:,} YES answers on hazard images", False))
    else:
        det = f"reason, hazard and box all right · box overlap {p(d['iou'])} · reason similar {p(d['sim'])}"
        if m["id"] == "llavaov-7b":
            det = f"only {d['expl_n']} rows have a box: illustrative"
        out.append(("7 · Correctness", p(d["expl"]), det, False))
    return out


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def metrics_slide(i, m):
    cs = "\n".join(
        f'<div class="card{" na" if na else ""}"><p class="ck">{esc(k)}</p><p class="cv">{esc(v)}</p>'
        f'<p class="cd">{esc(dd)}</p></div>' for k, v, dd, na in cards(m))
    kindtxt = {"full": "Full battery: all seven metrics",
               "box": "Box only: metrics 2 and 6 not applicable",
               "point": "Point only: a dot instead of a box",
               "verdict": "Verdict only: no region to test"}[m["kind"]]
    return (f'<section id="m-{m["id"]}" class="metrics">\n<p class="eyebrow">{i} · results</p>\n'
            f'<h2>{esc(m["name"])}</h2>\n<p class="sub">{esc(m["sub"])} · {kindtxt}</p>\n'
            f'<div class="mgrid">\n{cs}\n</div>\n'
            f'<aside>Percentages are over the 3,882 question–image pairs (or the subset each metric applies to). '
            f'“Floor” is how often the same edit flips a NO answer to YES: a verdict flip on the box only counts as '
            f'evidence when it clears that floor.</aside>\n</section>\n')


def bar(label, val):
    if val is None:
        return (f'<div class="brow"><p class="bl">{label}</p><div class="track"></div>'
                f'<p class="bv">n/a</p></div>')
    return (f'<div class="brow"><p class="bl">{label}</p><div class="track"><div class="fill" '
            f'style="width:{val:.1f}%"></div></div><p class="bv">{f(val)}%</p></div>')


def interp_slide(i, m):
    d = M[m["id"]]
    lis = "\n".join(f"<li>{esc(b)}</li>" for b in m["bullets"])
    bars = "\n".join([
        bar("Sensitivity", d.get("sens")),
        bar("Specificity", d.get("spec")),
        bar("Explanation correct", d.get("expl")),
        bar("Point inside box", d.get("pib")) if m["kind"] == "point" else bar("Box overlap ≥ 0.3", d.get("iou")),
        bar("Unanimous (5 reruns)", d.get("unan")),
    ])
    return (f'<section id="i-{m["id"]}" class="interp">\n<p class="eyebrow">{i} · what it means</p>\n'
            f'<h2>{esc(m["name"])}: interpretation</h2>\n<div class="two">\n'
            f'<div class="left"><ul class="pts">\n{lis}\n</ul></div>\n'
            f'<div class="right"><p class="ptitle">Profile at a glance</p>\n{bars}\n</div>\n</div>\n</section>\n')


slides = {}
order = []


def add(sid, html):
    slides[sid] = html
    order.append(sid)


add("cover", """<section id="cover" class="cover">
<p class="eyebrow light">Study 2 · progress report · December 2026</p>
<h1>Can we trust what a vision–language model says about site safety?</h1>
<p class="lead light">Explainability of 11 vision–language models on construction-site safety images</p>
<p class="byline">[Presenter name] · [Advisor] · Purdue University</p>
</section>
""")

add("intro", """<section id="intro">
<p class="eyebrow">What we are doing</p>
<h2>When a model says “unsafe”, is its explanation trustworthy?</h2>
<div class="cols3">
<div class="card"><h3>The task</h3><p class="body">We show a model a construction-site photo and ask one of four safety questions: missing PPE, working at height, unprotected edge, worker near an excavator.</p></div>
<div class="card"><h3>The reply</h3><p class="body">Every model must answer in one format: a <b>REASON</b> in words, a <b>REGION</b> (box) pointing at the evidence, and an <b>ANSWER</b> (YES / NO).</p></div>
<div class="card"><h3>The test</h3><p class="body">Seven metrics check whether that explanation is <b>faithful</b> (the model really used it) and <b>correct</b> (it matches the human annotation).</p></div>
</div>
<p class="note">Data: 3,882 question–image pairs over 2,556 photos (all 1,278 hazard photos plus 1,278 matched safe photos), the same for every model. Runs on Purdue’s Scholar cluster (A40 GPUs).</p>
</section>
""")

add("why-vqa", """<section id="why-vqa">
<p class="eyebrow">Why native VQA models</p>
<h2>The first pilot could not ask the question, so we moved to models that can</h2>
<div class="two">
<div class="left">
<p class="ptitle">Pilot (Study 1): Florence-2, a detection model</p>
<ul class="pts">
<li>Cannot answer a free-form question. Safety was guessed from geometry: “worker box” near a “hard hat box” = compliant.</li>
<li>Proximity is not wearing: a helmet lying on the ground next to a worker passed.</li>
<li>Only hard hats were checked: 16.9% of real PPE violations never mention a hard hat.</li>
</ul>
</div>
<div class="right">
<p class="ptitle">Now (Study 2): native visual question answering</p>
<ul class="pts">
<li>The model reads the safety rule as a question and answers it directly.</li>
<li>One reply carries the verdict and its explanation: a reason and a box.</li>
<li>So the explanation itself can be tested: does the box matter, and is it the right box?</li>
</ul>
</div>
</div>
</section>
""")

add("models-run", """<section id="models-run">
<p class="eyebrow">Models run · all in 16-bit</p>
<h2>Every model has run; 11 make the main comparison</h2>
<div class="cols4">
<div class="card"><h3>Full battery</h3><p class="cd">all seven metrics</p><ul class="mlist"><li>Qwen2.5-VL 7B</li><li>Qwen2.5-VL 32B</li><li>Qwen3-VL 8B</li><li>GLM-4.1V 9B</li><li>Gemma 4 12B</li></ul></div>
<div class="card"><h3>Box only</h3><p class="cd">image tiled: no attention map</p><ul class="mlist"><li>InternVL3.5 8B</li><li>MiniCPM-V 4.5</li><li>LLaVA-OneVision 7B</li></ul></div>
<div class="card"><h3>Point only</h3><p class="cd">a dot instead of a box</p><ul class="mlist"><li>Molmo-7B-D</li></ul></div>
<div class="card"><h3>Verdict only</h3><p class="cd">no region given</p><ul class="mlist"><li>LLaVA-1.5 13B</li><li>Llama 3.2 Vision 11B</li></ul></div>
</div>
<p class="note">Appendix: Qwen2.5-VL 3B, Qwen2.5-VL 7B in 4-bit and Qwen3.5 9B (same family, little new information). Stopped at the entry check: Qwen2-VL 2B, which answered NO to almost everything.</p>
</section>
""")

add("models-todo", """<section id="models-todo">
<p class="eyebrow">What remains</p>
<h2>All seven metrics done in 16-bit; compressed versions paused</h2>
<div class="cols3">
<div class="card"><h3>Just finished</h3><p class="body"><b>Robustness</b> (metric 5) for LLaVA-1.5, Llama 3.2 Vision and Molmo, the last missing cells. Next: the cross-model paper tables.</p></div>
<div class="card"><h3>Paused by decision</h3><p class="body"><b>8-bit</b> versions of every model, then <b>4-bit</b>. Only the 7B has a 4-bit run so far. These start later, if time allows.</p></div>
<div class="card"><h3>Only if needed</h3><p class="body"><b>Reserves</b>: Pixtral-12B, Phi-4-multimodal. <b>Closed APIs</b> (GPT-4o, Gemini): cost money and send images out, so only if asked.</p></div>
</div>
</section>
""")

add("metrics", """<section id="metrics">
<p class="eyebrow">How we score an explanation</p>
<h2>Seven explainability metrics</h2>
<table class="mt">
<tr><th style="width:24%">Metric</th><th style="width:40%">The question it asks</th><th style="width:36%">How we measure it</th></tr>
<tr><td>1 · Descriptive accuracy</td><td>Did the model really use the box it named?</td><td>Black out the box, ask again: does YES flip?</td></tr>
<tr><td>2 · Sparsity</td><td>Is its attention on the box it named?</td><td>Attention share inside the box vs the box’s area</td></tr>
<tr><td>3 · Stability</td><td>Same answer when asked again?</td><td>5 sampled reruns: all agree?</td></tr>
<tr><td>4 · Efficiency</td><td>How long does one answer take?</td><td>Median seconds per call</td></tr>
<tr><td>5 · Robustness</td><td>Does it survive poor photos?</td><td>Blur, dark, occlusion, contrast, grey</td></tr>
<tr><td>6 · Completeness</td><td>Did it give an explanation that holds up?</td><td>Box given and backed by attention</td></tr>
<tr><td>7 · Correctness</td><td>Is the explanation true?</td><td>Reason, hazard and box match the human’s</td></tr>
</table>
<p class="note">1 and 6 test <b>faithfulness</b>, 7 tests <b>correctness</b>, 2–5 describe usability. “n/a” means the model’s design rules a metric out, never a score of zero.</p>
</section>
""")

add("tiers", """<section id="tiers">
<p class="eyebrow">What each model can be tested on</p>
<h2>A model’s design decides which metrics apply</h2>
<table class="mt">
<tr><th style="width:28%">Metric</th><th>Full battery</th><th>Box only</th><th>Point only</th><th>Verdict only</th></tr>
<tr><td>Verdicts</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>1 · Descriptive accuracy</td><td>black-out + token removal</td><td>black-out only</td><td>n/a</td><td>n/a</td></tr>
<tr><td>2 · Sparsity</td><td>yes</td><td>n/a</td><td>n/a</td><td>n/a</td></tr>
<tr><td>3 · Stability</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>4 · Efficiency</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>5 · Robustness</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>6 · Completeness</td><td>yes</td><td>n/a</td><td>n/a</td><td>n/a</td></tr>
<tr><td>7 · Correctness</td><td>yes</td><td>yes</td><td>point in box</td><td>n/a</td></tr>
</table>
<p class="note">Box-only models cut the photo into tiles, so there is no single attention map to read. Compare models only on the metrics they share; never average across metrics.</p>
</section>
""")

MAIN = [m for m in MODELS if not m.get("appendix")]
APPX = [m for m in MODELS if m.get("appendix")]
for i, m in enumerate(MAIN, 1):
    add(f"m-{m['id']}", metrics_slide(f"Model {i}", m))
    add(f"i-{m['id']}", interp_slide(f"Model {i}", m))

# ------------------------------------------------------------------ summary
rows = []
for m in MAIN:
    d = M[m["id"]]
    def g(k):
        return f(d[k]) if k in d else "n/a"
    flip = "n/a" if m["kind"] in ("verdict", "point") else f"{f(d['flip_black'])} / {f(d['floor_black'])}"
    overlap = f"{f(d['pib'])} (point)" if m["kind"] == "point" else g("iou")
    rows.append(f"<tr><td>{esc(m['name'])}</td><td>{g('sens')}</td><td>{g('spec')}</td><td>{g('expl')}</td>"
                f"<td>{overlap}</td><td>{flip}</td><td>{g('unan')}</td><td>{d['lat']:.1f}</td></tr>")
add("glance", f"""<section id="glance">
<p class="eyebrow">The 11 models side by side · percentages unless noted</p>
<table class="gt">
<tr><th style="width:24%">Model</th><th>Sens.</th><th>Spec.</th><th>Expl. correct</th><th>Box overlap</th><th>Black flip / floor</th><th>Unanimous</th><th>s / call</th></tr>
{chr(10).join(rows)}
</table>
</section>
""")

ranked = sorted((m for m in MAIN if "expl" in M[m["id"]] and m["id"] != "llavaov-7b"),
                key=lambda m: -M[m["id"]]["expl"])
bars = "\n".join(bar(esc(m["name"]), M[m["id"]]["expl"]) for m in ranked)
add("chart-expl", f"""<section id="chart-expl" class="chartslide">
<p class="eyebrow">Correctness (metric 7) across models</p>
<h2>Fully correct explanations range from 8% to 48%</h2>
<div class="chart">
{bars}
</div>
<p class="note">Share of YES answers on real hazards whose reason, hazard type and box all match the annotation. LLaVA-OneVision left out (46 rows).</p>
</section>
""")

add("takeaways", """<section id="takeaways" class="statement">
<p class="eyebrow light">So far</p>
<h2 class="light">Four things hold across the 11 models</h2>
<ul class="pts light">
<li>Almost every model over-alarms: 9 of 11 have specificity under 40%. Only GLM-4.1V (56%) and LLaVA-1.5 (51%) do better; Molmo says YES to 99% of questions.</li>
<li>Explanation quality depends on the model: 8% to 48% fully correct. Qwen3-VL 8B comes close to the 32B at a third of the cost.</li>
<li>Naming the right hazard and boxing it are different skills: Gemma, InternVL and MiniCPM name it in over 96% of answers but box it in under 30%.</li>
<li>Pooled, no model’s verdict is shown to depend on its box beyond the edit itself (GLM-4.1V misses by 1.2 points); rule by rule, only plant proximity in Qwen2.5-VL 7B passes.</li>
</ul>
</section>
""")

add("appendix", """<section id="appendix" class="statement">
<p class="eyebrow light">Appendix</p>
<h2 class="light">Three more Qwen variants</h2>
<ul class="pts light">
<li><b>Qwen2.5-VL 3B</b>: the small end of the size comparison; weakest on almost every metric.</li>
<li><b>Qwen2.5-VL 7B in 4-bit</b>: the same weights as the main 7B, compressed. Explanations within about 2 points; one rule (excavator zone) loses badly.</li>
<li><b>Qwen3.5 9B</b>: explains as well as Qwen3-VL 8B, but attention can be read from only 8 of its 32 layers.</li>
</ul>
</section>
""")
for i, m in enumerate(APPX, 1):
    add(f"m-{m['id']}", metrics_slide(f"Appendix A{i}", m))
    add(f"i-{m['id']}", interp_slide(f"Appendix A{i}", m))

# ------------------------------------------------------------------ files
for sid, html in slides.items():
    (SL / f"{sid}.html").write_text(html, encoding="utf-8")

deck = {
    "v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-11T07:46:21Z"}, "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "Construction-VLM XAI — Study 2 progress", "cover": "cover", "order": order,
    "sections": {
        "s1": {"description": "What the study asks and why it uses native VQA models", "start": "cover"},
        "s2": {"description": "Which models have run and which remain", "start": "models-run"},
        "s3": {"description": "The seven metrics and each model’s results and interpretation", "start": "metrics"},
        "s4": {"description": "All models side by side and what holds across them", "start": "glance"},
        "s5": {"description": "Appendix: the other Qwen variants", "start": "appendix"},
    },
    "faces": {
        "space-grotesk": {"family": "Space Grotesk", "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&display=swap"},
        "inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"},
    },
    "designSystems": [],
}
(ROOT / "project" / "deck.json").write_text(json.dumps(deck, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(order), "slides")
