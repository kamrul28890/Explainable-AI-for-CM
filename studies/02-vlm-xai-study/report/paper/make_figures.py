"""Figures for the Study 2 LaTeX report. CPU only; reads the committed results tree,
the local dataset parquet and nothing else.

    ../../../../pilot/.venv/Scripts/python make_figures.py

writes figures/*.pdf next to this file.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
RF = STUDY / "results" / "scholar-a40-rf"
POS = STUDY / "results" / "scholar-a40-pos"
DATA = STUDY.parents[1] / "pilot" / "data" / "constructionsite"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

_spec = importlib.util.spec_from_file_location("cm", STUDY / "scripts" / "25_cross_model.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)

# ---- style: the dataviz reference palette (validated slots, fixed order) ----------------
FONT_DIR = Path("C:/Users/Scarecrow/AppData/Local/Programs/MiKTeX/fonts/opentype/public/libertinus-fonts")
for f in ("LibertinusSans-Regular.otf", "LibertinusSans-Bold.otf", "LibertinusSans-Italic.otf"):
    if (FONT_DIR / f).exists():
        fm.fontManager.addfont(str(FONT_DIR / f))
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f4a3a3", "#efefef", "#9dc8f7", "#1757ac"])
plt.rcParams.update({
    "font.family": "Libertinus Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 3, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W = 7.0  # full text width in inches

MAIN = [("qwen7b-bf16", "Qwen2.5-VL 7B"), ("qwen32b-bf16", "Qwen2.5-VL 32B"), ("qwen3vl-8b", "Qwen3-VL 8B"),
        ("glm41v-9b", "GLM-4.1V 9B"), ("gemma4-12b", "Gemma 4 12B"), ("internvl35-8b", "InternVL3.5 8B"),
        ("minicpmv45-8b", "MiniCPM-V 4.5"), ("llavaov-7b", "LLaVA-OV 7B"), ("molmo-7b", "Molmo-7B-D"),
        ("llava15-13b", "LLaVA-1.5 13B"), ("llama32v-11b", "Llama 3.2-V 11B")]
APPX = [("qwen3b-bf16", "Qwen2.5-VL 3B"), ("qwen7b-4bit", "Qwen2.5-VL 7B 4-bit"), ("qwen35-9b", "Qwen3.5 9B")]
NAME = dict(MAIN + APPX)
FULL = ["qwen7b-bf16", "qwen32b-bf16", "qwen3vl-8b", "glm41v-9b", "gemma4-12b"]
BOX = FULL + ["internvl35-8b", "minicpmv45-8b"]


def tag(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=4)


def grid_x(ax) -> None:
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# ---- data ---------------------------------------------------------------------------------
_ROW = re.compile(r"^  (\S.*?)\s{2,}([\d.]+)% \[([\d.]+), ([\d.]+)\] \(n=(\d+)\)")


def report(tier: str) -> dict:
    """section header -> label -> (pct, lo, hi, n) from report_<tier>.txt."""
    out, sec = {}, None
    lines = (RF / f"report_{tier}.txt").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and re.fullmatch(r"-{5,}", lines[i + 1]):
            sec = line.strip()
            out[sec] = {}
        m = _ROW.match(line)
        if m and sec:
            out[sec][m.group(1)] = tuple(float(x) for x in m.groups()[1:4]) + (int(m.group(5)),)
    return out


R = {t: report(t) for t, _ in MAIN + APPX}


def val(tier, sec, label, i=0):
    return R[tier].get(sec, {}).get(label, (np.nan,) * 4)[i]


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def dataset() -> list[dict]:
    cols = ["image_id", "illumination", "camera_distance", "view", "quality_of_info"] + \
           [f"rule_{i}_violation" for i in range(1, 5)]
    recs = []
    for p in sorted(DATA.glob("*.parquet")):
        recs += pq.read_table(p, columns=cols).to_pylist()
    return recs


# ---- Figure: data insights ------------------------------------------------------------------
def fig_data(recs):
    fig, axs = plt.subplots(1, 4, figsize=(W, 1.75), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.1, 1.1, 1.2]})
    rules = ["rule_1", "rule_2", "rule_3", "rule_4"]
    lab = {"rule_1": "PPE", "rule_2": "Fall prot.", "rule_3": "Edge prot.", "rule_4": "Plant prox."}
    counts = [sum(1 for r in recs if r[f"{k}_violation"]) for k in rules]
    ax = axs[0]
    y = np.arange(4)[::-1]
    ax.barh(y, counts, color=S1, height=0.6)
    for yi, c in zip(y, counts):
        ax.text(c + 25, yi, f"{c:,}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [lab[k] for k in rules])
    ax.set_xlim(0, 1300)
    ax.set_xlabel("violating images")
    grid_x(ax)
    tag(ax, "a", "Violations per rule")

    ax = axs[1]
    grades = ["rich info", "poor info"]
    viol = [sum(1 for r in recs if r["quality_of_info"] == g and any(r[f"{k}_violation"] for k in rules)) for g in grades]
    tot = [sum(1 for r in recs if r["quality_of_info"] == g) for g in grades]
    y = np.arange(2)[::-1]
    ax.barh(y, viol, color=S1, height=0.55, label="any violation")
    ax.barh(y, [t - v for t, v in zip(tot, viol)], left=viol, color="#cfcfcf", height=0.55,
            edgecolor="white", linewidth=1, label="none marked")
    for yi, t, v in zip(y, tot, viol):
        ax.text(t + 80, yi, f"{t:,}\n({100 * v / t:.0f}% viol.)", va="center", fontsize=6)
    ax.set_yticks(y, ["rich", "poor"])
    ax.set_xlim(0, 7600)
    ax.set_ylim(-0.5, 2.1)
    ax.set_xlabel("images")
    ax.legend(loc="upper left", handlelength=1, borderaxespad=0.1, labelspacing=0.2)
    grid_x(ax)
    tag(ax, "b", "Annotation grade")

    man = rows(POS / "sample_manifest.csv")
    img = {}
    for r in man:
        img[(r["image_id"], r["stratum"])] = r
    cats = ["normal lighting", "underexposed", "night", "overexposed"]
    ax = axs[2]
    y = np.arange(len(cats))[::-1]
    for j, (s, col, name) in enumerate((("H", S1, "hazard (H)"), ("C", S2, "compliant (C)"))):
        n = sum(1 for (i, st) in img if st == s)
        share = [100 * sum(1 for (i, st), v in img.items() if st == s and v["illumination"] == c) / n for c in cats]
        ax.barh(y + (0.18 if j == 0 else -0.18), share, height=0.34, color=col, label=name)
    ax.set_yticks(y, ["normal", "under-exp.", "night", "over-exp."])
    ax.set_xlabel("% of stratum images")
    ax.legend(loc="lower right", handlelength=1)
    grid_x(ax)
    tag(ax, "c", "Strata matched")

    ax = axs[3]
    areas = []
    for k in rules:
        a = [100 * (b[2] - b[0]) * (b[3] - b[1]) for r in recs if r[f"{k}_violation"]
             for b in (r[f"{k}_violation"]["bounding_box"] or []) if len(b) == 4]
        areas.append([x for x in a if x > 0])
    bp = ax.boxplot(areas, vert=False, positions=np.arange(4)[::-1], widths=0.5, patch_artist=True,
                    showfliers=False, medianprops={"color": INK, "lw": 1})
    for p in bp["boxes"]:
        p.set(facecolor="#b6d5f8", edgecolor=S1, lw=0.7)
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color=S1, lw=0.7)
    for yi, a in zip(np.arange(4)[::-1], areas):
        ax.text(150, yi, f"med {np.median(a):.1f}%", va="center", fontsize=6, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 1000)
    ax.set_yticks(np.arange(4)[::-1], [lab[k] for k in rules])
    ax.set_xlabel("box area, % of image (log)")
    grid_x(ax)
    tag(ax, "d", "Hazard size")
    save(fig, "fig_data")
    return {k: (len(a), float(np.median(a))) for k, a in zip(rules, areas)}


# ---- Figure: example images ------------------------------------------------------------------
def fig_examples():
    corr = {(r["image_id"], r["rule_id"]): r for r in rows(RF / "explanation_correctness_glm41v-9b.csv")}
    base = {(r["image_id"], r["rule_id"]): r for r in rows(RF / "baseline_glm41v-9b.csv")}
    want = {"rule_1": "CORRECT", "rule_2": "CORRECT", "rule_3": "INCORRECT", "rule_4": "INCORRECT"}
    picks = {}
    for (iid, rule), r in sorted(corr.items()):
        if rule in picks or r["verdict_correctness"] != want[rule]:
            continue
        iou = float(r["iou"] or 0)
        if (want[rule] == "CORRECT" and iou > 0.55 and float(r["similarity"]) > 0.65) or \
           (want[rule] == "INCORRECT" and iou < 0.05 and r["hazard_ok"] == "True"):
            picks[rule] = iid
    ids = set(picks.values())
    recs = {}
    for p in sorted(DATA.glob("*.parquet")):
        t = pq.read_table(p, columns=["image", "image_id"] + [f"rule_{i}_violation" for i in range(1, 5)])
        for r in t.to_pylist():
            if r["image_id"] in ids:
                recs[r["image_id"]] = r
    title = {"rule_1": "PPE", "rule_2": "Fall prot.", "rule_3": "Edge prot.", "rule_4": "Plant prox."}
    order = ["rule_1", "rule_2", "rule_3", "rule_4"]
    ims = {r: Image.open(io.BytesIO(recs[picks[r]]["image"]["bytes"])).convert("RGB") for r in order}
    ratios = [ims[r].size[0] / ims[r].size[1] for r in order]  # equal heights: width follows aspect
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.5), gridspec_kw={"wspace": 0.06, "width_ratios": ratios})
    for ax, rule, ratio in zip(axs, order, ratios):
        iid = picks[rule]
        rec = recs[iid]
        im = ims[rule]
        w, h = im.size
        ax.imshow(im)
        ax.set_axis_off()
        for b in rec[f"{rule}_violation"]["bounding_box"]:
            ax.add_patch(Rectangle((b[0] * w, b[1] * h), (b[2] - b[0]) * w, (b[3] - b[1]) * h,
                                   fill=False, ec=S1, lw=1.6))
        reg = base[(iid, rule)]["region"].strip("() ").split(",")
        if len(reg) == 4:
            x0, y0, x1, y1 = (float(v) for v in reg)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=S2, lw=1.6, ls=(0, (3, 1.5))))
        c = corr[(iid, rule)]
        ax.set_title(f"{title[rule]}\n{c['verdict_correctness'].lower()} · IoU {float(c['iou']):.2f}",
                     fontsize=6.8, pad=2, fontweight="bold")
        txt = f"Human: {c['human_reason']}\nGLM: {c['model_reason']}"
        ax.text(0, -0.03, _wrap(txt, int(46 * ratio / max(ratios) * 1.25)), transform=ax.transAxes, va="top", ha="left", fontsize=5.6, color=INK)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=S1, lw=1.6),
                        Rectangle((0, 0), 1, 1, fill=False, ec=S2, lw=1.6, ls=(0, (3, 1.5)))],
               labels=["annotated box (human)", "GLM-4.1V box"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.02), handlelength=1.4)
    save(fig, "fig_examples")
    return picks


def _wrap(s: str, n: int) -> str:
    out = []
    for para in s.split("\n"):
        line = ""
        for word in para.split():
            if len(line) + len(word) + 1 > n:
                out.append(line)
                line = "   " + word
            else:
                line = f"{line} {word}".strip() if line else word
        out.append(line)
    return "\n".join(out)


# ---- Figure: verdicts ------------------------------------------------------------------------
def fig_verdicts():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"wspace": 0.42, "width_ratios": [1.3, 1]})
    ax = axs[0]
    groups = [("full battery", FULL, S1), ("box / point / verdict only", [t for t, _ in MAIN if t not in FULL], S2),
              ("appendix (Qwen)", [t for t, _ in APPX], S3)]
    for b, ylab in ((0.5, 71), (0.6, 76), (0.7, 88)):
        xs = np.linspace(200 * b - 100, 200 * b - 68, 20)
        ax.plot(xs, 200 * b - xs, color=GRID, lw=0.8, zorder=0)
        ax.text(200 * b - ylab, ylab, f"bal. acc. {b:.1f}", fontsize=5.5, color=INK2, rotation=-45,
                transform_rotates_text=True, rotation_mode="anchor", ha="center", va="bottom")
    top = {"molmo-7b", "llavaov-7b", "qwen32b-bf16", "minicpmv45-8b", "internvl35-8b", "qwen3vl-8b", "qwen35-9b"}
    offs = {"qwen7b-bf16": (-1, -0.4), "gemma4-12b": (1.2, 0.3), "qwen7b-4bit": (-1.2, -0.4), "glm41v-9b": (-1.5, -0.4),
            "llava15-13b": (-1.5, -0.4), "llama32v-11b": (1.2, -0.4), "qwen3b-bf16": (-1.2, -0.4)}
    for name, tiers, col in groups:
        xs = [val(t, "Stage 2 - baseline", "specificity") for t in tiers]
        ys = [val(t, "Stage 2 - baseline", "sensitivity") for t in tiers]
        ax.scatter(xs, ys, s=22, color=col, edgecolor="white", lw=0.8, label=name, zorder=3)
        for t, x, y in zip(tiers, xs, ys):
            short = NAME[t].replace("Qwen2.5-VL", "Q2.5")
            if t in top:  # the crowded sens ~ 100 row: slanted labels above the points
                ax.text(x - 0.3, y + 1.2, short, fontsize=5.6, rotation=50, ha="left", va="bottom",
                        rotation_mode="anchor", color=INK)
                continue
            dx, dy = offs[t]
            ax.text(x + dx, y + dy, short, fontsize=5.6, ha="right" if dx < 0 else "left", color=INK)
    ax.set_xlim(-2, 62)
    ax.set_ylim(68, 111)
    ax.set_yticks(range(70, 101, 5))
    ax.spines["left"].set_bounds(68, 100)
    ax.set_xlabel("specificity (%)")
    ax.set_ylabel("sensitivity (%)")
    ax.legend(loc="lower left", handletextpad=0.2)
    ax.grid(color=GRID, lw=0.4)
    tag(ax, "a", "Sensitivity vs specificity")

    ax = axs[1]
    tiers = [t for t, _ in MAIN] + ["qwen7b-4bit"]
    m = np.array([[val(t, "Stage 2 - sensitivity by rule", f"rule_{k}") for k in range(1, 5)] for t in tiers])
    ax.imshow(m, cmap=BLUES, vmin=20, vmax=100, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if m[i, j] > 70 else INK)
    ax.set_xticks(range(4), ["PPE\n(1,001)", "Fall\n(84)", "Edge\n(172)", "Plant\n(70)"])
    ax.set_yticks(range(len(tiers)), [NAME[t] for t in tiers])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    tag(ax, "b", "Sensitivity by rule (%)")
    save(fig, "fig_verdicts")


# ---- Figure: correctness ---------------------------------------------------------------------
def fig_correct():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw={"wspace": 0.45, "width_ratios": [1.5, 1]})
    tiers = BOX + ["qwen3b-bf16", "qwen7b-4bit", "qwen35-9b"]
    sec = "Stage 10 - explanation correctness"
    series = [("explanation correct", S1), ("hazard match", S2), ("similarity >= 0.60", S3), ("IoU >= 0.30", S4)]
    lab = {"explanation correct": "correct (all three)", "hazard match": "hazard named",
           "similarity >= 0.60": "reason sim. ≥ 0.60", "IoU >= 0.30": "box IoU ≥ 0.30"}
    ax = axs[0]
    y = np.arange(len(tiers))[::-1]
    hgt = 0.19
    for j, (label, col) in enumerate(series):
        v = [val(t, sec, label) for t in tiers]
        ax.barh(y + (1.5 - j) * hgt, v, height=hgt * 0.92, color=col, label=lab[label])
    ax.set_yticks(y, [NAME[t] for t in tiers])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of scored YES answers")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.07), ncol=4, handlelength=1, columnspacing=0.8)
    ax.axhline(y[len(BOX) - 1] - 0.5, color=INK2, lw=0.5, ls=":")
    grid_x(ax)
    tag(ax, "a", "What part of the explanation fails")
    ax.title.set_position((0, 1.12))

    ax = axs[1]
    tiers = BOX
    y = np.arange(len(tiers))[::-1]
    sq = "Stage 10 - by quality_of_info"
    poor = [val(t, sq, "poor info") for t in tiers]
    rich = [val(t, sq, "rich info") for t in tiers]
    for yi, p, r in zip(y, poor, rich):
        ax.plot([r, p], [yi, yi], color="#bdbdbd", lw=1.2, zorder=1)
    ax.scatter(rich, y, s=20, color=S1, label="rich-info images", zorder=2)
    ax.scatter(poor, y, s=20, color=S2, label="poor-info images", zorder=2)
    ax.set_yticks(y, [NAME[t] for t in tiers])
    ax.set_xlim(0, 60)
    ax.set_xlabel("explanation correct (%)")
    ax.legend(loc="lower right", handletextpad=0.2)
    grid_x(ax)
    tag(ax, "b", "Correctness by annotation grade")
    save(fig, "fig_correct")


# ---- Figure: faithfulness --------------------------------------------------------------------
def fig_faith():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw={"wspace": 0.7, "width_ratios": [1.05, 0.8, 1.15]})
    tiers = BOX + ["llavaov-7b"]
    y = np.arange(len(tiers))[::-1]
    ax = axs[0]
    for yi, t in zip(y, tiers):
        f = R[t]["Stage 4 - descriptive accuracy"]["flip rate (black)"]
        fl = R[t]["Stage 4 - artefact floor"]["NO->YES (black)"]
        ax.plot([f[1], f[2]], [yi + 0.15] * 2, color=S1, lw=1.2)
        ax.plot([fl[1], fl[2]], [yi - 0.15] * 2, color=S2, lw=1.2)
        ax.scatter([f[0]], [yi + 0.15], s=14, color=S1, zorder=3, label="flip (YES→NO)" if yi == y[0] else None)
        ax.scatter([fl[0]], [yi - 0.15], s=14, color=S2, zorder=3, marker="s",
                   label="artefact floor (NO→YES)" if yi == y[0] else None)
    ax.set_yticks(y, [NAME[t] for t in tiers])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% after blacking out the stated region")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.07), ncol=1, handletextpad=0.2)
    grid_x(ax)
    tag(ax, "a", "Masking test, 95% CI")
    ax.title.set_position((0, 1.27))

    ax = axs[1]
    tiers2 = FULL + ["qwen3b-bf16", "qwen7b-4bit", "qwen35-9b"]
    y2 = np.arange(len(tiers2))[::-1]
    pre, free = [], []
    for t in tiers2:
        s, n = cm.supported_of_stated(rows(RF / f"completeness_attention_{t}.csv"))
        pre.append(100 * s / n)
        p = RF / f"completeness_attention-sinkfree_{t}.csv"
        if p.exists():
            s, n = cm.supported_of_stated(rows(p))
            free.append(100 * s / n)
        else:
            free.append(np.nan)
    for yi, a, b in zip(y2, pre, free):
        if not np.isnan(b):
            ax.plot([a, b], [yi, yi], color="#bdbdbd", lw=1.2, zorder=1)
    ax.scatter(pre, y2, s=18, color=S1, label="specified in advance", zorder=2)
    ax.scatter(free, y2, s=18, color=S3, marker="D", label="sink-free", zorder=2)
    ax.set_yticks(y2, [NAME[t] for t in tiers2])
    ax.set_xlim(55, 101)
    ax.set_xlabel("% of stated regions")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.07), ncol=1, handletextpad=0.2)
    grid_x(ax)
    tag(ax, "b", "Attention beats area")
    ax.title.set_position((0, 1.27))

    ax = axs[2]
    tiers3 = BOX + ["llavaov-7b"]
    y3 = np.arange(len(tiers3))[::-1]
    cols = [S1, S2, S3, "#cfcfcf"]
    labs = ["correct + faithful", "incorrect + faithful", "correct + unfaithful", "incorrect + unfaithful"]
    data = []
    for t in tiers3:
        ct = cm.cross_tab(rows(RF / f"explanation_correctness_{t}.csv"),
                          cm.black_flip(rows(RF / f"descriptive_accuracy_{t}.csv")))
        n = sum(ct.values())
        data.append([100 * ct[c] / n for c in cm.CELLS])
    data = np.array(data)
    left = np.zeros(len(tiers3))
    for j in range(4):
        ax.barh(y3, data[:, j], left=left, color=cols[j], height=0.62, edgecolor="white", lw=0.8, label=labs[j])
        left += data[:, j]
    for yi, v in zip(y3, data[:, 0]):
        ax.text(v / 2 if v > 6 else v + 1, yi, f"{v:.0f}", va="center", ha="center" if v > 6 else "left",
                fontsize=5.5, color="white" if v > 6 else INK)
    ax.set_yticks(y3, [NAME[t] for t in tiers3])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of scored explanations")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.07), ncol=2, handlelength=1, columnspacing=0.6)
    tag(ax, "c", "Faithfulness × correctness")
    ax.title.set_position((0, 1.27))
    save(fig, "fig_faith")


# ---- Figure: stability & efficiency ----------------------------------------------------------
def fig_stab():
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"wspace": 0.45})
    tiers = [t for t, _ in MAIN if t != "llavaov-7b"] + [t for t, _ in APPX]
    y = np.arange(len(tiers))[::-1]
    ax = axs[0]
    sec = "Stage 6 - unanimity by baseline verdict"
    for yi, t in zip(y, tiers):
        a, b = val(t, sec, "baseline YES"), val(t, sec, "baseline NO")
        ax.plot([a, b], [yi, yi], color="#bdbdbd", lw=1.2, zorder=1)
    ax.scatter([val(t, sec, "baseline YES") for t in tiers], y, s=16, color=S1, label="YES rows", zorder=2)
    ax.scatter([val(t, sec, "baseline NO") for t in tiers], y, s=16, color=S2, marker="s", label="NO rows",
               zorder=2)
    ax.axhline(y[len(MAIN) - 2] - 0.5, color=INK2, lw=0.5, ls=":")
    ax.set_yticks(y, [NAME[t] for t in tiers])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of rows unanimous over 5 sampled reruns (T = 0.7)")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, handletextpad=0.2, borderaxespad=0)
    grid_x(ax)
    tag(ax, "a", "Stability")

    ax = axs[1]
    tiers = [t for t, _ in MAIN] + [t for t, _ in APPX]
    eff = {t: rows(RF / f"efficiency_{t}.csv")[0] for t in tiers}
    order = sorted(tiers, key=lambda t: float(eff[t]["median_s"]))
    y = np.arange(len(order))[::-1]
    med = [float(eff[t]["median_s"]) for t in order]
    p90 = [float(eff[t]["p90_s"]) for t in order]
    for yi, m, p in zip(y, med, p90):
        ax.plot([m, p], [yi, yi], color=S1, lw=0.8, alpha=0.6)
    ax.scatter(med, y, s=16, color=S1, label="median", zorder=3)
    ax.scatter(p90, y, s=12, color="white", edgecolor=S1, lw=0.8, label="p90", zorder=3)
    for yi, m, p, t in zip(y, med, p90, order):
        ax.text(p * 1.25, yi, f"{m:.1f} s" + ("  (2 GPUs)" if t == "qwen32b-bf16" else ""), fontsize=5.5,
                va="center", color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 150)
    ax.set_yticks(y, [NAME[t] for t in order])
    ax.set_xlabel("seconds per answer, one A40 (log)")
    ax.legend(loc="upper right", handletextpad=0.2)
    grid_x(ax)
    tag(ax, "b", "Efficiency")
    save(fig, "fig_stab")


# ---- Figure: robustness ----------------------------------------------------------------------
def fig_robust():
    tiers = [t for t, _ in MAIN] + [t for t, _ in APPX]
    perts = ["blur", "low_light", "occlusion", "contrast", "desaturate"]
    plab = ["Blur", "Low light", "Occlusion", "Contrast", "Grey"]
    sec = "Stage 8 - verdict survives the perturbation"
    m = np.array([[val(t, sec, p) for p in perts] for t in tiers])
    d = []
    for t in tiers:
        rr = rows(RF / f"robustness_{t}.csv")
        row = []
        for p in perts:
            a, na = cm.survival(rr, p, lambda r: r["baseline_verdict"] == "YES")
            b, nb = cm.survival(rr, p, lambda r: r["baseline_verdict"] == "NO")
            row.append(100 * a / na - 100 * b / nb if na and nb else np.nan)
        d.append(row)
    d = np.array(d)
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"wspace": 0.08})
    for ax, mat, cmap, vmin, vmax, title, fmt in (
            (axs[0], m, BLUES, 55, 100, "(a) Verdict survives (%)", "{:.0f}"),
            (axs[1], d, DIVERGE, -100, 100, "(b) YES-row minus NO-row survival (pts)", "{:+.0f}")):
        ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                dark = (v > 80) if cmap is BLUES else (abs(v) > 55)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=5.8, color="white" if dark else INK)
        ax.set_xticks(range(5), plab)
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.axhline(len(MAIN) - 0.5, color="white", lw=2.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", fontweight="bold", pad=14)
    axs[0].set_yticks(range(len(tiers)), [NAME[t] for t in tiers])
    axs[1].set_yticks([])
    save(fig, "fig_robust")


# ---- Figure: Qwen ladder ---------------------------------------------------------------------
def fig_qwen():
    tiers = ["qwen3b-bf16", "qwen7b-bf16", "qwen32b-bf16", "qwen7b-4bit", "qwen3vl-8b", "qwen35-9b"]
    short = ["3B", "7B", "32B", "7B\n4-bit", "3-VL\n8B", "3.5\n9B"]
    metrics = [("Sensitivity", "Stage 2 - baseline", "sensitivity"),
               ("Specificity", "Stage 2 - baseline", "specificity"),
               ("Expl. correct", "Stage 10 - explanation correctness", "explanation correct"),
               ("Unanimous", "Stage 6 - stability", "verdict unanimous (all reruns)"),
               ("Plant sens.", "Stage 2 - sensitivity by rule", "rule_4")]
    fig, axs = plt.subplots(1, 5, figsize=(W, 1.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for k, (ax, (title, sec, lab)) in enumerate(zip(axs, metrics)):
        v = [val(t, sec, lab) for t in tiers]
        cols = [S1] * 3 + ["#9dc8f7"] + [S3] * 2
        ax.bar(range(6), v, color=cols, width=0.7)
        for i, x in enumerate(v):
            ax.text(i, x + 2, f"{x:.0f}", ha="center", fontsize=5.5)
        ax.set_xticks(range(6), short, fontsize=5.5)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        ax.set_title(f"({'abcde'[k]}) {title}", loc="left", fontweight="bold", fontsize=7, pad=3)
    axs[0].set_ylabel("%")
    save(fig, "fig_qwen")


def fig_worked():
    """The architecture doc's worked example, minus its own title line (the caption carries it)."""
    im = Image.open(STUDY.parents[1] / "docs" / "architecture" / "figures" / "worked-example.png")
    im.crop((0, 48, im.width, im.height)).save(OUT / "worked_example.png")


if __name__ == "__main__":
    fig_worked()
    recs = dataset()
    print("box areas", fig_data(recs))
    print("examples", fig_examples())
    fig_verdicts()
    fig_correct()
    fig_faith()
    fig_stab()
    fig_robust()
    fig_qwen()
