"""Draw the README figures from the committed result files.

Every number comes from results/EVAL_V3.json and the two data files; nothing is
typed in by hand except axis labels. Run from the repository root:

    python3 figures/make-figures.py

The skeleton split (fig 3) is derived the same way contamination_check.py
derives it: a test item is a "twin" when its plan, with numeric literals and
entity values masked, appears in the training set. Which items the tuned model
gets right comes from the `worst` list in EVAL_V3.json (the ids that are not
every-decision correct; it is only truncated at 40, and no arm has 40 misses).
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

TUNED = "#1b6a8a"
VALID = "#7fb0c4"
BASE = "#c4c4c4"
MISS = "#c2705f"
INK = "#222222"
MUTED = "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 200,
})


def load():
    ev = json.load(open(os.path.join(ROOT, "results", "EVAL_V3.json")))
    items = json.load(open(os.path.join(ROOT, "data", "hard_v3_items.json")))
    train = json.load(open(os.path.join(ROOT, "data", "train_v3_items.json")))
    return ev, items, train


def mask(o):
    if isinstance(o, dict):
        return {k: mask(v) for k, v in sorted(o.items())}
    if isinstance(o, list):
        return [mask(x) for x in o]
    if isinstance(o, (int, float)):
        return "<N>"
    if isinstance(o, str):
        return "<E>" if re.fullmatch(r"[A-Z]{2,4}-\d+", o) else o
    return o


def skey(plan):
    return json.dumps(mask(plan), sort_keys=True)


def save(fig, name):
    path = os.path.join(HERE, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


# ------------------------------------------------------------------ figure 1
def fig_headline(ev):
    arms = ev["arms"]
    n = ev["items"]
    rows = [
        ("tuned", arms["tuned"], TUNED),
        ("tuned + rule validators", arms["tuned+validators"], VALID),
        ("base, raw output", arms["base"], BASE),
        ("base, envelope stripped", arms["base_unwrap"], BASE),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ys = list(range(len(rows)))[::-1]
    for y, (label, a, color) in zip(ys, rows):
        ax.barh(y, a["correct"], height=0.58, color=color, edgecolor="none")
        txt = "%d / %d  (%.1f%%)" % (a["correct"], n, 100.0 * a["correct"] / n)
        ax.text(a["correct"] + 5, y, txt, va="center", ha="left",
                fontsize=9.5, color=INK if a["correct"] else MUTED,
                fontweight="bold" if a["correct"] else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, n * 1.22)
    ax.set_xlabel("items with every decision correct (of %d)" % n)
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Same 360 held-out items, four arms", loc="left",
                 fontsize=11, color=INK, pad=10)
    save(fig, "fig1-headline.png")


# ------------------------------------------------------------------ figure 2
def fig_per_shape(ev, items):
    arms = ev["arms"]
    shapes = list(arms["tuned"]["per_shape"].keys())
    tuned = [arms["tuned"]["per_shape"][s]["correct"] for s in shapes]
    valid = [arms["tuned+validators"]["per_shape"][s]["correct"] for s in shapes]
    base = [arms["base"]["per_shape"][s]["correct"] for s in shapes]
    ns = [arms["tuned"]["per_shape"][s]["n"] for s in shapes]

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = range(len(shapes))
    w = 0.36
    b1 = ax.bar([i - w / 2 for i in x], tuned, w, color=TUNED, edgecolor="none",
                label="tuned")
    b2 = ax.bar([i + w / 2 for i in x], valid, w, color=VALID, edgecolor="none",
                label="tuned + rule validators")
    for bars, vals in ((b1, tuned), (b2, valid)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, str(v),
                    ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(shapes)
    ax.set_ylim(0, max(ns) * 1.16)
    ax.set_ylabel("correct items (of %d)" % ns[0])
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=8.5,
              bbox_to_anchor=(0, -0.26))
    if not any(base):
        ax.annotate("base: 0 of %d in every shape" % ns[0],
                    xy=(1.0, -0.235), xycoords="axes fraction",
                    ha="right", va="top", fontsize=8.5, color=MUTED)
    ax.set_title("Per-shape score on the six held-out schemas", loc="left",
                 fontsize=11, color=INK, pad=10)
    save(fig, "fig2-per-shape.png")


# ------------------------------------------------------------------ figure 3
def fig_unseen(ev, items, train):
    trained = set(skey(x["plan"]) for x in train)
    ids = [it["id"] for it in items]
    plan_of = {it["id"]: it["plan"] for it in items}
    twin_set = set(i for i in ids if skey(plan_of[i]) in trained)
    tuned = ev["arms"]["tuned"]
    wrong = set(tuned["worst"])
    assert len(tuned["worst"]) == tuned["n"] - tuned["correct"], "worst list truncated"
    groups = [
        ("skeleton also in training", len(twin_set), len(twin_set) - len(wrong & twin_set)),
        ("skeleton never in training", len(ids) - len(twin_set),
         len(ids) - len(twin_set) - len(wrong - twin_set)),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    ys = [1, 0]
    for y, (label, n, correct) in zip(ys, groups):
        rate = 100.0 * correct / n
        ax.barh(y, rate - 90, left=90, height=0.46, color=TUNED, edgecolor="none")
        ax.text(rate + 0.12, y, "%d of %d correct (%.1f%%)" % (correct, n, rate),
                va="center", ha="left", fontsize=9.5, color=INK, fontweight="bold")
        ax.text(90.06, y, "%d wrong" % (n - correct), va="center", ha="left",
                fontsize=8.5, color="white")
    ax.set_yticks(ys)
    ax.set_yticklabels(["%s\n(n = %d)" % (g[0], g[1]) for g in groups])
    ax.set_xlim(90, 100.9)
    ax.set_xticks([90, 92, 94, 96, 98, 100])
    ax.set_xticklabels(["90%", "92%", "94%", "96%", "98%", "100%"])
    ax.set_xlabel("every-decision-correct rate (axis starts at 90%)")
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Score split by whether the plan skeleton appears in training",
                 loc="left", fontsize=11, color=INK, pad=10)
    save(fig, "fig4-unseen-structure.png")


# ------------------------------------------------------------------ figure 4
def fig_per_decision(ev):
    tuned = ev["arms"]["tuned"]["per_decision"]
    base = ev["arms"]["base_unwrap"]["per_decision"]
    keys = [k for k in ["agg_fn", "attribute_op", "attribute_value", "direction",
                        "geo_count", "geo_pred", "group_by", "limit"] if k in tuned]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ys = list(range(len(keys)))[::-1]
    h = 0.36
    for y, k in zip(ys, keys):
        t, b = tuned[k], base[k]
        ax.barh(y + h / 2, t["ok"] / t["n"], height=h, color=TUNED, edgecolor="none")
        ax.barh(y - h / 2, b["ok"] / b["n"], height=h, color=BASE, edgecolor="none")
        ax.text(t["ok"] / t["n"] + 0.012, y + h / 2, "%d/%d" % (t["ok"], t["n"]),
                va="center", fontsize=8.5, color=INK)
        ax.text(b["ok"] / b["n"] + 0.012, y - h / 2, "%d/%d" % (b["ok"], b["n"]),
                va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(ys)
    ax.set_yticklabels(keys)
    ax.set_xlim(0, 1.16)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("decisions right, by decision type")
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=TUNED),
        plt.Rectangle((0, 0), 1, 1, color=BASE),
    ], labels=["tuned", "base, envelope stripped"], frameon=False, fontsize=8.5,
        loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    ax.set_title("Per-decision accuracy on the same 360 items", loc="left",
                 fontsize=11, color=INK, pad=10)
    save(fig, "fig3-per-decision.png")


# ------------------------------------------------------------------ figure 5
def fig_misses(ev, items):
    tuned = ev["arms"]["tuned"]
    reasons = tuned["reasons"]
    order = sorted([r for r in reasons if r != "correct"],
                   key=lambda r: (-reasons[r], r))
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    ys = list(range(len(order)))[::-1]
    for y, r in zip(ys, order):
        ax.barh(y, reasons[r], height=0.5, color=MISS, edgecolor="none")
        ax.text(reasons[r] + 0.05, y, "%d item%s" % (reasons[r], "" if reasons[r] == 1 else "s"),
                va="center", fontsize=9, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(order)
    ax.set_xlim(0, max(reasons[r] for r in order) * 1.6)
    ax.set_xticks(range(0, max(reasons[r] for r in order) + 1))
    ax.set_xlabel("items")
    ax.grid(axis="x", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Where the four misses fall (of 360)", loc="left",
                 fontsize=11, color=INK, pad=10)
    save(fig, "fig5-misses.png")


def main():
    ev, items, train = load()
    fig_headline(ev)
    fig_per_shape(ev, items)
    fig_unseen(ev, items, train)
    fig_per_decision(ev)
    fig_misses(ev, items)


if __name__ == "__main__":
    main()
