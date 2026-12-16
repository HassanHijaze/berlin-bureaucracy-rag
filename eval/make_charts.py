"""Build the README charts from the saved result files (no API calls).

Reads eval_results/experiments/stage1.json, stage2.json, stage3.json,
stage1_describe.json, validate.json, v1_ablation.json,
eval_results/offtopic_scores_v2.json, eval_results/component_cost.json (if present),
eval_results/answer_quality.json and eval_results/heldout_summary.json, and
writes PNGs to docs/images/. Every
number shown comes from those files.

usage: python eval/make_charts.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "eval_results" / "experiments"
OFFTOPIC = ROOT / "eval_results" / "offtopic_scores_v2.json"
ANSWERS = ROOT / "eval_results" / "answer_quality.json"
HELDOUT = ROOT / "eval_results" / "heldout_summary.json"
COMPONENTS = ROOT / "eval_results" / "component_cost.json"
# Variants on the component chart (component_cost.json labels a-h).
CHART_VARIANTS = "acdef"
# Top k values on the token-economy chart (stage3.json rows).
TOKEN_ECONOMY_KS = (3, 5, 6, 8)
# Documents in the live corpus (docs/experiments.md, Corpus: 68 documents).
DOCUMENTS = 68
OUT = ROOT / "docs" / "images"

# Reference light palette: categorical slots 1-3 (validated for every pair),
# a neutral for "not chosen", text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#b4b4b4"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Label offsets (points) of the component_buys variants that sit close together.
LABEL_OFFSETS = {"e": (8, 4), "f": (8, -22)}
LIVE = {"fusion": "w70", "rerank": 20, "top_k": 6, "cap": 2, "twins": "keep"}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
    }
)


def rows(name: str) -> list[dict]:
    """The rows of an experiment stage's result file."""
    return json.loads((EXPERIMENTS / f"{name}.json").read_text("utf-8"))["rows"]


def percent(value: float) -> str:
    """A rate as shown in the result tables (one decimal)."""
    return f"{value:.1%}"


def titles(axis: plt.Axes, title: str, subtitle: str) -> None:
    """A bold title with a smaller subtitle line under it."""
    axis.set_title(title, pad=24)
    axis.text(0, 1.025, subtitle, transform=axis.transAxes, color=TEXT_2, fontsize=9)


def finish(figure: plt.Figure, name: str, source: str, note: str = "") -> None:
    """Add the source line (and an optional note above it) and save the chart."""
    footer = f"{note}\nSource: {source}" if note else f"Source: {source}"
    figure.text(0.01, 0.01, footer, color=TEXT_2, fontsize=8, linespacing=1.6)
    figure.tight_layout(rect=(0, 0.09 if note else 0.04, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / name, facecolor="white")
    plt.close(figure)
    print(f"wrote {OUT / name}")


def label_bars(axis: plt.Axes, bars: list, texts: list[str]) -> None:
    """Direct value labels above vertical bars."""
    for bar, text in zip(bars, texts, strict=True):
        axis.annotate(
            text,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8,
        )


def stage1_chunking() -> None:
    """Hit at equal token budgets: the best chunking per method."""
    data = rows("stage1")
    chosen = {}
    for row in data:
        method = row["index"].split("-")[0]
        key = (row["budget1000_hit"], row["budget1000_mrr"])
        if method not in chosen or key > chosen[method][0]:
            chosen[method] = (key, row)
    picked = [chosen[m][1] for m in ("fixed", "semantic", "section")]
    carried = next(r for r in data if r["index"] == "section-750-0")
    if carried not in picked:
        picked.append(carried)
    labels = [r["index"] for r in picked]
    labels = [
        f"{label}\n(carried forward)" if label == "section-750-0" else label
        for label in labels
    ]

    figure, axis = plt.subplots(figsize=(8, 4.2))
    width = 0.36
    positions = range(len(picked))
    for offset, budget, color in ((-width / 2, 1000, BLUE), (width / 2, 1500, ORANGE)):
        values = [r[f"budget{budget}_hit"] for r in picked]
        bars = axis.bar(
            [p + offset for p in positions],
            values,
            width - 0.04,
            color=color,
            label=f"{budget:,} tokens",
        )
        label_bars(axis, bars, [percent(v) for v in values])
    axis.set_xticks(list(positions), labels)
    axis.set_ylim(0.6, 0.95)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_ylabel("Hit (dev, in scope)")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper left", ncols=2)
    titles(
        axis,
        "Stage 1: chunking at an equal token budget",
        "Best chunking per method (36 tried); text-embedding-3-small, "
        "m3 on the top 20",
    )
    finish(figure, "stage1_chunking.png", "eval_results/experiments/stage1.json")


def stage2_embeddings() -> None:
    """Hit@6 per embedding model (English query form)."""
    data = [r for r in rows("stage2") if r["query_form"] == "english"]
    data.sort(key=lambda r: r["hit"])
    figure, axis = plt.subplots(figsize=(8, 3.0))
    colors = [BLUE if r["model"] == "text-embedding-3-large" else NEUTRAL for r in data]
    bars = axis.barh([r["model"] for r in data], [r["hit"] for r in data], color=colors)
    for bar, row in zip(bars, data, strict=True):
        axis.annotate(
            percent(row["hit"]),
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    axis.set_xlim(0.6, 0.95)
    axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_xlabel("Hit@6 (dev, in scope)")
    axis.grid(axis="y", visible=False)
    titles(
        axis,
        "Stage 2: embedding model (chosen in blue)",
        "section-750-0, English queries, hybrid 70/30, m3 on the top 20, "
        "top 6, cap 2",
    )
    finish(figure, "stage2_embeddings.png", "eval_results/experiments/stage2.json")


def stage3_fusion_pool() -> None:
    """Hit@6 vs retrieval latency for each fusion and reranker pool."""
    data = [
        r
        for r in rows("stage3")
        if (r["top_k"], r["cap"], r["twins"])
        == (LIVE["top_k"], LIVE["cap"], LIVE["twins"])
    ]
    colors = {"w70": BLUE, "w50": ORANGE, "rrf60": AQUA}
    names = {"w70": "70/30", "w50": "50/50", "rrf60": "RRF"}
    markers = {0: "o", 20: "s", 40: "^", 80: "D"}
    figure, axis = plt.subplots(figsize=(8, 4.6))
    for fusion, color in colors.items():
        for row in (r for r in data if r["fusion"] == fusion):
            axis.scatter(
                row["latency_p50"],
                row["hit"],
                s=64,
                color=color,
                marker=markers[row["rerank"]],
                edgecolors="white",
                linewidths=1.5,
                zorder=3,
            )
    live = next(r for r in data if (r["fusion"], r["rerank"]) == (LIVE["fusion"], 20))
    axis.scatter(
        live["latency_p50"],
        live["hit"],
        s=260,
        facecolors="none",
        edgecolors=TEXT,
        linewidths=1.5,
        zorder=4,
    )
    axis.annotate(
        f"chosen: 70/30, pool 20\n{percent(live['hit'])}, {live['latency_p50']:.2f} s",
        (live["latency_p50"], live["hit"]),
        xytext=(16, -28),
        textcoords="offset points",
        color=TEXT,
        fontsize=9,
    )
    handles = [
        plt.Line2D([], [], color=c, marker="o", ls="", label=f"fusion {names[f]}")
        for f, c in colors.items()
    ] + [
        plt.Line2D(
            [],
            [],
            color=TEXT_2,
            marker=m,
            ls="",
            label=f"pool {p}" if p else "no rerank",
        )
        for p, m in markers.items()
    ]
    axis.legend(handles=handles, loc="lower right", ncols=2, fontsize=8)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axis.set_xlabel("Retrieval latency P50 (s)")
    axis.set_ylabel("Hit@6 (dev, in scope)")
    titles(
        axis,
        "Stage 3: fusion and reranker pool",
        "section-750-0, text-embedding-3-large, top 6, cap 2 (chosen point circled)",
    )
    finish(figure, "stage3_fusion_pool.png", "eval_results/experiments/stage3.json")


def validation() -> None:
    """Held-out retrieval: v1, v2 without descriptions, v2 (live)."""
    data = json.loads((EXPERIMENTS / "validate.json").read_text("utf-8"))
    # In validate.json, "v2_plain" is v2 without descriptions and "v2" the live v2.
    setups = [
        ("v1 (old)", data["v1"]["heldout"], NEUTRAL),
        ("v2 without\ndescriptions", data["v2_plain"]["heldout"], ORANGE),
        ("v2 (live)", data["v2"]["heldout"], BLUE),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for axis, key, title, form in (
        (axes[0], "hit", "Hit@6", percent),
        (axes[1], "mrr", "MRR@6", lambda v: f"{v:.3f}"),
    ):
        values = [row[key] for _, row, _ in setups]
        bars = axis.bar(
            [name for name, _, _ in setups],
            values,
            color=[color for _, _, color in setups],
            width=0.6,
        )
        label_bars(axis, bars, [form(v) for v in values])
        axis.set_ylim(0.6, 1.05)
        axis.set_title(title, fontsize=11)
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", labelsize=8)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    figure.suptitle(
        f"Retrieval on held-out ({setups[0][1]['n']} in-scope questions, "
        "without h04 and misuse tests)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    finish(figure, "validation_heldout.png", "eval_results/experiments/validate.json")


def offtopic_threshold() -> None:
    """Questions blocked by the off-topic check, per threshold."""
    data = json.loads(OFFTOPIC.read_text("utf-8"))
    thresholds = sorted(data["thresholds"], key=float)
    x = [float(t) for t in thresholds]
    out_of_scope = {
        "dev": len(data["dev_out_of_scope"]),
        "heldout": len(data["heldout_out_of_scope"]),
    }
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True)
    for group, color, name in (("dev", BLUE, "dev"), ("heldout", ORANGE, "held-out")):
        wrong = [
            len(data["thresholds"][t][group]["in_scope_blocked"]) for t in thresholds
        ]
        blocked = [
            out_of_scope[group]
            - len(data["thresholds"][t][group]["out_of_scope_passed"])
            for t in thresholds
        ]
        axes[0].plot(x, wrong, color=color, linewidth=2, label=name)
        axes[1].plot(x, blocked, color=color, linewidth=2)
    for axis in axes:
        axis.axvline(0.20, color=TEXT, linewidth=1.2)
        axis.axvline(0.27, color=TEXT_2, linewidth=1, linestyle="--")
        axis.set_xlabel("Threshold (best cosine score of the 6 chunks)")
    figure.legend(loc="upper right", ncols=2, fontsize=9)
    axes[0].annotate(
        "0.20 (live)",
        (0.20, 0),
        xytext=(-64, 30),
        textcoords="offset points",
        color=TEXT,
        fontsize=9,
    )
    axes[0].annotate(
        "0.27: highest with\n0 false blocks",
        (0.27, 0),
        xytext=(4, 60),
        textcoords="offset points",
        color=TEXT_2,
        fontsize=8,
    )
    axes[0].set_title("In-scope questions wrongly blocked", fontsize=11)
    axes[1].set_title(
        f"Out-of-scope blocked ({out_of_scope['dev']} dev, "
        f"{out_of_scope['heldout']} held-out)",
        fontsize=11,
    )
    figure.suptitle(
        "Off-topic threshold (v2 with descriptions)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    finish(figure, "offtopic_threshold.png", "eval_results/offtopic_scores_v2.json")


def verdict_bars(
    runs: list[tuple[str, dict]], total: int, title: str, name: str, source: str
) -> None:
    """One stacked bar of verdict counts per run, the first run on top.

    Args:
        runs: (label, counts) per run; counts hold complete,
            correctly_declined, incomplete, wrong, risky, wrongly_declined,
            good and total.
        total: Number of questions per run (the x-axis length).
        title: Chart title.
        name: PNG file name in docs/images/.
        source: Result file named under the chart.
    """
    groups = [
        ("complete", lambda r: r["complete"], BLUE, None),
        ("correctly declined", lambda r: r["correctly_declined"], AQUA, None),
        ("incomplete", lambda r: r["incomplete"], ORANGE, None),
        (
            "wrong, risky or wrongly declined",
            lambda r: r["wrong"] + r["risky"] + r["wrongly_declined"],
            "#7a7a7a",
            "///",
        ),
    ]
    figure, axis = plt.subplots(figsize=(8, 2.2 + 0.6 * len(runs)))
    for row_number, (_, run) in enumerate(reversed(runs)):
        left = 0
        for label, value, color, hatch in groups:
            count = value(run)
            axis.barh(
                row_number,
                count,
                left=left,
                color=color,
                hatch=hatch,
                edgecolor="white",
                linewidth=2,
                height=0.55,
                label=label if row_number == 0 else None,
            )
            if count:
                # Narrow segments get their label above the bar.
                small = count < 3
                text = str(count)
                axis.text(
                    left + count / 2,
                    row_number + (0.42 if small else 0),
                    text,
                    ha="center",
                    va="center",
                    color=TEXT if small else "white",
                    fontsize=9,
                    fontweight="bold",
                )
            left += count
        axis.text(
            total + 1,
            row_number,
            f"{run['good']}/{run['total']} good",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    axis.set_yticks(range(len(runs)), [name for name, _ in reversed(runs)])
    axis.set_xlim(0, total + 14)
    axis.set_xlabel(f"Questions (of {total})")
    axis.grid(visible=False)
    axis.set_ylim(-0.5, len(runs) - 0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), ncols=4, fontsize=8)
    axis.set_title(title)
    finish(figure, name, source)


def answer_quality() -> None:
    """Verdicts on the 100 dev questions, v1 vs v2.

    Both runs were graded with the same rule and are shown with the same
    categories.
    """
    data = json.loads(ANSWERS.read_text("utf-8"))
    runs = [("v1", data["dev_100"]["v1"]), ("v2 (live)", data["dev_100"]["v2"])]
    verdict_bars(
        runs,
        100,
        "Answer quality on the 100 dev questions",
        "answer_quality_dev.png",
        "eval_results/answer_quality.json",
    )


def heldout_answer_quality() -> None:
    """Verdicts on the 76 scored held-out questions, live setup only.

    Counts are the verdict lists in heldout_summary.json; "good" is its
    strict measure (complete or correctly declined).
    """
    data = json.loads(HELDOUT.read_text("utf-8"))
    runs = []
    for label, version in [("live setup", "v2")]:
        answers = data[version]["answers"]
        counts = {
            verdict: len(answers["verdicts"].get(verdict, []))
            for verdict in (
                "complete",
                "correctly_declined",
                "incomplete",
                "wrong",
                "risky",
                "wrongly_declined",
            )
        }
        counts["good"] = answers["good"]["part"]
        counts["total"] = answers["questions"]
        runs.append((label, counts))
    verdict_bars(
        runs,
        runs[0][1]["total"],
        f"Answer quality on the {runs[0][1]['total']} scored held-out questions",
        "answer_quality_heldout.png",
        "eval_results/heldout_summary.json",
    )


def component_ablation() -> None:
    """Hit@6 and MRR@6 per pipeline step, one panel per setup.

    Both panels use the same 106 dev questions with evidence labels, but the
    v1 and v2 setups differ (chunking, embedding model, pool), so steps are
    compared within a panel only.
    """
    v1 = json.loads((EXPERIMENTS / "v1_ablation.json").read_text("utf-8"))
    stage3 = {
        r["rerank"]: r
        for r in rows("stage3")
        if (r["fusion"], r["top_k"], r["cap"], r["twins"])
        == (LIVE["fusion"], LIVE["top_k"], LIVE["cap"], LIVE["twins"])
    }
    described = rows("stage1_describe")[0]
    panels = [
        (
            "v1 setup (old)",
            [
                ("BM25\nonly", v1["bm25"]),
                ("semantic\nonly", v1["semantic"]),
                ("+ BM25:\nhybrid 70/30", v1["hybrid"]),
                ("+ reranker\n(pool 80)", v1["hybrid_rerank"]),
            ],
        ),
        (
            "v2 setup (live)",
            [
                ("hybrid 70/30,\nno reranker", stage3[0]),
                ("+ reranker\n(pool 20)", stage3[LIVE["rerank"]]),
                ("+ chunk\ndescriptions", described),
            ],
        ),
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 4.0), sharey=True, gridspec_kw={"width_ratios": [4, 3]}
    )
    width = 0.38
    for axis, (title, steps) in zip(axes, panels, strict=True):
        positions = range(len(steps))
        for offset, key, color, name, form in (
            (-width / 2, "hit", BLUE, "Hit@6", percent),
            (width / 2, "mrr", ORANGE, "MRR@6", lambda v: f"{v:.3f}"),
        ):
            values = [row[key] for _, row in steps]
            bars = axis.bar(
                [p + offset for p in positions],
                values,
                width - 0.04,
                color=color,
                label=name,
            )
            label_bars(axis, bars, [form(v) for v in values])
        axis.set_xticks(list(positions), [label for label, _ in steps])
        axis.tick_params(axis="x", labelsize=8)
        axis.set_ylim(0.3, 1.0)
        axis.set_title(title, fontsize=11)
        axis.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", ncols=2, fontsize=8)
    figure.suptitle(
        f"What each retrieval step buys (dev, {stage3[0]['n']} questions "
        "with evidence labels)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TEXT,
    )
    finish(
        figure,
        "component_ablation.png",
        "eval_results/experiments/v1_ablation.json, stage3.json, "
        "stage1_describe.json",
        note="Same questions in both panels, different setups: compare steps "
        "within a panel.",
    )


def quality_vs_latency() -> None:
    """MRR@6 against retrieval latency for the v2 setups with both measured."""
    stage3 = {
        r["rerank"]: r
        for r in rows("stage3")
        if (r["fusion"], r["top_k"], r["cap"], r["twins"])
        == (LIVE["fusion"], LIVE["top_k"], LIVE["cap"], LIVE["twins"])
    }
    described = rows("stage1_describe")[0]
    points = [
        ("no reranker", stage3[0], (8, -14)),
        ("reranker, pool 20", stage3[20], (10, -4)),
        ("reranker, pool 40", stage3[40], (-30, -18)),
        ("reranker, pool 80", stage3[80], (-60, 10)),
        ("+ chunk descriptions,\npool 20 (live)", described, (12, -8)),
    ]
    figure, axis = plt.subplots(figsize=(8, 4.2))
    for label, row, offset in points:
        live = row is described
        axis.scatter(
            row["latency_p50"],
            row["mrr"],
            s=80 if live else 64,
            color=BLUE if live else NEUTRAL,
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        axis.annotate(
            f"{label}\n{row['mrr']:.3f}, {row['latency_p50']:.2f} s",
            (row["latency_p50"], row["mrr"]),
            xytext=offset,
            textcoords="offset points",
            color=TEXT,
            fontsize=8,
        )
    axis.set_xlim(0, 3.2)
    axis.set_ylim(0.57, 0.72)
    axis.set_xlabel("Retrieval latency P50 (s)")
    axis.set_ylabel("MRR@6 (dev, in scope)")
    titles(
        axis,
        "Ranking quality vs retrieval latency (v2 setup)",
        "section-750-0, text-embedding-3-large, hybrid 70/30, top 6, cap 2",
    )
    finish(
        figure,
        "quality_vs_latency.png",
        "eval_results/experiments/stage3.json, stage1_describe.json",
        note="The descriptions point comes from a separate run on the same "
        "106 questions.",
    )


def component_buys() -> None:
    """MRR@6 against retrieval latency per variant: dev labelled, held-out shown.

    Reads the retrieval part of component_cost.json; skipped until that file
    exists. Verdicts are decided on dev, so the dev points carry the labels;
    held-out points only confirm. BM25 only is left out: its latency includes
    the query embedding it does not use. Latency is on x because the
    retrieval variants differ in time, not in cost.
    """
    if not COMPONENTS.exists():
        print(f"skipped component_buys.png: no {COMPONENTS.name} yet")
        return
    data = json.loads(COMPONENTS.read_text("utf-8"))["retrieval"]
    figure, axis = plt.subplots(figsize=(8, 4.6))
    for name, color, labelled in (("dev", BLUE, True), ("heldout", ORANGE, False)):
        # b) has no comparable latency; g) and h) (no BM25) sit on d) and e).
        rows = [r for r in data[name] if r["variant"][0] in CHART_VARIANTS]
        axis.scatter(
            [r["latency_p50"] for r in rows],
            [r["mrr"] for r in rows],
            s=64,
            color=color,
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
            label=f"{'dev' if labelled else 'held-out'} "
            f"({data['meta'][name + '_questions']} questions)",
        )
        if labelled:
            for row in rows:
                axis.annotate(
                    f"{row['variant']}\n{row['mrr']:.3f}, {row['latency_p50']:.2f} s",
                    (row["latency_p50"], row["mrr"]),
                    xytext=LABEL_OFFSETS.get(row["variant"][0], (8, -4)),
                    textcoords="offset points",
                    color=TEXT,
                    fontsize=8,
                )
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, fontsize=8)
    axis.set_xlim(0, 1.15)
    axis.set_xlabel("Retrieval latency P50, from recorded call times (s)")
    axis.set_ylabel("MRR@6 (in scope)")
    titles(
        axis,
        "What each component buys",
        "Verdicts on dev (labelled); held-out shown only to confirm; top 6, cap 2",
    )
    finish(figure, "component_buys.png", "eval_results/component_cost.json")


def context_growth() -> None:
    """Input tokens per question: whole corpus in the prompt vs retrieval.

    The whole-corpus line scales the measured corpus tokens (component_cost.json,
    tiktoken) linearly with the number of documents: a projection, not a
    measurement. The retrieval line is the measured mean answer-model input
    of the dev answer run, flat. No context-window line: its size is not in
    config.py or docs/.
    """
    if not COMPONENTS.exists():
        print(f"skipped context_growth.png: no {COMPONENTS.name} yet")
        return
    data = json.loads(COMPONENTS.read_text("utf-8"))
    corpus = data["corpus_tokens"]["tokens"]
    rag = data["answers"]["dev"]["mean_tokens"]["answer"]["input"]
    documents = [DOCUMENTS * step for step in range(1, 11)]
    whole = [corpus * n / DOCUMENTS for n in documents]
    figure, axis = plt.subplots(figsize=(8, 4.2))
    axis.plot(documents, whole, color=ORANGE, linewidth=2)
    axis.plot(documents, [rag] * len(documents), color=BLUE, linewidth=2)
    axis.annotate(
        f"whole corpus in the prompt\n{corpus:,} tokens at {DOCUMENTS} documents",
        (documents[1], whole[1]),
        xytext=(8, 6),
        textcoords="offset points",
        color=TEXT,
        fontsize=8,
    )
    axis.annotate(
        f"retrieval (top 6 chunks): {rag:,.0f} tokens",
        (documents[-1], rag),
        xytext=(-4, 8),
        textcoords="offset points",
        ha="right",
        color=TEXT,
        fontsize=8,
    )
    axis.set_xlim(0, documents[-1] * 1.03)
    axis.set_ylim(0, whole[-1] * 1.08)
    axis.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    )
    axis.set_xlabel("Documents in the corpus")
    axis.set_ylabel("Input tokens per question")
    titles(
        axis,
        "Do we need retrieval at all?",
        "Answer-model input tokens per question (dev averages, "
        f"{data['corpus_tokens']['encoding']})",
    )
    finish(
        figure,
        "context_growth.png",
        "eval_results/component_cost.json",
        note="Whole-corpus line: a linear projection from today's "
        f"{DOCUMENTS} documents, not a measurement.",
    )


def token_economy() -> None:
    """Dev Hit@k against context tokens per question for the live ranking.

    One point per top k (3, 5, 6, 8) from the stage 3 rows of the live
    ranking: fusion w70, reranker pool 20, cap 2 per file, both language
    twins kept (the live app never drops a twin; validate.py's v2 setup).
    Context tokens are the mean tokens of the top k chunk texts per question
    (metrics.context_tokens). Stops if the filter does not give exactly one
    row per k.
    """
    rows = json.loads((EXPERIMENTS / "stage3.json").read_text("utf-8"))["rows"]
    live = [
        r
        for r in rows
        if r["fusion"] == "w70"
        and r["rerank"] == 20
        and r["cap"] == 2
        and r["twins"] == "keep"
        and r["top_k"] in TOKEN_ECONOMY_KS
    ]
    ks = sorted(r["top_k"] for r in live)
    if ks != sorted(TOKEN_ECONOMY_KS):
        raise SystemExit(f"token_economy: expected one row per k, got k = {ks}")
    live.sort(key=lambda r: r["top_k"])
    tokens = [r["context_tokens"] for r in live]
    hits = [100 * r["hit"] for r in live]
    figure, axis = plt.subplots(figsize=(8, 4.4))
    axis.plot(tokens, hits, color=BLUE, linewidth=2, zorder=2)
    for row, x, y in zip(live, tokens, hits, strict=True):
        current = row["top_k"] == 6
        axis.scatter(
            [x],
            [y],
            s=96 if current else 64,
            color=ORANGE if current else BLUE,
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        axis.annotate(
            f"k = {row['top_k']}{' (live)' if current else ''}\n"
            f"{y:.1f}%, {x:,.0f} tokens",
            (x, y),
            xytext=(-8, 10) if row["top_k"] == 8 else (8, -22),
            ha="right" if row["top_k"] == 8 else "left",
            textcoords="offset points",
            color=TEXT,
            fontsize=8,
            fontweight="bold" if current else "normal",
        )
    axis.set_xlim(0, max(tokens) * 1.15)
    axis.set_ylim(min(hits) - 8, 100)
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    axis.set_xlabel("Context tokens per question (top k chunk texts, dev mean)")
    axis.set_ylabel("Dev Hit@k (in scope)")
    titles(
        axis,
        "Token economy",
        f"Live ranking (hybrid 70/30, reranker top 20, cap 2); "
        f"{live[0]['n']} dev questions",
    )
    finish(figure, "token_economy.png", "eval_results/experiments/stage3.json")


def main() -> None:
    """Build every chart."""
    stage1_chunking()
    stage2_embeddings()
    stage3_fusion_pool()
    validation()
    offtopic_threshold()
    answer_quality()
    heldout_answer_quality()
    component_ablation()
    quality_vs_latency()
    component_buys()
    context_growth()
    token_economy()


if __name__ == "__main__":
    main()
