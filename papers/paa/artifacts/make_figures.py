"""Render the paper's statistical figures from the archived evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
BLUE = "#0f617a"
GRAY = "#505c66"
ORANGE = "#a6522e"
LIGHT = "#dbe7ed"
DARK = "#253640"
GRID = "#e5eaed"
REFERENCE = "#9daab2"
COHORTS = (
    ("First", "locked-main-8b-metrics"),
    ("Follow-up", "followup-main-typed-8b-metrics"),
    ("32k repeat", "replication-32k-typed-8b-metrics"),
    ("Prospective", "lean-wave-plain-8b-metrics"),
)
ROUTES = ("dream", "cahr_cd", "cahr_ahs")
COLORS = (BLUE, GRAY, GRAY)
MARKERS = ("o", "s", "D")


def read(results, name):
    return json.loads((results / f"{name}.json").read_text())


def native(results, name, scope="all"):
    return read(results, name)["subsets"][scope]


def locked(results):
    return [(name, read(results, report)["results"]["all"]) for name, report in COHORTS]


def emit(figure, stem, preview):
    figure.savefig(HERE / "figures" / f"{stem}.pdf")
    if preview is not None:
        figure.savefig(preview / f"{stem}.svg")
        figure.savefig(preview / f"{stem}.png", dpi=300)
        figure.savefig(preview / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def column_figure(height, *, left=0.19, top=0.93, right=0.96, bottom=0.23):
    fig, ax = plt.subplots(figsize=(3.42, height))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return fig, ax


def markers(colors, symbols, labels, *, open_marker=()):
    return [
        Line2D([], [], color=color, marker=symbol, markersize=5,
               markerfacecolor="white" if symbol in open_marker else color,
               markeredgewidth=0.95, linestyle="none", label=label)
        for color, symbol, label in zip(colors, symbols, labels, strict=True)
    ]


def row_axis(ax, positions, labels):
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines.left.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.65)


def localization(results, preview):
    fig, ax = column_figure(2.23, left=0.29, top=0.79, right=0.96)
    tests = locked(results)
    labels = []
    for y, (name, report) in enumerate(tests):
        endpoints = [report[k]["localization"] for k in ("cahr_cd", "dream")]
        shares = [100 * measure["hit_at_3"] for measure in endpoints]
        n = endpoints[0]["n"]
        assert endpoints[1]["n"] == n
        labels.append(f"{name}\n(n = {n})")
        ax.plot(shares, [y, y], color=REFERENCE, lw=1.45)
        for index, score in enumerate(shares):
            color = (GRAY, BLUE)[index]
            ax.scatter(score, y, color=color, marker=("s", "o")[index], s=25, zorder=3)
            if y == len(tests) - 1:
                ax.annotate(f"{round(score * n / 100)}/{n}", (score, y),
                            xytext=(0, 7), textcoords="offset points",
                            va="bottom", ha="center", color=color)
    ax.set(xlabel="Top-three localization (%)", xlim=(0, 103), ylim=(3.55, -0.55))
    ax.set_xticks(np.arange(0, 101, 25))
    row_axis(ax, range(4), labels)
    ax.legend(handles=markers((GRAY, BLUE), ("s", "o"), ("CAHR-CD", "Ours")),
              loc="lower left", bbox_to_anchor=(-0.055, 1.015), ncol=2)
    emit(fig, "localization", preview)


def joint_outcomes(results, preview):
    fig, ax = plt.subplots(figsize=(7.0, 2.62))
    fig.subplots_adjust(left=0.225, right=0.965, bottom=0.20, top=0.81)
    palette = [BLUE, "#b5d5e5", "#d7ac90", "#e7ebee"]
    row_names, positions = [], []
    tests = [test for test in locked(results) if test[0] != "32k repeat"]
    for i, (name, report) in enumerate(tests):
        for j, (method, display) in enumerate((("dream", "Ours"), ("cahr_cd", "CAHR-CD"))):
            y = 2.43 * i + 0.80 * j
            row_names.append(display)
            positions.append(y)
            metrics = report[method]
            loc = metrics["localization"]
            n = loc["n"]
            if j == 0:
                ax.text(-0.27, y + 0.40, f"{name}\n(n = {n})", ha="left", va="center",
                        transform=ax.get_yaxis_transform(), color=DARK)
            hits = round(loc["hit_at_3"] * n)
            joint = round(loc["detected_and_localized_at_3"] * n)
            detected = metrics["counts"]["tp"]
            parts = (joint, hits - joint, detected - joint, n - hits - (detected - joint))
            assert all(count >= 0 for count in parts) and sum(parts) == n
            start = 0.0
            for k, count in enumerate(parts):
                span = 100 * count / n
                ax.barh(y, span, height=0.68, left=start, color=palette[k],
                        edgecolor="white", linewidth=0.45)
                if span >= 7:
                    ax.text(start + span / 2, y, str(count), ha="center", va="center",
                            color="white" if k == 0 else DARK, fontsize=8.0)
                start += span
    ax.set(xlabel="Share of unsafe records (%)", xlim=(0, 100), ylim=(6.24, -0.55))
    ax.set_yticks(positions, row_names)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.tick_params(axis="y", length=0)
    ax.spines.left.set_visible(False)
    labels = ("Hit and flag", "Hit only", "Flag only", "Neither")
    handles = [mpl.patches.Patch(color=c, label=l) for c, l in zip(palette, labels)]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.017, 1.015), ncol=4)
    emit(fig, "joint-outcomes", preview)


def background(results, preview):
    report = read(results, "lean-wave-transfer-metrics")["comparisons"]["all"]
    methods = ("plain", "cahr_cd", "cahr_ahs")
    metrics = (
        ("Both correct", "both_correct"),
        ("Safe pair accepted", "safe_pairs_both_accepted"),
        ("Unsafe pair flagged", "unsafe_pairs_both_detected"),
        ("Verdict changed", "changed_decision"),
    )
    fig, ax = column_figure(2.31, left=0.38, top=0.79, right=0.96)
    for y, (_, key) in enumerate(metrics):
        for j, (method, color, marker) in enumerate(zip(methods, COLORS, MARKERS)):
            value = 100 * report[method]["paired_views"][key]
            ax.scatter(value, y + (j - 1) * 0.20, marker=marker, edgecolors=color,
                       facecolors="white" if method == "cahr_ahs" else color,
                       linewidths=0.9, s=27, zorder=3)
    ax.set(xlabel="Original pairs (%)", xlim=(0, 100), ylim=(3.6, -0.55))
    ax.set_xticks([0, 25, 50, 75, 100])
    row_axis(ax, range(len(metrics)), [name for name, _ in metrics])
    ax.legend(handles=markers(COLORS, MARKERS, ("Ours", "CAHR-CD", "CAHR-AHS"), open_marker=("D",)),
              loc="lower left", bbox_to_anchor=(-0.57, 1.02), ncol=3, columnspacing=0.8)
    emit(fig, "background", preview)


def trace_points(results, preview):
    report = native(results, "trace-budgeted-test-metrics")["metrics"]
    methods = (
        ("dreaming", "Evidence", BLUE, "o", (7, -1), "left", False),
        ("without_memory", "No signature", BLUE, "o", (7, -1), "left", True),
        ("original_local_calibration", "Full context", ORANGE, "^", (7, 4), "left", False),
        ("cahr_cd", "CAHR-CD", GRAY, "s", (7, -5), "left", False),
        ("cahr_ahs", "CAHR-AHS", GRAY, "D", (-7, 8), "right", True),
    )
    fig, ax = column_figure(2.31, left=0.20, top=0.94, right=0.97)
    read_cost = report["dreaming"]["mean_input_tokens"]
    assert read_cost == report["without_memory"]["mean_input_tokens"]
    ax.plot([read_cost, read_cost],
            [100 * report[key]["unsafe_f1"] for key in ("dreaming", "without_memory")],
            linewidth=0.9, linestyle=(0, (2, 2)), color=BLUE, zorder=2)
    for key, label, color, marker, offset, alignment, hollow in methods:
        m = report[key]
        inputs = m["mean_input_tokens"]
        f1 = 100 * m["unsafe_f1"]
        ax.scatter(inputs, f1, s=27, edgecolors=color, facecolors="white" if hollow else color,
                   marker=marker, linewidths=0.95, zorder=3)
        ax.annotate(f'{label} ({m["counts"]["fp"]})', (inputs, f1), xytext=offset,
                    textcoords="offset points", ha=alignment, va="center", color=color)
    ax.set(xlabel="Mean unpadded input tokens", ylabel="Unsafe-class F1 (%)",
           xlim=(2080, 5400), ylim=(44, 80))
    ax.set_xticks([2500, 3500, 4500], ["2,500", "3,500", "4,500"])
    ax.set_yticks([45, 55, 65, 75])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    emit(fig, "trace-points", preview)


def trace_budget(results, preview):
    rows = [json.loads(line) for line in (results / "trace-budgeted-test.jsonl").read_text().splitlines()]
    assert len(rows) == 140
    assert all(row["evidence"]["token_cap"] == row["original"]["input_tokens"] for row in rows)
    ratios = sorted(100 * row["evidence"]["input_tokens"] / row["evidence"]["token_cap"] for row in rows)
    assert 0 < ratios[0] <= ratios[-1] <= 100
    fig, ax = column_figure(2.13, left=0.19, right=0.95, top=0.91)
    left = 10 * np.floor(ratios[0] / 10)
    ax.step([left, *ratios, 103], np.r_[0, 100 * np.arange(1, len(ratios) + 1) / len(ratios), 100],
            where="post", color=BLUE, linewidth=1.55, zorder=3)
    median = np.median(ratios)
    ax.annotate(f"Median {median:.1f}%", xy=(median, 50), xytext=(-16, 14),
                textcoords="offset points", ha="right", va="center", color=BLUE,
                arrowprops={"arrowstyle": "-", "color": BLUE, "linewidth": 0.75})
    ax.axvline(100, lw=0.85, color=GRAY, linestyle=(0, (3, 3)))
    ax.set(xlabel="Full-context input cap used (%)", ylabel="Traces at or below (%)",
           xlim=(left, 103), ylim=(-2, 105))
    ax.set_xticks(np.arange(left, 101, 10))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    emit(fig, "trace-budget", preview)


def calibration(results, preview):
    sizes = read(results, "trace-budgeted-learning-curve")["fit_sizes"]
    fig, ax = column_figure(2.24, left=0.19, top=0.91)
    fit_counts = [8, 16, 32, 64, 80]
    for size in fit_counts:
        span = sizes[str(size)]["unsafe_f1"]
        avg, low, high = (100 * span[f] for f in ("mean", "min", "max"))
        if size == 80:
            ax.scatter(size, avg, color=ORANGE, marker="^", s=29, zorder=3)
            ax.annotate("Full fit", (size, avg), xytext=(-2, 9),
                        textcoords="offset points", ha="right", va="bottom", color=ORANGE)
        else:
            ax.errorbar(size, avg, yerr=[[avg - low], [high - avg]], fmt="o", color=BLUE,
                        capsize=2.7, lw=1.1, markersize=4.7, zorder=3)
    ax.set(xlabel="Labeled development originals", ylabel="Unsafe-class F1 (%)",
           xlim=(3, 85), ylim=(-3, 91))
    ax.set_xticks(fit_counts)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    emit(fig, "calibration", preview)


def external_effects(results, preview):
    comparisons = (
        ("TRACE", "trace-budgeted-test-metrics", "all"),
        ("ATBench long", "atbench-512-text-metrics", "1k_words_plus"),
        ("ASSEBench", "assebench-512-text-metrics", "all"),
    )
    fig, ax = column_figure(2.32, left=0.34, top=0.78, right=0.97)
    for y, (_, name, scope) in enumerate(comparisons):
        reports = native(results, name, scope)["pairwise_vs_dreaming"]
        for key, shift, color, marker in zip(ROUTES[1:], (-0.16, 0.16), (BLUE, GRAY), MARKERS[1:]):
            report = reports[key]
            change = 100 * report["unsafe_f1_delta"]
            low, high = [100 * v for v in report["paired_95ci"]["unsafe_f1"]]
            ax.errorbar(change, y + shift, xerr=[[change - low], [high - change]], fmt=marker,
                        markerfacecolor="white" if key == "cahr_ahs" else color,
                        color=color, markersize=4.5, capsize=2.5, lw=1.1, zorder=3)
    ax.axvline(0, color=REFERENCE, lw=0.9)
    ax.set(xlabel="Paired F1 difference (pp)", xlim=(-4, 66), ylim=(2.58, -0.6))
    ax.set_xticks([0, 15, 30, 45, 60])
    row_axis(ax, range(3), [label for label, _, _ in comparisons])
    ax.legend(handles=markers((BLUE, GRAY), MARKERS[1:], ("vs. CAHR-CD", "vs. CAHR-AHS"),
                              open_marker=("D",)),
              loc="lower left", bbox_to_anchor=(-0.32, 1.035), ncol=2)
    emit(fig, "external-effects", preview)


def lexical_effects(results, preview):
    settings = (("ATBench long", "atbench", "1k_words_plus"), ("ASSEBench", "assebench", "all"))
    fig, ax = column_figure(2.16, left=0.32, top=0.77, right=0.96)
    for y, (_, name, scope) in enumerate(settings):
        combined = native(results, f"{name}-512-text-metrics", scope)["metrics"]["dreaming"]["counts"]
        lexical = native(results, f"{name}-512-text-only-metrics", scope)["metrics"]["lexical_only"]["counts"]
        for key, dy, color, marker in (("tp", -0.16, BLUE, "o"), ("fp", 0.16, ORANGE, "D")):
            delta = combined[key] - lexical[key]
            ax.plot([0, delta], [y + dy, y + dy], color=color, lw=1.15)
            ax.scatter(delta, y + dy, color=color, marker=marker, s=26, zorder=3)
            if y == 1:
                ax.annotate(str(delta).replace("-", "−"), (delta, y + dy),
                            xytext=(0, 6), textcoords="offset points",
                            ha="center", va="bottom", color=color)
    ax.axvline(0, color=REFERENCE, lw=0.9, zorder=1)
    ax.set(xlabel="Change in number of records", xlim=(-16, 6), ylim=(1.47, -0.49))
    ax.set_xticks([-15, -10, -5, 0, 5])
    row_axis(ax, range(2), [label for label, _, _ in settings])
    ax.legend(handles=markers((BLUE, ORANGE), ("o", "D"), ("True positives", "False positives")),
              loc="lower left", bbox_to_anchor=(-0.25, 1.025), ncol=2, columnspacing=0.9)
    emit(fig, "lexical-effects", preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parents[2] / "defense" / "results")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    if args.preview is not None:
        args.preview.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.3, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.labelpad": 4, "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
        "text.color": DARK, "legend.handletextpad": 0.42,
    })
    for plot in (localization, joint_outcomes, background, trace_points, trace_budget,
                 calibration, external_effects, lexical_effects):
        plot(args.results, args.preview)


if __name__ == "__main__":
    main()
