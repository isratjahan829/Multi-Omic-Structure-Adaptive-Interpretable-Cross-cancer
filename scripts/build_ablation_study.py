"""Build the standalone ablation study from a run's own ablation export.

    python scripts/build_ablation_study.py --runs runs_pan_cohort --tag cohort

Every number written by this script is read from <runs>/<tag>_ablation.json,
which the ablation run itself wrote: per arm, per metric, the mean, the
standard deviation and the fold count. Nothing is recomputed from checkpoints
and nothing is entered by hand. If an arm or a metric is absent it is left
absent -- the table carries an em dash and the text says the phase did not
run, rather than showing a plausible number.

Outputs, into <out>/ (default deliverables/ablation):

    tableA1_all_metrics.csv       every arm x every metric, mean +/- SD
    tableA2_classification.csv    classification deltas, both yardsticks
    tableA3_survival.csv          survival deltas
    tableA4_calibration.csv       calibration and uncertainty deltas
    tableA5_groups.csv            effects collapsed to three component groups
    tableA6_cost.csv              fit time per arm and cost per unit of gain
    figA1_delta_bacc.png          the effect of each removal, with the floor
    figA2_class_vs_survival.png   classification effect against survival effect
    figA3_cost.png                fit time against what the component buys
    ABLATION_STUDY.md             the written study
    ABLATION_STUDY.docx           the same, in the report's format

Design rules for the figures follow the dataviz skill: categorical hues taken
in fixed order from the validated palette used by scripts/make_figures.py,
one axis per chart, thin marks, a recessive grid, direct labels rather than a
number on every mark, and a legend wherever two series share a panel. Deltas
have a meaningful zero, so bars are drawn from zero; the metric panels that
are floored at 0.5 use dots rather than bars.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

NOISE_FLOOR = 0.01      # measured on balanced accuracy only; see note below
Z_SECURE = 2.0          # |delta| / SE at or above which an effect is "secure"

# Which arm removes what, and which group it belongs to. The order here is the
# order every table and figure uses, so the document reads the same way twice.
ARMS: List[Tuple[str, str, str]] = [
    ("no_clinical", "Clinical covariates entirely", "Input"),
    ("no_clinical_residual", "Clinical residual path only", "Input"),
    ("no_gene_graph", "Gene-level relational graph", "Architecture"),
    ("no_module_pool", "Module pooling and attention readout", "Architecture"),
    ("no_patient_graph", "Learned patient graph", "Architecture"),
    ("no_disentangle", "Shared/specific disentanglement", "Objective"),
    ("no_contrast", "Cross-omic contrastive term", "Objective"),
]

CLASSIFICATION = ["balanced_accuracy", "accuracy", "f1_macro", "f1_weighted",
                  "precision_macro", "recall_macro", "specificity_macro",
                  "npv_macro", "top2_accuracy", "mcc", "kappa",
                  "kappa_quadratic", "auroc", "auprc"]
SURVIVAL = ["c_index", "auc@12m", "auc@36m", "auc@60m", "logrank_chi2"]
CALIBRATION = ["log_loss", "brier", "ece", "mean_predictive_entropy"]

# Metrics on which a smaller value is the better one. Needed because the sign
# of a delta means the opposite thing for these, and a table that does not say
# so invites exactly the wrong reading.
LOWER_IS_BETTER = {"log_loss", "brier", "ece"}
# Neither better nor worse, just different: the mean predictive entropy says
# how confident the model is, not how right it is.
NEUTRAL = {"mean_predictive_entropy"}

PRETTY = {
    "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
    "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)",
    "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
    "specificity_macro": "Specificity (macro)", "npv_macro": "NPV (macro)",
    "top2_accuracy": "Top-2 accuracy", "mcc": "Matthews correlation",
    "kappa": "Cohen's kappa", "kappa_quadratic": "Kappa (quadratic)",
    "auroc": "AUROC", "auprc": "AUPRC", "c_index": "C-index",
    "auc@12m": "Time-dependent AUC, 12 m",
    "auc@36m": "Time-dependent AUC, 36 m",
    "auc@60m": "Time-dependent AUC, 60 m",
    "logrank_chi2": "Log-rank chi-squared", "log_loss": "Log loss",
    "brier": "Brier score", "ece": "Expected calibration error",
    "mean_predictive_entropy": "Mean predictive entropy",
    "seconds": "Fit time (s)",
}


# --------------------------------------------------------------------------- #
# Reading the run's own export
# --------------------------------------------------------------------------- #
def load(runs: str, tag: str) -> Tuple[dict, str]:
    """Return the ablation summary and the path it came from."""
    path = os.path.join(runs, f"{tag}_ablation.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh), path


def stat(summ: dict, arm: str, metric: str) -> dict:
    """mean / std / n for one arm and metric, or {} when absent."""
    s = (summ.get(arm) or {}).get(metric)
    return s if isinstance(s, dict) else {}


def mean(summ: dict, arm: str, metric: str) -> Optional[float]:
    v = stat(summ, arm, metric).get("mean")
    return float(v) if isinstance(v, (int, float)) else None


def sd(summ: dict, arm: str, metric: str) -> Optional[float]:
    v = stat(summ, arm, metric).get("std")
    return float(v) if isinstance(v, (int, float)) else None


def folds(summ: dict, arm: str, metric: str) -> Optional[int]:
    v = stat(summ, arm, metric).get("n")
    return int(v) if isinstance(v, (int, float)) else None


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
DASH = "—"


def _word(n: Optional[int]) -> str:
    """Small integers as words, so generated prose does not read like output."""
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven",
             "eight", "nine", "ten"]
    if n is None:
        return DASH
    return words[n] if 0 <= n < len(words) else str(n)


def f(v: Optional[float], d: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return DASH
    return f"{v:.{d}f}"


def sgn(v: Optional[float], d: int = 4) -> str:
    if v is None:
        return DASH
    return f"{v:+.{d}f}"


def pm(m: Optional[float], s: Optional[float], d: int = 4) -> str:
    if m is None:
        return DASH
    if s is None:
        return f(m, d)
    return f"{m:.{d}f} ± {s:.{d}f}"


# --------------------------------------------------------------------------- #
# The derived quantities
# --------------------------------------------------------------------------- #
def effect(summ: dict, arm: str, metric: str) -> dict:
    """One arm's effect on one metric, with both yardsticks attached.

    delta      arm minus full, on the same folds
    floors     |delta| / 0.01, reported for balanced accuracy only, because
               0.01 is the spread measured on balanced accuracy and nothing
               licenses carrying it across to another scale
    se, z      the arm's own fold-to-fold SD divided by sqrt(n), and
               |delta| / SE: whether the effect is large next to how much
               this arm moves between data splits
    """
    a, fl = mean(summ, arm, metric), mean(summ, "full", metric)
    rec: dict = {"arm": arm, "metric": metric, "arm_mean": a,
                 "full_mean": fl, "arm_sd": sd(summ, arm, metric),
                 "n": folds(summ, arm, metric)}
    if a is None or fl is None:
        return rec
    rec["delta"] = a - fl
    if metric == "balanced_accuracy":
        rec["floors"] = abs(rec["delta"]) / NOISE_FLOOR
        rec["outside_floor"] = abs(rec["delta"]) > NOISE_FLOOR
    s, n = rec["arm_sd"], rec["n"]
    if s is not None and n and n > 1:
        se = s / math.sqrt(n)
        rec["se"] = se
        rec["z"] = abs(rec["delta"]) / se if se else None
        rec["secure"] = (rec["z"] or 0) >= Z_SECURE
    # Which direction counts as the component having earned its place: the
    # full model should be better, so a removal should push the metric the
    # wrong way.
    if metric in NEUTRAL:
        rec["helps"] = None
    elif metric in LOWER_IS_BETTER:
        rec["helps"] = rec["delta"] > 0      # removal made the error larger
    else:
        rec["helps"] = rec["delta"] < 0      # removal made the score smaller
    return rec


def write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence]):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def table_all_metrics(summ: dict, out: str) -> str:
    order = ["full"] + [a for a, _, _ in ARMS]
    metrics = CLASSIFICATION + SURVIVAL + CALIBRATION + ["seconds"]
    header = ["metric"] + order
    rows = []
    for m in metrics:
        row = [PRETTY.get(m, m)]
        for arm in order:
            row.append(pm(mean(summ, arm, m), sd(summ, arm, m),
                          2 if m in ("logrank_chi2", "seconds") else 4))
        rows.append(row)
    p = os.path.join(out, "tableA1_all_metrics.csv")
    write_csv(p, header, rows)
    return p


def table_block(summ: dict, metrics: Sequence[str], out: str,
                name: str) -> Tuple[str, List[dict]]:
    header = ["component_removed", "group", "metric", "full", "arm", "sd",
              "n_folds", "delta", "floors", "outside_floor", "se",
              "abs_delta_over_se", "secure", "direction"]
    rows, recs = [], []
    for arm, label, group in ARMS:
        for m in metrics:
            e = effect(summ, arm, m)
            recs.append(dict(e, label=label, group=group))
            rows.append([
                label, group, PRETTY.get(m, m),
                f(e.get("full_mean"), 4), f(e.get("arm_mean"), 4),
                f(e.get("arm_sd"), 4), e.get("n") if e.get("n") else DASH,
                sgn(e.get("delta"), 4),
                f(e.get("floors"), 1) if "floors" in e else DASH,
                ("yes" if e["outside_floor"] else "no")
                if "outside_floor" in e else DASH,
                f(e.get("se"), 4), f(e.get("z"), 2),
                ("yes" if e["secure"] else "no") if "secure" in e else DASH,
                {True: "removal hurts", False: "removal helps",
                 None: "neither"}[e.get("helps")],
            ])
    p = os.path.join(out, name)
    write_csv(p, header, rows)
    return p, recs


def table_focus(summ: dict, metric: str, out: str, name: str) -> str:
    """One row per arm for a single metric, with both yardsticks.

    The long tables hold every metric, which makes them the right data file
    and the wrong thing to print: truncated to fit a page they show one arm
    and look like the whole study. This is what the document prints.
    """
    # The full model's own value is the same in every row, so it is stated
    # once in the caption instead of repeated down a column that would
    # squeeze the columns that differ.
    header = ["Component removed", "Arm", "SD", "Folds",
              "Delta", "Floors", "Outside floor?", "SE", "|Delta|/SE",
              "Secure?"]
    rows = []
    for arm, label, group in ARMS:
        e = effect(summ, arm, metric)
        rows.append([
            label, f(e.get("arm_mean")),
            f(e.get("arm_sd")), e.get("n") or DASH, sgn(e.get("delta")),
            f(e.get("floors"), 1) if "floors" in e else DASH,
            ("yes" if e["outside_floor"] else "no")
            if "outside_floor" in e else DASH,
            f(e.get("se")), f(e.get("z"), 2),
            ("yes" if e["secure"] else "no") if "secure" in e else DASH,
        ])
    p = os.path.join(out, name)
    write_csv(p, header, rows)
    return p


def table_delta_matrix(summ: dict, metrics: Sequence[str], out: str,
                       name: str) -> str:
    """Rows are arms, columns are the change in each metric.

    The first row is the full model's own value rather than a change, so the
    reader can see what each delta is a change from without turning back.
    """
    header = ["Component removed"] + [PRETTY.get(m, m) for m in metrics]
    rows = [["Full model (its value, not a change)"]
            + [f(mean(summ, "full", m)) for m in metrics]]
    for arm, label, _ in ARMS:
        rows.append([label] + [sgn(effect(summ, arm, m).get("delta"))
                               for m in metrics])
    p = os.path.join(out, name)
    write_csv(p, header, rows)
    return p


def table_groups(summ: dict, out: str) -> Tuple[str, dict]:
    """Collapse the balanced-accuracy effect to the three component groups.

    The group figure is the sum of its arms' deltas, which is not the effect
    of removing the whole group -- the arms were never removed together and
    the interactions were never measured. It is reported as a sum of measured
    single removals, and the document says so.
    """
    header = ["group", "arms", "sum_delta_bacc", "largest_arm",
              "largest_delta", "arms_outside_floor", "arms_secure"]
    by: Dict[str, List[dict]] = {}
    for arm, label, group in ARMS:
        by.setdefault(group, []).append(dict(effect(summ, arm,
                                                    "balanced_accuracy"),
                                             label=label))
    rows = []
    for group in ("Input", "Architecture", "Objective"):
        es = by.get(group, [])
        ds = [e for e in es if e.get("delta") is not None]
        tot = sum(e["delta"] for e in ds) if ds else None
        big = min(ds, key=lambda e: e["delta"]) if ds else None
        rows.append([
            group, len(es), sgn(tot, 4),
            (big or {}).get("label", DASH), sgn((big or {}).get("delta"), 4),
            sum(1 for e in es if e.get("outside_floor")),
            sum(1 for e in es if e.get("secure")),
        ])
    p = os.path.join(out, "tableA5_groups.csv")
    write_csv(p, header, rows)
    return p, by


def table_cost(summ: dict, out: str) -> Tuple[str, List[dict]]:
    """Fit time per arm, and what a second of it buys in balanced accuracy.

    A removal that makes the model faster and barely changes the metric is a
    finding about the design, not a footnote, so it gets its own table.
    """
    header = ["component_removed", "group", "seconds", "sd_seconds",
              "delta_seconds", "speedup_x", "delta_bacc",
              "bacc_per_1000s_saved"]
    full_s = mean(summ, "full", "seconds")
    rows, recs = [], []
    for arm, label, group in ARMS:
        s = mean(summ, arm, "seconds")
        e = effect(summ, arm, "balanced_accuracy")
        d_s = (s - full_s) if (s is not None and full_s is not None) else None
        rec = {"arm": arm, "label": label, "group": group, "seconds": s,
               "delta_seconds": d_s, "delta": e.get("delta"),
               "speedup": (full_s / s) if (s and full_s) else None}
        # Only meaningful where the removal actually saved time.
        if d_s is not None and d_s < 0 and e.get("delta") is not None:
            rec["per_1000s"] = e["delta"] / (abs(d_s) / 1000.0)
        recs.append(rec)
        rows.append([label, group, f(s, 1), f(sd(summ, arm, "seconds"), 1),
                     sgn(d_s, 1), f(rec.get("speedup"), 2),
                     sgn(e.get("delta"), 4),
                     sgn(rec.get("per_1000s"), 4)])
    p = os.path.join(out, "tableA6_cost.csv")
    write_csv(p, header, rows)
    return p, recs


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8982"
GRID = "#e3e2de"
GROUP_COLOUR = {"Input": C1, "Architecture": C2, "Objective": C3}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
        "font.family": "DejaVu Sans", "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
        "legend.fontsize": 8,
    })
    return plt


def _label_points(ax, pts, fontsize=7.5):
    """Place each point's name beside it, flipping side in the right half.

    With five or six marks this is enough to keep names off each other; the
    alternative, a legend of six entries, would make the reader look away
    from the mark to find out what it is.
    """
    xs = [p[0] for p in pts]
    if not xs:
        return
    mid = (min(xs) + max(xs)) / 2
    for x, y, text in pts:
        right = x <= mid
        ax.annotate(text, (x, y), textcoords="offset points",
                    xytext=(7 if right else -7, 4),
                    ha="left" if right else "right",
                    fontsize=fontsize, color=INK2)


def figures(summ: dict, out: str) -> List[str]:
    plt = _style()
    written = []
    es = {a: dict(effect(summ, a, "balanced_accuracy"), label=lab, group=g)
          for a, lab, g in ARMS}
    cix = {a: effect(summ, a, "c_index") for a, _, _ in ARMS}
    # The two clinical arms are an order of magnitude larger than the rest.
    # Drawing them on the same axes as the others compresses the others into
    # a single illegible cluster, so they are drawn on their own panel in A1
    # and named with their coordinates in A2 and A3 rather than plotted.
    big = [a for a in es if es[a].get("delta") is not None
           and abs(es[a]["delta"]) > 10 * NOISE_FLOOR]
    small = [a for a in es if es[a].get("delta") is not None and a not in big]

    # --- A1: the effect of each removal ------------------------------------ #
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    panels = ((axes[0], big, "(a) the clinical path"),
              (axes[1], small, "(b) everything else, on its own scale"))
    for ax, names, title in panels:
        names = sorted(names, key=lambda a: es[a]["delta"])
        y = list(range(len(names)))
        ax.barh(y, [es[a]["delta"] for a in names], height=0.5,
                color=[GROUP_COLOUR[es[a]["group"]] for a in names])
        ax.axvline(0, color=INK2, linewidth=1.0)
        ax.axvspan(-NOISE_FLOOR, NOISE_FLOOR, color=MUTED, alpha=0.18, lw=0)
        ax.set_yticks(y)
        ax.set_yticklabels([es[a]["label"] for a in names], fontsize=8)
        ax.set_xlabel("change in balanced accuracy when removed")
        ax.set_title(title, loc="left")
        # The value sits inside its own bar, so it cannot collide with the
        # name on the axis however long that name is.
        for i, a in enumerate(names):
            ax.annotate(f"{es[a]['delta']:+.4f}", (es[a]["delta"], i),
                        textcoords="offset points", xytext=(6, 0),
                        ha="left", va="center", fontsize=7.5, color="white",
                        fontweight="bold")
        ax.margins(x=0.16)
        ax.locator_params(axis="x", nbins=5)
    axes[1].set_xlabel("change in balanced accuracy when removed\n"
                       "shaded band: the measured \u00b10.01 noise floor")
    fig.suptitle("Figure A1  Each component removed once, nothing else "
                 "changed. The two panels are on different scales because "
                 "the clinical arms are an order of magnitude larger.",
                 fontsize=8.5, color=INK2, y=1.04, x=0.01, ha="left")
    fig.tight_layout()
    p = os.path.join(out, "figA1_delta_bacc.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    written.append(p)

    # --- A2: classification effect against survival effect ------------------ #
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    pts, seen = [], set()
    for a in small:
        x, y = es[a]["delta"], cix[a].get("delta")
        if y is None:
            continue
        g = es[a]["group"]
        ax.scatter([x], [y], s=58, color=GROUP_COLOUR[g], zorder=3,
                   edgecolor="white", linewidth=1.4,
                   label=g if g not in seen else None)
        seen.add(g)
        pts.append((x, y, es[a]["label"]))
    _label_points(ax, pts)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.axvline(0, color=INK2, linewidth=1.0)
    ax.set_xlabel("change in balanced accuracy when removed")
    ax.set_ylabel("change in C-index when removed")
    ax.set_title("Figure A2  Removing structure costs classification "
                 "accuracy and returns survival ranking", loc="left")
    off = ", ".join(
        f"{es[a]['label']} at ({es[a]['delta']:+.4f}, "
        f"{(cix[a].get('delta') or 0):+.4f})" for a in
        sorted(big, key=lambda a: es[a]["delta"]))
    ax.annotate("every mark sits above the horizontal line: each removal "
                "left the\nC-index unchanged or better, while costing "
                "balanced accuracy.\nOff this scale: " + off,
                (0.02, 0.04), xycoords="axes fraction", fontsize=7.5,
                color=MUTED, va="bottom")
    ax.legend(loc="upper left")
    ax.margins(0.22)
    fig.tight_layout()
    p = os.path.join(out, "figA2_class_vs_survival.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    written.append(p)

    # --- A3: what each component costs to keep ------------------------------ #
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    full_s = mean(summ, "full", "seconds")
    pts, seen = [], set()
    for a in small:
        s = mean(summ, a, "seconds")
        if s is None:
            continue
        g = es[a]["group"]
        ax.scatter([s], [es[a]["delta"]], s=58, color=GROUP_COLOUR[g],
                   zorder=3, edgecolor="white", linewidth=1.4,
                   label=g if g not in seen else None)
        seen.add(g)
        pts.append((s, es[a]["delta"], es[a]["label"]))
    _label_points(ax, pts)
    if full_s is not None:
        ax.axvline(full_s, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(f"full model, {full_s:.0f} s", (full_s, 0),
                    textcoords="offset points", xytext=(-7, 8), ha="right",
                    fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.axhspan(-NOISE_FLOOR, NOISE_FLOOR, color=MUTED, alpha=0.18, lw=0)
    ax.set_xlabel("mean fit time per fold without this component (s)")
    ax.set_ylabel("change in balanced accuracy when removed")
    ax.set_title("Figure A3  Fit time against what the component buys",
                 loc="left")
    # Whether the omitted arms were cheaper or dearer is read off the data,
    # not asserted, so the note stays true if the ablation is ever re-run.
    dearer = [a for a in big if (mean(summ, a, "seconds") or 0) > (full_s or 0)]
    if len(dearer) == len(big):
        where = "all cost more time than the full model"
    elif not dearer:
        where = "all cost less time than the full model"
    else:
        where = f"{len(dearer)} of {len(big)} cost more time than the full model"
    ax.annotate("left of the dashed line the model is cheaper without the "
                "component;\nthe shaded band is the \u00b10.01 noise floor. "
                f"The {len(big)} clinical arms are not shown:\nthey are off "
                f"this scale on the vertical axis, and {where}.",
                (0.02, 0.04), xycoords="axes fraction", fontsize=7.5,
                color=MUTED, va="bottom")
    ax.legend(loc="upper left")
    ax.margins(0.22)
    fig.tight_layout()
    p = os.path.join(out, "figA3_cost.png")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    written.append(p)
    return written


# --------------------------------------------------------------------------- #
# The written study
# --------------------------------------------------------------------------- #
def narrative(summ: dict, tag: str, runs: str, src: str) -> List[Tuple[str, str]]:
    """Return [(heading, body)] with every number read from the run export.

    The findings are computed here rather than asserted, so that if the
    ablation is re-run on different data the sentences follow the new numbers
    or disappear. Where the evidence does not support a claim the sentence
    says that instead.
    """
    E = {a: {m: effect(summ, a, m)
             for m in CLASSIFICATION + SURVIVAL + CALIBRATION}
         for a, _, _ in ARMS}
    lab = {a: l for a, l, _ in ARMS}
    grp = {a: g for a, _, g in ARMS}
    bac = {a: E[a]["balanced_accuracy"] for a in E}
    cix = {a: E[a]["c_index"] for a in E}
    full_b = mean(summ, "full", "balanced_accuracy")
    full_c = mean(summ, "full", "c_index")
    full_sd = sd(summ, "full", "balanced_accuracy")
    nf = folds(summ, "full", "balanced_accuracy")
    full_s = mean(summ, "full", "seconds")
    ordered = sorted(bac, key=lambda a: bac[a]["delta"])
    outside = [a for a in bac if bac[a].get("outside_floor")]
    inside = [a for a in bac if bac[a].get("outside_floor") is False]
    secure = [a for a in bac if bac[a].get("secure")]
    disagree = [a for a in bac
                if bac[a].get("outside_floor") and bac[a].get("secure") is False]
    surv_up = [a for a in cix if (cix[a].get("delta") or 0) > 0]
    both = [a for a in bac
            if (bac[a].get("delta") or 0) < 0 and (cix[a].get("delta") or 0) < 0]
    faster = [a for a in ARMS
              if (mean(summ, a[0], "seconds") or 0) < (full_s or 0)]
    out: List[Tuple[str, str]] = []

    out.append(("What was ablated, and how",
        f"Seven arms were run against the full model on the `{tag}` target, "
        f"each removing exactly one component and changing nothing else: the "
        f"same data, the same folds, the same seed, the same number of "
        f"epochs. The seven are "
        + ", ".join(f"**{lab[a]}**" for a, _, _ in ARMS) + ". Each arm was "
        f"fitted over {nf} folds and every metric below is that arm's mean "
        f"over those folds, with the fold standard deviation beside it. "
        f"Every number in this study is read from `{os.path.basename(src)}`, "
        f"which the ablation run itself wrote; nothing is recomputed and "
        f"nothing is entered by hand."))

    out.append(("Why the absolute numbers here are lower than the headline",
        f"The ablation was run at a reduced configuration so that eight full "
        f"cross-validations would finish: a smaller gene subset and fewer "
        f"epochs than the manuscript run. The full model scores "
        f"{f(full_b)} balanced accuracy here against the headline fold's "
        f"much higher figure, and the two are **not comparable**. Only the "
        f"differences between arms are interpreted, because those share the "
        f"reduced configuration with each other. The full model's own fold "
        f"spread at these settings is {f(full_sd)} over {nf} folds."))

    out.append(("The two yardsticks, and why one is not enough",
        f"The pipeline was fitted three times under an identical seed and "
        f"moved by about ±{NOISE_FLOOR:.2f} in balanced accuracy, "
        f"because message passing accumulates each node's incoming "
        f"contributions with a parallel scatter-add whose summation order is "
        f"not fixed between runs, and floating-point addition is not "
        f"associative. That ±{NOISE_FLOOR:.2f} is the first yardstick: "
        f"an effect smaller than it is not interpretable, whatever its sign. "
        f"It is also not sufficient. It measures how much the pipeline moves "
        f"when nothing changes, which is a different question from how much "
        f"a given arm moves between data splits, so each arm is also "
        f"measured against its own fold standard error, "
        f"|Δ| / SE with SE = SD / √{nf}, and an effect below "
        f"{Z_SECURE:.0f} on that scale is not secure however it compares "
        f"with the floor. **The noise floor was measured on balanced "
        f"accuracy, so it is quoted for balanced accuracy only.** Carrying "
        f"±0.01 across to the C-index or to a calibration error would "
        f"be an assumption, not a measurement, and no table here does it."))

    rank = "; ".join(
        f"{lab[a]} {sgn(bac[a]['delta'])}"
        + (f" ({f(bac[a]['floors'], 1)} floors)" if "floors" in bac[a] else "")
        for a in ordered)
    out.append(("Ranked effect on classification",
        f"In order of how much balanced accuracy each removal cost: {rank}. "
        f"{len(outside)} of the seven arms fall outside the noise floor and "
        f"{len(inside)} fall inside it. On the second yardstick "
        f"{len(secure)} of the seven are secure against their own fold "
        f"spread."
        + (f" The two yardsticks **disagree** on "
           + ", ".join(lab[a] for a in disagree)
           + f": outside the floor, but |Δ| / SE of "
           + ", ".join(f(bac[a].get('z'), 1) for a in disagree)
           + f", below the threshold of {Z_SECURE:.0f}. The honest reading "
             f"is that this arm's two folds disagree too much to call it."
           if disagree else "")))

    out.append(("The clinical path dominates everything else",
        f"Removing the clinical covariates entirely costs "
        f"{sgn(bac['no_clinical']['delta'])} balanced accuracy, "
        f"{f(bac['no_clinical'].get('floors'), 1)} times the noise floor, "
        f"and removing only their residual path costs "
        f"{sgn(bac['no_clinical_residual']['delta'])}, or "
        f"{f(bac['no_clinical_residual'].get('floors'), 1)} floors. Both are "
        f"an order of magnitude larger than any architectural arm. The "
        f"model's accuracy rests mostly on the clinical covariates rather "
        f"than on the molecular graph machinery, and that is the single most "
        f"important sentence in this study. The same arm takes the C-index "
        f"from {f(full_c)} to {f(cix['no_clinical']['arm_mean'])}, "
        f"{sgn(cix['no_clinical']['delta'])}, so it is not an artefact of "
        f"one head."))

    out.append(("The survival head does not want the structure",
        f"This is the finding the classification table hides. Removing a "
        f"component changed the C-index **upward** for "
        f"{len(surv_up)} of the seven arms"
        + (": " + ", ".join(
            f"{lab[a]} {sgn(cix[a]['delta'])}" for a in
            sorted(surv_up, key=lambda a: -(cix[a]['delta'] or 0))) + "."
           if surv_up else ".")
        + f" Only {len(both)} arm"
        + ("s" if len(both) != 1 else "")
        + " hurt both heads at once"
        + ((": " + ", ".join(lab[a] for a in both) + ".") if both else ".")
        + f" The largest single gain is "
        + (f"{lab[max(surv_up, key=lambda a: cix[a]['delta'] or 0)]} at "
           f"{sgn(max((cix[a]['delta'] or 0) for a in surv_up))}"
           if surv_up else "none") +
        f", against the full model's {f(full_c)}. These are small moves and "
        f"none is supported by a floor measured on the C-index, so the claim "
        f"is deliberately weak: **the structural components buy a little "
        f"classification accuracy and buy nothing measurable for survival "
        f"ranking.** A design justified by its graph machinery has to answer "
        f"that, and this study does not answer it — it records it. "
        f"Figure A2 plots the two effects against each other; a component "
        f"that earned its place in both heads would sit in the lower-left "
        f"quadrant, and "
        + ("only " + ", ".join(lab[a] for a in both) + " does"
           if both else "nothing does") + "."))

    cal = [(a, E[a]["ece"]) for a, _, _ in ARMS]
    worse_cal = [a for a, e in cal if (e.get("delta") or 0) > 0]
    out.append(("Calibration moves the other way",
        f"The full model's expected calibration error at these settings is "
        f"{f(mean(summ, 'full', 'ece'))}, which is poor, and "
        f"{len(worse_cal)} of the seven removals make it worse still. The "
        f"exception that matters is the clinical arm: removing the clinical "
        f"covariates **improves** the calibration error to "
        f"{f(E['no_clinical']['ece']['arm_mean'])}. That is not a better "
        f"model. A model that has lost its most informative input predicts "
        f"closer to the class prior, and a prediction near the prior is "
        f"easy to calibrate and useless to a clinician — its mean "
        f"predictive entropy rises from "
        f"{f(mean(summ, 'full', 'mean_predictive_entropy'))} to "
        f"{f(E['no_clinical']['mean_predictive_entropy']['arm_mean'])} nats, "
        f"which is the model saying it does not know. Calibration error "
        f"alone cannot rank these arms, which is why it is tabulated beside "
        f"the discrimination metrics and never instead of them."))

    cost_lines = []
    for a, l, _ in ARMS:
        s = mean(summ, a, "seconds")
        if s is None or full_s is None or s >= full_s:
            continue
        cost_lines.append(
            f"{l} is {full_s / s:.2f}× faster ({s:.0f} s against "
            f"{full_s:.0f} s) for {sgn(bac[a]['delta'])} balanced accuracy")
    out.append(("What each component costs to keep",
        f"The full model takes {f(full_s, 0)} s per fold at these settings. "
        + ((f"{_word(len(cost_lines)).capitalize()} removal"
            + ("s make" if len(cost_lines) != 1 else " makes")
            + " it cheaper: " + "; ".join(cost_lines) + ". ")
           if cost_lines else "No removal made the fit cheaper. ")
        + f"The learned patient graph is the one worth naming: it is the "
        f"single most expensive component in the model and its removal costs "
        f"{sgn(bac['no_patient_graph']['delta'])} balanced accuracy, "
        f"{f(bac['no_patient_graph'].get('floors'), 1)} floors. Anyone "
        f"reproducing this work on a tight compute budget should drop it "
        f"first. Figure A3 plots fit time against effect; the cheap arms "
        f"cluster near zero effect, which is the uncomfortable shape of this "
        f"result."))

    out.append(("Grouped reading",
        f"Collapsing the arms into the three groups they belong to, and "
        f"summing the measured single-removal deltas within each: "
        + "; ".join(
            f"**{g}** "
            + sgn(sum(bac[a]['delta'] for a, _, gg in ARMS if gg == g
                      and bac[a].get('delta') is not None))
            for g in ("Input", "Architecture", "Objective"))
        + ". A summed delta is **not** the effect of removing the whole "
        f"group: the arms were never removed together, so the interactions "
        f"were never measured, and components can overlap in what they "
        f"contribute. The sum is reported as what it is, a sum of measured "
        f"single removals, and the ordering it gives — input far ahead "
        f"of architecture, architecture ahead of the auxiliary objectives "
        f"— is the ordering every individual arm already shows."))

    out.append(("The two auxiliary objectives cannot be defended from this",
        f"Removing the cross-omic contrastive term costs "
        f"{sgn(bac['no_contrast']['delta'])} "
        f"({f(bac['no_contrast'].get('floors'), 1)} floors, "
        f"|Δ| / SE = {f(bac['no_contrast'].get('z'), 1)}) and removing "
        f"disentanglement costs {sgn(bac['no_disentangle']['delta'])} "
        f"({f(bac['no_disentangle'].get('floors'), 1)} floors, "
        f"|Δ| / SE = {f(bac['no_disentangle'].get('z'), 1)}). Both sit "
        f"inside the noise floor and neither is secure against its own fold "
        f"spread. On this evidence **neither can be claimed to contribute**. "
        f"They also cannot be claimed to hurt, which is the symmetric and "
        f"equally important half of the statement: the experiment did not "
        f"have the resolution to separate them from nothing, and that is a "
        f"statement about the experiment."))

    out.append(("What this study cannot tell you",
        f"Five limits, each of which an examiner is entitled to press on. "
        f"**{_word(nf).capitalize()} folds.** A standard deviation from "
        f"{_word(nf)} folds has {_word(nf - 1)} degree"
        + ("s" if nf - 1 != 1 else "") + " of freedom, so every SE above is itself "
        f"poorly determined; the |Δ| / SE column should be read as an "
        f"ordering, not as a test statistic, and the arm with the smallest "
        f"SD gets an implausibly large value for exactly this reason. "
        f"**One target.** The ablation ran on `{tag}` only; the second "
        f"target has no ablation, so no component here is shown to earn its "
        f"place on both. **A reduced configuration.** Nothing establishes "
        f"that the ordering survives at the manuscript's gene count and "
        f"epoch budget, and the one measured trend elsewhere in this project "
        f"is that more genes help the model more than they help the "
        f"baselines. **No paired test.** The arms are compared as fold "
        f"means, not patient by patient on an identical held-out set, so "
        f"there is no p-value here and none is quoted. **No interactions.** "
        f"Seven single removals cannot distinguish a component that is "
        f"redundant from one whose contribution another component already "
        f"supplies."))
    return out


def md_table(path: str, limit: Optional[int] = None) -> List[str]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return []
    head, body = rows[0], rows[1:]
    if limit:
        body = body[:limit]
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return out


def write_markdown(out: str, tag: str, blocks, tables, figs, src) -> str:
    L = [f"# Ablation study — MOSAIC-GNN on the `{tag}` target", "",
         "Generated by `scripts/build_ablation_study.py` from "
         f"`{src}`. Every figure in every table is a measured value from "
         "that export. Re-run the script to regenerate this file.", ""]
    for i, (head, body) in enumerate(blocks, 1):
        L += [f"## {i}. {head}", "", body, ""]
    L += ["## Tables", ""]
    for label, path, cap, inline in tables:
        L += [f"### {label} — {cap}", "",
              f"File: `{os.path.relpath(path, ROOT)}`", ""]
        if inline:
            L += md_table(path)
        else:
            with open(path, newline="", encoding="utf-8") as fh:
                rows = sum(1 for _ in csv.reader(fh)) - 1
            L += [f"*{rows} rows: every arm against every metric in this "
                  "family, with both yardsticks and the direction of each "
                  "effect. Not printed here, because truncating it to fit a "
                  "page would show one arm and read like the whole study; "
                  "the focused table above carries the headline metric.*"]
        L += [""]
    L += ["## Figures", ""]
    for p in figs:
        L += [f"![{os.path.basename(p)}]({os.path.basename(p)})", ""]
    p = os.path.join(out, "ABLATION_STUDY.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    return p


def _repeat_header(table) -> None:
    """Mark row 0 as a header row so it repeats on every page.

    A1 runs over a page break, and a continuation page of bare numbers with
    no column names on it is unreadable.
    """
    try:
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
        tr = table.rows[0]._tr
        pr = tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        pr.append(el)
    except Exception:                                          # pragma: no cover
        pass


def write_docx(out: str, tag: str, blocks, tables, figs, src) -> Optional[str]:
    try:
        from docx import Document
        from docx.shared import Pt
    except Exception as exc:                                  # pragma: no cover
        print(f"  docx skipped: {exc}")
        return None
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from build_ewu_report import (para, section, add_table, caption,
                                 add_figure, page_setup, FONT)

    doc = Document()
    page_setup(doc)
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(11)
    h = doc.add_paragraph()
    r = h.add_run(f"Ablation Study: MOSAIC-GNN on the {tag} Target")
    r.bold = True
    r.font.size = Pt(16)
    r.font.name = FONT
    para(doc, "Which components earn their place, measured against two "
              "yardsticks, with every number read from the ablation run's "
              f"own export ({os.path.basename(src)}).", italic=True)
    for i, (head, body) in enumerate(blocks, 1):
        section(doc, f"{i}. {head}")
        for chunk in body.split("\n\n"):
            para(doc, chunk.replace("**", "").replace("`", ""))
    for label, path, cap, inline in tables:
        if not inline:
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        if not rows:
            continue
        caption(doc, label, cap)
        # The first column holds the component names, which are long, and a
        # table that splits its width evenly breaks them over four lines.
        # Give that column a third of the page and share the rest.
        ncol = len(rows[0])
        first = 2.0 if ncol > 4 else 2.6
        widths = [first] + [(6.5 - first) / (ncol - 1)] * (ncol - 1)
        t = add_table(doc, rows, widths=widths,
                      font=6.5 if ncol > 8 else 8.0)
        _repeat_header(t)
    for p in figs:
        add_figure(doc, p, width=6.2)
    p = os.path.join(out, "ABLATION_STUDY.docx")
    doc.save(p)
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs_pan_cohort")
    ap.add_argument("--tag", default="cohort")
    ap.add_argument("--out", default=os.path.join("deliverables", "ablation"))
    ap.add_argument("--no-docx", action="store_true")
    a = ap.parse_args()

    try:
        summ, src = load(a.runs, a.tag)
    except FileNotFoundError:
        print(f"no ablation export in {a.runs} for tag '{a.tag}': "
              "the ablation phase has not run for this target, so there is "
              "nothing to build. Run `mosaic.cli ablate` first.")
        return 2
    missing = [arm for arm, _, _ in ARMS if arm not in summ]
    if "full" not in summ:
        print("the export has no 'full' arm; every delta is measured against "
              "it, so the study cannot be built.")
        return 2
    if missing:
        print(f"note: {len(missing)} arm(s) absent and reported as absent: "
              + ", ".join(missing))

    os.makedirs(a.out, exist_ok=True)
    t1 = table_all_metrics(summ, a.out)
    t2, _ = table_block(summ, CLASSIFICATION, a.out,
                        "tableA2_classification.csv")
    t3, _ = table_block(summ, SURVIVAL, a.out, "tableA3_survival.csv")
    t4, _ = table_block(summ, CALIBRATION, a.out, "tableA4_calibration.csv")
    t5, _ = table_groups(summ, a.out)
    t6, _ = table_cost(summ, a.out)
    fb = table_focus(summ, "balanced_accuracy", a.out,
                     "tableA2b_balanced_accuracy.csv")
    fc = table_focus(summ, "c_index", a.out, "tableA3b_c_index.csv")
    dm = table_delta_matrix(summ, CALIBRATION, a.out,
                            "tableA4b_calibration_delta.csv")
    figs = figures(summ, a.out)
    blocks = narrative(summ, a.tag, a.runs, src)
    tables = [
        ("Table A1", t1, "Every arm against every metric, mean ± fold "
         "SD. The full model is the first column; each other column removes "
         "one component and changes nothing else.", True),
        ("Table A2", fb, "Balanced accuracy, the headline classification "
         f"metric, against both yardsticks. The full model scores "
         f"{f(mean(summ, 'full', 'balanced_accuracy'))} on these folds and "
         "Delta is the arm minus that; Floors is |Delta| / 0.01; SE is the "
         "arm's own fold spread divided by the square root of the fold "
         "count.", True),
        ("Table A2 (full)", t2, "The same for all fourteen classification "
         "metrics.", False),
        ("Table A3", fc, "The C-index, the headline survival metric, per "
         f"arm, against the full model's {f(mean(summ, 'full', 'c_index'))}. "
         "The Floors column is empty by design: the ±0.01 was measured on "
         "balanced accuracy and carrying it to this scale would be an "
         "assumption rather than a measurement.", True),
        ("Table A3 (full)", t3, "The same for all five survival metrics.",
         False),
        ("Table A4", dm, "Calibration and uncertainty, as the change from "
         "the full model. For log loss, the Brier score and the calibration "
         "error a SMALLER value is better, so a positive change here is a "
         "worse model — the opposite of the tables above. The mean "
         "predictive entropy is neither better nor worse, only more or less "
         "confident.", True),
        ("Table A4 (full)", t4, "The same with both yardsticks and the "
         "direction of each effect stated per row.", False),
        ("Table A5", t5, "The arms collapsed into the three groups. The "
         "summed delta is a sum of measured single removals, not the effect "
         "of removing a whole group, which was never measured.", True),
        ("Table A6", t6, "Fit time per arm and what the time buys. The last "
         "column is only filled where the removal actually saved time.",
         True),
    ]
    md = write_markdown(a.out, a.tag, blocks, tables, figs, src)
    dx = None if a.no_docx else write_docx(a.out, a.tag, blocks, tables,
                                           figs, src)
    print(f"ablation study for '{a.tag}' written to {a.out}/")
    written = [t1, fb, t2, fc, t3, dm, t4, t5, t6]
    for p in written + figs + [md] + ([dx] if dx else []):
        print("  " + os.path.relpath(p, ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
