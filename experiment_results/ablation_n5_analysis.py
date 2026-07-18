#!/usr/bin/env python3
"""Ablation-placement statistical analysis (n=5 paired seeds).

For each placement in {p3only, p4only, p5only, p3p4p5} crossed with each
metric in {mAP50, mAP50-95, optic_disc_AP50-95, optic_cup_AP50-95}, compute:

  * mean +/- std for placement and baseline
  * paired delta mean, paired std
  * Cohen's d_z (paired)
  * Bootstrap 95% CI on mean delta (10,000 paired-resamples, RNG seed 42)
  * Paired two-sided t-test (t, df, p)
  * Wins (seeds where delta > 0)
  * Benjamini-Hochberg FDR-adjusted q across all 16 tests

Writes:
  * LaTeX table  -> TKU_Frank_Thesis_2025/tables/ablation_n5.tex
  * Forest plot  -> TKU_Frank_Thesis_2025/figures/ablation_forest.pdf
and prints a verification table to stdout.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
RESULTS_DIR = Path("/home/shchen0630/ultralytics-contourAttentions/experiment_results")
THESIS_DIR = Path("/home/shchen0630/ultralytics-contourAttentions/TKU_Frank_Thesis_2025")
TABLE_PATH = THESIS_DIR / "tables" / "ablation_n5.tex"
FIG_PATH = THESIS_DIR / "figures" / "ablation_forest.pdf"

SEEDS = [0, 1, 2, 3, 4]
PLACEMENTS = ["p3only", "p4only", "p5only", "p3p4p5"]
METRICS = ["mAP50", "mAP50-95", "optic_disc_AP50-95", "optic_cup_AP50-95"]
METRIC_LABELS = {
    "mAP50": "mAP50",
    "mAP50-95": "mAP50-95",
    "optic_disc_AP50-95": "Disc AP50-95",
    "optic_cup_AP50-95": "Cup AP50-95",
}
PLACEMENT_LABELS = {
    "p3only": "P3 only",
    "p4only": "P4 only",
    "p5only": "P5 only",
    "p3p4p5": "P3+P4+P5",
}

N_BOOT = 10_000
BOOT_SEED = 42


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_metric_vector(tag: str, metric: str) -> np.ndarray:
    """Return a length-5 numpy vector of metric values for the 5 seeds.

    tag is either ``"baseline"`` or one of the placement names.
    """
    vals = []
    for s in SEEDS:
        fp = RESULTS_DIR / f"b64_kornia_yolov9c_{tag}_seed{s}_result.json"
        with open(fp) as fh:
            d = json.load(fh)
        vals.append(float(d[metric]))
    return np.asarray(vals, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def cohens_dz(delta: np.ndarray) -> float:
    """Cohen's d_z for paired differences (sample std, ddof=1)."""
    sd = delta.std(ddof=1)
    if sd == 0:
        return float("nan")
    return float(delta.mean() / sd)


def bootstrap_ci(delta: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean of paired differences.

    Resamples seed indices (rows) with replacement -- preserves pairing.
    """
    rng = np.random.default_rng(seed)
    n = len(delta)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = delta[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Return BH-adjusted q-values (same order as input), monotone-enforced."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_raw = ranked * m / (np.arange(m) + 1)
    # Enforce monotonicity from the largest p-value down
    q_mono = np.minimum.accumulate(q_raw[::-1])[::-1]
    q_mono = np.minimum(q_mono, 1.0)
    q = np.empty_like(q_mono)
    q[order] = q_mono
    return q


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    # Load baseline vectors once
    baseline = {m: load_metric_vector("baseline", m) for m in METRICS}

    rows: list[dict] = []
    for placement in PLACEMENTS:
        for metric in METRICS:
            b = baseline[metric]
            p = load_metric_vector(placement, metric)
            delta = p - b

            n = len(delta)
            mean_p, std_p = float(p.mean()), float(p.std(ddof=1))
            mean_b, std_b = float(b.mean()), float(b.std(ddof=1))
            mean_d = float(delta.mean())
            std_d = float(delta.std(ddof=1))
            dz = cohens_dz(delta)
            ci_lo, ci_hi = bootstrap_ci(delta, N_BOOT, BOOT_SEED)
            t_stat, p_val = stats.ttest_rel(p, b)
            df = n - 1
            wins = int((delta > 0).sum())

            rows.append({
                "placement": placement,
                "metric": metric,
                "mean_p": mean_p, "std_p": std_p,
                "mean_b": mean_b, "std_b": std_b,
                "mean_d": mean_d, "std_d": std_d,
                "dz": dz,
                "ci_lo": ci_lo, "ci_hi": ci_hi,
                "t": float(t_stat), "df": df, "p": float(p_val),
                "wins": wins, "n": n,
            })

    # BH-FDR across the 16 tests (in row order)
    q_vals = benjamini_hochberg(np.array([r["p"] for r in rows]))
    for r, q in zip(rows, q_vals):
        r["q"] = float(q)

    # ------------------------------------------------------------------ #
    # stdout verification table
    # ------------------------------------------------------------------ #
    hdr = (
        f"{'Placement':<8} {'Metric':<20} {'Placement Mean±Std':<20} "
        f"{'Baseline Mean±Std':<20} {'ΔMean':>8} {'ΔStd':>8} "
        f"{'d_z':>7} {'CI95 low':>9} {'CI95 high':>10} "
        f"{'t':>7} {'df':>3} {'p':>8} {'q':>8} {'Wins':>4}"
    )
    print("=" * len(hdr))
    print("Ablation placement vs. baseline -- n=5 paired seeds")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['placement']:<8} {r['metric']:<20} "
            f"{r['mean_p']:.4f}±{r['std_p']:.4f}    "
            f"{r['mean_b']:.4f}±{r['std_b']:.4f}    "
            f"{r['mean_d']:>8.4f} {r['std_d']:>8.4f} "
            f"{r['dz']:>7.3f} {r['ci_lo']:>9.4f} {r['ci_hi']:>10.4f} "
            f"{r['t']:>7.3f} {r['df']:>3d} {r['p']:>8.4f} {r['q']:>8.4f} "
            f"{r['wins']:>4d}"
        )
    print("=" * len(hdr))

    # Baseline absolute values for the top row group of the main table.
    # Use the SAME four metrics that appear in the per-placement rows so the
    # baseline group is column-aligned with the rest of the tabular.
    baseline_summary_metrics = [
        ("mAP50", "mAP50"),
        ("mAP50-95", "mAP50-95"),
        ("optic_disc_AP50-95", "Disc AP50-95"),
        ("optic_cup_AP50-95", "Cup AP50-95"),
    ]
    baseline_summary = []
    for k, lbl in baseline_summary_metrics:
        v = load_metric_vector("baseline", k)
        baseline_summary.append((lbl, float(v.mean()), float(v.std(ddof=1))))

    print()
    print("Baseline absolute values (n=5):")
    for lbl, m, s in baseline_summary:
        print(f"  {lbl:<14} = {m:.4f} ± {s:.4f}")

    # ------------------------------------------------------------------ #
    # LaTeX table
    # ------------------------------------------------------------------ #
    write_latex_table(rows, baseline_summary, TABLE_PATH)
    print(f"\nLaTeX table -> {TABLE_PATH}")

    # ------------------------------------------------------------------ #
    # Forest plot
    # ------------------------------------------------------------------ #
    write_forest_plot(rows, FIG_PATH)
    print(f"Forest plot -> {FIG_PATH}")


# --------------------------------------------------------------------------- #
# LaTeX writer
# --------------------------------------------------------------------------- #
def _fmt_mean_std(m: float, s: float) -> str:
    return f"{m:.4f} $\\pm$ {s:.4f}"


def _fmt_delta_ci(m: float, lo: float, hi: float, bold: bool) -> str:
    s = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_p_q(p: float, q: float, bold: bool) -> str:
    s = f"{p:.4f} ({q:.4f})"
    return f"\\textbf{{{s}}}" if bold else s


def write_latex_table(rows, baseline_summary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("% Auto-generated by experiment_results/ablation_n5_analysis.py")
    lines.append("% n=5 paired seeds; bootstrap 95% CI from 10,000 resamples;")
    lines.append("% q = Benjamini-Hochberg FDR-adjusted p over the 16 tests in this table.")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append("\\begin{tabular}{llcccrr}")
    lines.append("\\toprule")
    lines.append(
        "Placement & Class/Metric & Mean $\\pm$ Std & "
        "$\\Delta$Mean [95\\% CI] & $d_z$ & $t$ & $p$ ($q$) \\\\"
    )
    lines.append("\\midrule")

    # ----- Baseline row group (no-attention absolute values) ---------------
    for i, (lbl, m, s) in enumerate(baseline_summary):
        pl_cell = "Baseline" if i == 0 else ""
        mean_std = _fmt_mean_std(m, s)
        lines.append(
            f"{pl_cell} & {lbl} & {mean_std} & --- & --- & --- & --- \\\\"
        )
    lines.append("\\midrule")

    # ----- Per-placement groups --------------------------------------------
    cur_placement = None
    for i, r in enumerate(rows):
        if cur_placement is not None and r["placement"] != cur_placement:
            lines.append("\\midrule")
        cur_placement = r["placement"]
        bold = r["q"] < 0.05

        pl_lbl = PLACEMENT_LABELS[r["placement"]]
        met_lbl = METRIC_LABELS[r["metric"]]
        mean_std = _fmt_mean_std(r["mean_p"], r["std_p"])
        delta_ci = _fmt_delta_ci(r["mean_d"], r["ci_lo"], r["ci_hi"], bold)
        dz = f"{r['dz']:+.3f}"
        t_s = f"{r['t']:+.3f}"
        pq = _fmt_p_q(r["p"], r["q"], bold)

        # Only print the placement label once per group (first row of group)
        is_first_in_group = (i == 0) or rows[i - 1]["placement"] != r["placement"]
        pl_cell = pl_lbl if is_first_in_group else ""
        lines.append(
            f"{pl_cell} & {met_lbl} & {mean_std} & {delta_ci} & "
            f"{dz} & {t_s} & {pq} \\\\"
        )

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    lines.append(
        "\\caption{Placement ablation for Kornia ContourCBAM on YOLOv9c "
        "(n=5 paired seeds; bootstrap 95\\% CI from 10,000 resamples; "
        "$q$ = Benjamini--Hochberg FDR-adjusted $p$ over the 16 tests in "
        "this table). Bold entries indicate $q<0.05$. The first row group "
        "(Baseline) reports the no-attention absolute values used as the "
        "paired reference for the per-placement $\\Delta$ statistics.}"
    )
    lines.append("\\label{tab:ablation_n5}")
    lines.append("\\end{table}")

    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
# Forest plot
# --------------------------------------------------------------------------- #
def write_forest_plot(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    # Ordering: outer loop = placement, inner loop = metric
    # y=0 is the bottom, so we want the first row to sit at the top
    n_rows = len(rows)
    y_positions = np.arange(n_rows)[::-1]  # top-to-bottom

    # Color per metric (colorblind-friendly)
    metric_color = {
        "mAP50": "#1f77b4",
        "mAP50-95": "#d62728",
        "optic_disc_AP50-95": "#2ca02c",
        "optic_cup_AP50-95": "#9467bd",
    }

    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=300)
    ax.grid(axis="x", linestyle=":", color="0.75", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

    # Plot each row: CI bar + point
    for y, r in zip(y_positions, rows):
        color = metric_color[r["metric"]]
        ax.hlines(y, r["ci_lo"], r["ci_hi"], color=color, linewidth=1.8,
                  zorder=2)
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], marker="|",
                markersize=6, color=color, linestyle="none", zorder=3)
        ax.plot(r["mean_d"], y, marker="o", markersize=6, color=color,
                markeredgecolor="black", markeredgewidth=0.5, zorder=4)

    # Zero reference line
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9, zorder=1)

    # Group separators between placements (every 4 rows)
    for g in range(1, len(PLACEMENTS)):
        # boundary is between the (g*4 - 1)-th and (g*4)-th row in y ordering
        boundary_y = y_positions[g * len(METRICS)] + 0.5
        ax.axhline(boundary_y, color="0.6", linestyle="-", linewidth=0.4,
                   zorder=0)

    # Y tick labels: metric, with placement shown once per group (as text at left)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([METRIC_LABELS[r["metric"]] for r in rows], fontsize=9)

    # Placement group labels (to the left of the plot)
    ax.tick_params(axis="y", pad=2)

    # Figure out group label y centers
    for g, placement in enumerate(PLACEMENTS):
        y_center = np.mean(y_positions[g * len(METRICS):(g + 1) * len(METRICS)])
        ax.text(-0.22, y_center, PLACEMENT_LABELS[placement],
                transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10, fontweight="bold")

    ax.set_xlabel(r"$\Delta$ (placement $-$ baseline)", fontsize=10)
    ax.set_title("Placement ablation: paired $\\Delta$ with bootstrap 95% CI"
                 " (n=5 seeds)", fontsize=10)

    # Legend (metric color key)
    handles = [plt.Line2D([0], [0], marker="o", color=metric_color[m],
                          linestyle="-", markeredgecolor="black",
                          markeredgewidth=0.4, label=METRIC_LABELS[m])
               for m in METRICS]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True,
              framealpha=0.9)

    # Aesthetics
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("0.5")
    ax.spines["bottom"].set_color("0.5")

    # Symmetric x-lim with small padding
    all_bounds = [v for r in rows for v in (r["ci_lo"], r["ci_hi"], r["mean_d"])]
    pad = 0.25 * (max(all_bounds) - min(all_bounds) + 1e-6)
    lo = min(all_bounds) - pad
    hi = max(all_bounds) + pad
    # Make sure zero is inside the view
    lo = min(lo, -abs(hi) * 0.2)
    hi = max(hi, abs(lo) * 0.2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.8, n_rows - 0.2)

    fig.tight_layout()
    fig.savefig(path, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
