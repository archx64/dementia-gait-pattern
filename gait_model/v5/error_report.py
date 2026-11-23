"""
PDF error report comparing fine-tuned gait models with the Vicon ground
truth, in the style of reports/error_summary.pdf.

Each run is a finetune_real_loso.py output folder. Its oof_predictions.csv
holds, for every Vicon trial, the prediction of models that never saw that
participant (leave-one-subject-out, ensemble of the fine-tune seeds) next to
the Vicon value. Left and right are pooled per parameter. Relative error is
|predicted - Vicon| / |Vicon|; nMAE is MAE / Vicon std per output, averaged
(as finetune_real_loso.py reports it).

Pages: summary; relative error and MAE per parameter; participant x
parameter relative-error heatmap per model; Vicon vs predicted means;
predicted vs Vicon scatter per model. Every page is stamped with the date
and, when --output is inside a git repository, that repository's checked-out
commit ("-dirty" if tracked files have uncommitted changes). A file can't
contain the hash of the commit that adds it, so generate the PDF into the
repository and commit it afterwards: its commit is the child of the stamped one.

Usage (from the repo root):
    python gait_model/error_report.py --output reports/error_summary_models.pdf \\
        --runs gait_model/finetune/<run A> gait_model/finetune/<run B> --labels "A" "B"
"""

import argparse
import itertools
import os
import subprocess
import textwrap
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from gait_model.train_pytorch_model_v2 import TIMING_PARAMS

UNITS = {"Cadence": "steps/min", "Walking Speed": "m/s", "Stride Time": "s", "Step Time": "s",
         "Opposite Foot Off": "% cycle", "Opposite Foot Contact": "% cycle", "Foot Off": "% cycle",
         "Single Support": "s", "Double Support": "s", "Stride Length": "m", "Step Length": "m",
         "Step Width": "m", "Limp Index": "ratio"}
DECIMALS = {"steps/min": 1, "% cycle": 1, "m/s": 2, "s": 3, "m": 3, "ratio": 3}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots in fixed order, one per model
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
HEAT = LinearSegmentedColormap.from_list("blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
HEAT_MAX = 50  # relative error % at the darkest heatmap colour; higher values are clipped to it
PAGE = (11, 8.5)

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 10})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="finetune_real_loso.py output folders.")
    parser.add_argument("--labels", nargs="+", required=True, help="One display name per run.")
    parser.add_argument("--output", required=True, help="PDF to write.")
    args = parser.parse_args()
    if len(args.runs) != len(args.labels) or len(args.runs) > len(COLORS):
        parser.error(f"give one label per run, at most {len(COLORS)} runs")
    return args


def load_run(folder: str) -> pd.DataFrame:
    """One row per trial and output: subject, column, param, pred, true, errors."""
    oof = pd.read_csv(os.path.join(folder, "oof_predictions.csv"))
    columns = [c.removeprefix("pred_") for c in oof.columns if c.startswith("pred_")]
    rows = pd.concat([pd.DataFrame({"trial": oof.index, "subject": oof["subject"], "column": c, "pred": oof[f"pred_{c}"],
                                    "true": oof[f"true_{c}"]}) for c in columns], ignore_index=True)
    rows = rows.dropna(subset=["true"])
    rows["param"] = rows["column"].str.split("_", n=1).str[1]
    rows["abs_err"] = (rows["pred"] - rows["true"]).abs()
    rows["rel_err"] = 100 * rows["abs_err"] / rows["true"].abs()
    return rows


def nmae(rows: pd.DataFrame, timing=None) -> float:
    if timing is not None:
        rows = rows[rows["param"].isin(TIMING_PARAMS) == timing]
    by_column = rows.groupby("column")
    return float((by_column["abs_err"].mean() / by_column["true"].std(ddof=0)).mean())


def label(param: str, sep: str = " ") -> str:
    return f"{param}{sep}({UNITS[param]})"


def fmt(value: float, param: str) -> str:
    return f"{value:.{DECIMALS[UNITS[param]]}f}"


def legend_row(fig, labels, y=0.905):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS[:len(labels)]]
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.5, y), ncol=len(labels), frameon=False, fontsize=9)


def summary_page(runs, labels):
    fig = plt.figure(figsize=PAGE)
    first, several = runs[0], len(runs) > 1
    fig.text(0.5, 0.84, "GaitGRU vs Vicon — Error Summary", ha="center", fontsize=24, weight="bold")
    fig.text(0.5, 0.78, f"{f'{len(runs)} models' if several else labels[0]} · {first['subject'].nunique()} participants · {first['trial'].nunique()} trials",
             ha="center", fontsize=13, color=INK2)
    fig.text(0.5, 0.70, "Every trial is predicted by models fine-tuned without that participant (leave-one-subject-out,\n"
                        "average of 3 fine-tune seeds), so all numbers are on participants the model has never seen.\n"
                        "Left and right are pooled. Lower is better"
                        + ("; the best value in each column is bold." if several else "."),
             ha="center", va="top", fontsize=10, color=INK2, linespacing=1.6)
    header = ["", "Model", "nMAE\nall 26 outputs", "nMAE\n14 non-timing", "nMAE\n12 timing", "Average\nrelative error %"]
    values = np.array([[nmae(r), nmae(r, False), nmae(r, True), r["rel_err"].mean()] for r in runs])
    cells = [["", name] + [f"{v:.3f}" for v in row[:3]] + [f"{row[3]:.1f}"] for name, row in zip(labels, values)]
    ax = fig.add_axes([0.08, 0.22, 0.84, 0.32])
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=header, loc="upper center", cellLoc="center",
                     colWidths=[0.02, 0.34, 0.16, 0.16, 0.16, 0.16])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.6)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK2)
            cell.set_facecolor("#f0efec")
        elif c == 0:  # colour key: the model's colour in every chart
            cell.set_facecolor(COLORS[r - 1])
        elif c == 1:
            cell.set_text_props(ha="left")
        elif several and values[r - 1, c - 2] == values[:, c - 2].min():
            cell.set_text_props(weight="bold")
    fig.text(0.5, 0.08, "nMAE = mean absolute error / Vicon standard deviation, averaged over outputs.  "
                        "Relative error = |predicted − Vicon| / |Vicon|.", ha="center", fontsize=8, color=MUTED)
    yield fig


def per_parameter_pages(runs, labels, params):
    rel = np.array([[r.loc[r["param"] == p, "rel_err"].mean() for p in params] for r in runs])
    order = np.argsort(rel.mean(axis=0))  # largest error at the top, as in the original report
    fig, ax = plt.subplots(figsize=PAGE)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.85, bottom=0.08)
    fig.suptitle("Average Relative Error % per Parameter (all participants)", fontsize=14, weight="bold", y=0.96)
    legend_row(fig, labels)
    height = 0.8 / len(runs)
    for i, (row, color) in enumerate(zip(rel, COLORS)):
        y = np.arange(len(params)) + (len(runs) - 1 - i - (len(runs) - 1) / 2) * height
        ax.barh(y, row[order], height=height * 0.85, color=color)
    ax.set_yticks(np.arange(len(params)), [params[j] for j in order])
    ax.set_xlabel("Average relative error %")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    yield fig

    fig, axes = plt.subplots(3, 5, figsize=PAGE)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.8, bottom=0.04, wspace=0.25, hspace=0.75)
    fig.suptitle("Average MAE per Parameter (all participants, in the parameter's own unit)", fontsize=14,
                 weight="bold", y=0.96)
    legend_row(fig, labels)
    for ax, p in zip(axes.flat, params):
        maes = [r.loc[r["param"] == p, "abs_err"].mean() for r in runs]
        ax.barh(np.arange(len(runs))[::-1], maes, color=COLORS[:len(runs)], height=0.75)
        for y, m in zip(np.arange(len(runs))[::-1], maes):
            ax.text(m, y, f" {fmt(m, p)}", va="center", fontsize=8, color=INK2)
        ax.set_title(label(p, "\n"), fontsize=9)
        ax.set_yticks([])
        pad = (len(COLORS) - len(runs)) / 2  # bars as thick as with all four models, centred
        ax.set_ylim(-0.5 - pad, len(runs) - 0.5 + pad)
        ax.set_xlim(0, max(maes) * 1.35)
        ax.tick_params(axis="x", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(params):]:
        ax.axis("off")
    yield fig


def heatmap_pages(runs, labels, params):
    for rows, name in zip(runs, labels):
        table = rows.pivot_table(index="subject", columns="param", values="rel_err", aggfunc="mean")[params]
        table.loc["All participants"] = [rows.loc[rows["param"] == p, "rel_err"].mean() for p in params]
        fig, ax = plt.subplots(figsize=PAGE)
        fig.subplots_adjust(left=0.13, right=0.9, top=0.9, bottom=0.17)
        image = ax.imshow(table.to_numpy(), cmap=HEAT, vmin=0, vmax=HEAT_MAX, aspect="auto")
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                    color="#ffffff" if v > 0.55 * HEAT_MAX else INK, weight="bold" if i == len(table) - 1 else None)
        ax.axhline(len(table) - 1.5, color="#ffffff", linewidth=3)
        ax.set_xticks(range(len(params)), params, rotation=35, ha="right")
        ax.set_yticks(range(len(table)), table.index)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"Average Relative Error % — Participant x Parameter\n{name}", fontsize=13)
        fig.colorbar(image, ax=ax, extend="max", fraction=0.03, pad=0.02).set_label("Average relative error %")
        yield fig


def ground_truth_page(runs, labels, params):
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Ground Truth Comparison — Vicon vs Predicted, mean ± SD over all trials", fontsize=14,
                 weight="bold", y=0.95)
    fig.text(0.5, 0.895, "r = Pearson correlation with Vicon across trials (1 = follows every difference between "
                         "trials, 0 = none)" + ("; the highest r per parameter is bold." if len(runs) > 1 else "."),
             ha="center", fontsize=9, color=INK2)
    cells, best = [], []
    for p in params:
        truth = runs[0].loc[runs[0]["param"] == p, "true"]
        row = [label(p), f"{fmt(truth.mean(), p)} ± {fmt(truth.std(), p)}"]
        rs = [np.corrcoef(r.loc[r["param"] == p, "pred"], r.loc[r["param"] == p, "true"])[0, 1] for r in runs]
        for r, corr in zip(runs, rs):
            sel = r[r["param"] == p]
            row.append(f"{fmt(sel['pred'].mean(), p)} ± {fmt(sel['pred'].std(), p)}   r {corr:.2f}")
        cells.append(row)
        best.append(2 + int(np.argmax(rs)))
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.82])
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=["Parameter", "Vicon"] + [textwrap.fill(n, 20) for n in labels],
                     loc="upper center", cellLoc="center", colWidths=[0.21, 0.11] + [0.68 / len(runs)] * len(runs))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 2.1)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK2 if c < 2 else INK if COLORS[c - 2] == "#eda100" else "#ffffff")
            cell.set_facecolor(COLORS[c - 2] if c >= 2 else "#f0efec")
            cell.set_height(cell.get_height() * 1.6)
        elif c == 1:
            cell.set_facecolor("#f0efec")
        elif len(runs) > 1 and c == best[r - 1]:
            cell.set_text_props(weight="bold")
    yield fig


def scatter_pages(runs, labels, params):
    limits = {}
    for p in params:
        values = np.concatenate([np.r_[r.loc[r["param"] == p, "true"], r.loc[r["param"] == p, "pred"]] for r in runs])
        lo, hi = np.percentile(values, [1, 99])
        limits[p] = (lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    for rows, name, color in zip(runs, labels, COLORS):
        fig, axes = plt.subplots(3, 5, figsize=PAGE)
        fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.07, wspace=0.32, hspace=0.6)
        fig.suptitle(f"Predicted vs Vicon — {name}", fontsize=14, weight="bold", y=0.96)
        fig.text(0.5, 0.905, "One dot per trial and side; dashed line = perfect agreement. Axes cover 98% of the "
                             "values (a few Vicon outliers fall outside), the same for every model.", ha="center", fontsize=9, color=INK2)
        for ax, p in zip(axes.flat, params):
            sel = rows[rows["param"] == p]
            lo, hi = limits[p]
            ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1)
            ax.scatter(sel["true"], sel["pred"], s=9, color=color, alpha=0.55, linewidths=0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            ax.set_title(label(p, "\n"), fontsize=9)
            ax.text(0.03, 0.97, f"MAE {fmt(sel['abs_err'].mean(), p)}\nr {np.corrcoef(sel['pred'], sel['true'])[0, 1]:.2f}",
                    transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("Vicon", fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel("Predicted", fontsize=8)
        for ax in axes.flat[len(params):]:
            ax.axis("off")
        yield fig


def git_commit(folder: str):
    """Short hash of the commit checked out in the git repository holding
    `folder`, "-dirty" if tracked files have uncommitted changes; None outside a repository."""
    result = subprocess.run(["git", "-C", folder, "describe", "--always", "--dirty", "--exclude=*"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    args = parse_args()
    runs = [load_run(folder) for folder in args.runs]
    params = sorted(runs[0]["param"].unique())
    folder = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(folder, exist_ok=True)
    commit = git_commit(folder)
    stamp = f"Generated {date.today():%Y-%m-%d}" + (f" · commit {commit}" if commit else "")
    pages = itertools.chain(summary_page(runs, args.labels), per_parameter_pages(runs, args.labels, params),
                            heatmap_pages(runs, args.labels, params), ground_truth_page(runs, args.labels, params),
                            scatter_pages(runs, args.labels, params))
    with PdfPages(args.output, metadata={"Subject": stamp}) as pdf:
        for fig in pages:
            fig.text(0.99, 0.01, stamp, ha="right", va="bottom", fontsize=7, color=MUTED)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {args.output} ({stamp})")


if __name__ == "__main__":
    main()
