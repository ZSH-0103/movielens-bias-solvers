"""Regenerate the paper's figure and tables from the archived measurements."""

import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "exhibits"
METHODS = ("SD", "CG", "PCG", "BGS", "Balanced BGS")
COLORS = ("#777777", "#3366A1", "#BD6431", "#7672A9", "#007A65")
STYLES = ((0, (1, 1)), "-.", (0, (4, 1)), (0, (6, 2)), "-")


def read(name):
    with (ROOT / "results" / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(name, rows):
    (GENERATED / f"{name}.tex").write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


def count(row):
    return row["iterations"] if row["converged"] == "True" else r"$>500$"


def tables():
    runs, spectra, prediction = read("runs"), read("spectra"), read("prediction")
    rows = []
    for method in METHODS:
        fields = [method]
        for dataset in ("100K", "1M"):
            sample = [row for row in runs if row["dataset"] == dataset and row["method"] == method and float(row["ridge"]) == 10]
            iters = [int(row["iterations"]) for row in sample]; assert len(sample) == 3
            if all(row["converged"] == "True" for row in sample):
                it = str(median(iters)) if max(iters) == min(iters) else f"{median(iters)} [{min(iters)}--{max(iters)}]"
            else:
                assert all(row["converged"] == "False" for row in sample)
                it = r"$>500$"
            fields.extend([it, f"{1000 * median(float(row['seconds']) for row in sample):.1f}"])
        rows.append(fields)
    table("main", rows)
    rows = []
    for diagnostic in spectra:
        dataset, ridge = diagnostic["dataset"], diagnostic["ridge"]
        sample = {row["method"]: row for row in runs if row["dataset"] == dataset and row["ridge"] == ridge and row["seed"] == "11"}
        rows.append([dataset, f"{float(ridge):g}", f"{float(diagnostic['raw']):.1f}", f"{float(diagnostic['scaled']):.1f}",
                     f"{float(diagnostic['bgs_factor']):.3f}", *[count(sample[method]) for method in METHODS]])
    table("sensitivity", rows)
    rows = []
    for dataset in ("100K", "1M"):
        for split, label in (("11", "Random"), ("time", "Chronological")):
            row = next(row for row in prediction if row["dataset"] == dataset and row["split"] == split)
            cold = 100 * int(row["cold"]) / int(row["test"])
            rows.append([dataset, label, f"{cold:.3f}\\%", *[f"{float(row[key]):.4f}" for key in ("mean_rmse", "fit_rmse", "warm_rmse", "cold_rmse")]])
    table("prediction", rows)


def convergence_plot():
    traces = read("traces")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.labelcolor": "#282828", "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444"})
    figure, axes = plt.subplots(1, 2, figsize=(7.25, 3.30), sharey=True)
    for axis, dataset in zip(axes, ("100K", "1M")):
        for method, color, style in zip(METHODS, COLORS, STYLES):
            sample = [row for row in traces if row["dataset"] == dataset and row["seed"] == "11" and float(row["ridge"]) == 10 and row["method"] == method]
            steps = [int(row["iteration"]) for row in sample]; residual = [float(row["residual"]) for row in sample]
            axis.plot(steps, residual, color=color, linestyle=style, linewidth=1.65)
            axis.plot(steps[-1], residual[-1], "o" if residual[-1] <= 1e-7 else "X", color=color, ms=4)
        axis.axhline(1e-7, color="#888888", lw=.75, ls="--", zorder=0)
        axis.set(yscale="log", ylim=(8e-9, 2), xlim=(-0.6, 560), xlabel="Iteration / complete block sweep")
        axis.set_xscale("symlog", linthresh=10, linscale=.65)
        ticks = [0, 10, 30, 100, 500]; axis.set_xticks(ticks, labels=list(map(str, ticks)))
        axis.grid(axis="y", color="#E3E6E8", lw=.6); axis.set_axisbelow(True)
        axis.set_title(f"MovieLens {dataset}", loc="left", fontweight="bold", fontsize=10)
    axes[0].set_ylabel("Relative stationarity residual")
    handles = [Line2D([], [], color=color, ls=style, lw=1.8, label=method) for method, color, style in zip(METHODS, COLORS, STYLES)]
    figure.legend(handles=handles, loc="lower center", ncol=5, frameon=False, handlelength=2.5, columnspacing=1.4)
    figure.subplots_adjust(left=.103, right=.982, top=.91, bottom=.255, wspace=.15)
    figure.savefig(GENERATED / "convergence.pdf", metadata={"CreationDate": None}); plt.close(figure)


if __name__ == "__main__":
    GENERATED.mkdir(exist_ok=True)
    tables(); convergence_plot()
