"""Plot the two 4 by 3 figures from the empirical iteration curves."""
import csv
from collections import defaultdict
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from intrinsic import R1_SQ_VALUES, EPS, EPS_X, relative_condition_number
from iteration_curves import CURVES, FAMILIES, ROOT, read_r1_sq


def graph():
    """Use actual outer iteration indices, including initialization."""
    from matplotlib.lines import Line2D

    series = defaultdict(list)
    with CURVES.open() as f:
        for row in csv.DictReader(f):
            key = (row["metric"], read_r1_sq(row), row["target"], row["method"])
            series[key].append([float(row[t]) for t in ("iteration", "mean", "min", "max")])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#97a6af", "axes.linewidth": .7,
        "axes.axisbelow": True, "axes.titleweight": "semibold",
        "axes.titlecolor": "#172e42", "text.color": "#172e42",
        "axes.labelcolor": "#172e42", "xtick.color": "#294052",
        "ytick.color": "#294052", "xtick.major.size": 3, "ytick.major.size": 0,
        "xtick.major.pad": 4, "ytick.major.pad": 5, "legend.frameon": False,
    })
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    styles = {
        "MLA": dict(color="#264e81", label="MLA"),
        "UMLA": dict(color="#bd461c", label="UMLA (bound)", marker="o"),
    }
    handles = [Line2D([], [], lw=1.8, ms=4.5, **style) for style in styles.values()]
    handles.append(Line2D([], [], color="#51585b", ls=(0, (4, 3)), lw=1, label="Tolerance"))
    def draw(ax, metric, family, r1_sq):
        # A common log(1+n) axis retains n=0 and separates early sweeps.
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set_xlim(-.075, 1420)
        ax.set_xticks([0, 1, 2, 4, 12, 50, 200, 1000])
        ax.tick_params(axis="x", labelsize=9.5, color="#97a6af")
        ax.set_yscale("log")
        tol = EPS if metric == "intrinsic" else EPS_X[family]
        if metric == "intrinsic" or family == "normal":
            lim, ticks = (.034, 25), [.05, .1, .5, 2, 10]
        elif family == "beta":
            lim, ticks = (.0009, .50), [.001, .005, .03, .1, .3]
        else:
            lim, ticks = (.00045, .21), [.001, .003, .012, .04, .1]
        ax.set_ylim(*lim)
        ax.set_yticks(ticks, labels=[f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="y", color="#dfe6ea", lw=.65)
        ax.axhline(tol, color="#51585b", ls=(0, (4, 3)), lw=1)
        for method, style in styles.items():
            n, mean, low, high = np.array(series[metric, r1_sq, family, method]).T
            assert low.min() > lim[0] and high.max() < lim[1]
            ax.fill_between(n, low, high, facecolor=style["color"], alpha=.16, linewidth=0)
            ax.plot(n, mean, lw=1.55, ms=3.6, mew=.85, **style)

    for metric, symbol in [("intrinsic", r"$\mathcal{W}_{2,G}$"),
                           ("euclidean", r"$\mathcal{W}_2$")]:
        fig, axes = plt.subplots(len(R1_SQ_VALUES), len(FAMILIES), figsize=(9.6, 10.6))
        for i, r1_sq in enumerate(R1_SQ_VALUES):
            kappa = relative_condition_number(r1_sq)
            label = rf"$\kappa = \frac{{{kappa.numerator}}}{{{kappa.denominator}}}$"
            for j, (family, title) in enumerate(FAMILIES.items()):
                ax = axes[i, j]
                if i == 0:
                    ax.set_title(title, fontsize=13, pad=9)
                if j == len(FAMILIES) - 1:
                    ax.text(1.06, .5, label, transform=ax.transAxes,
                            ha="left", va="center", fontsize=12)
                if j == 0:
                    ax.set_ylabel(symbol, fontsize=15)
                draw(ax, metric, family, r1_sq)
        fig.legend(handles=handles, ncol=len(handles), loc="upper center", fontsize=12, columnspacing=1.6)
        fig.supxlabel("Outer iterations", fontsize=13, y=.008)
        fig.subplots_adjust(left=.091, right=.903, top=.907, bottom=.064,
                            wspace=.31, hspace=.32)
        fig.savefig(figures / f"iterations_{metric}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    graph()
