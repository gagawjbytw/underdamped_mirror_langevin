"""Redraw the four 100-dimensional figures from the product-target experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from product_curves import ROOT, DATA, TOL, ALPHA, totals

BLUE, RED, GRAY = "#264e81", "#bd461c", "#51585b"
METRICS = {"W2G": ("intrinsic", r"$\mathcal{W}_{2,G}$"),
           "W2": ("euclidean", r"$\mathcal{W}_2$")}


def read(file):
    with (DATA / file).open(newline="") as f:
        return list(csv.DictReader(f))


def cross(values):
    above = np.flatnonzero(values >= TOL)
    assert values[-1] < TOL
    return int(above[-1] + 1) if above.size else 0


def series():
    """Check the CSV against the block costs and both published tables."""
    recorded = {}
    for row in read("product.csv"):
        key = (row["case"], row["method"], float(row["alpha"]), row["metric"])
        path = recorded.setdefault(key, [])
        assert len(path) == int(row["iteration"])
        path.append([float(row[f"batch_{i}"]) for i in range(1, 5)] +
                    [float(row[q]) for q in ("mean", "min", "max")])
    curves = {}
    for key, vals in totals():
        np.testing.assert_allclose(recorded.pop(key), np.column_stack(
            (vals, vals.mean(1), vals.min(1), vals.max(1))), rtol=1e-12)
        curves[key] = vals
    assert not recorded and len(curves) == 12
    paper = ROOT / "main.tex"
    tex = paper.read_text() if paper.is_file() else None
    for case, steps in ALPHA.items():
        label = "box100" if case == "box" else "gaussian100"
        if tex is not None:
            table = tex.split(r"\label{tab:" + label + "}")[1].split(r"\end{tabular}")[0]
        for (metric, (name, _)), alpha in zip(METRICS.items(), steps):
            mla = curves[case, "MLA", alpha, name]
            umla = curves[case, "UMLA", 0., name]
            np.testing.assert_allclose(mla[0], umla[0], atol=1e-12)
            a, b = cross(mla.mean(1)), cross(umla.mean(1))
            if tex is None:
                yield (case, metric), (alpha, mla, umla)
                continue
            if case == "box":
                tag = r"$\WG$" if metric == "W2G" else r"$\WE$"
                text = f"{tag} & ${alpha:.2f}$ & {a} & {b}"
                assert text + r"\\" in table, text
            else:
                tag = r"$I_d$" if case == "identity" else r"$\Sigma^{-1}$"
                row = next(x for x in table.splitlines() if x.startswith(tag))
                fields = row.rstrip("\\").split("&")[1:]
                k = 0 if metric == "W2G" else 2
                assert float(fields[k].strip(" $")) == alpha
                assert fields[k+1].strip() == f"{a} / {b}", row
            yield (case, metric), (alpha, mla, umla)


def plot(out):
    curves = dict(series())
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#97a6af", "axes.linewidth": .7,
        "axes.axisbelow": True, "axes.titlecolor": "#172e42", "text.color": "#172e42",
        "axes.labelcolor": "#172e42", "xtick.color": "#294052", "ytick.color": "#294052",
        "xtick.major.size": 3, "ytick.major.size": 0, "legend.frameon": False,
    })
    handles = [Line2D([], [], color=BLUE, lw=1.8, label="MLA"),
               Line2D([], [], color=RED, lw=1.6, marker="o", ms=4.2, label="UMLA (bound)"),
               Line2D([], [], color=GRAY, lw=1, ls=(0, (4, 3)), label="Tolerance")]
    out.mkdir(exist_ok=True)
    for family, cases in (("gaussian", ["identity", "newton"]), ("box", ["box"])):
        box = family == "box"
        for metric, (suffix, symbol) in METRICS.items():
            fig, axes = plt.subplots(1, len(cases), squeeze=False,
                                     figsize=(4.75, 3.45) if box else (9.6, 2.72))
            for ax, case in zip(axes[0], cases):
                alpha, mla, umla = curves[case, metric]
                print(case, metric, alpha, cross(mla.mean(1)), "/", cross(umla.mean(1)))
                end = len(mla)-1
                xticks = [0, 1, 2, 4, 8, 20, 50, 150, 400] if box else [0, 1, 2, 4, 8, 20, 60, 200, 700]
                if end == 2600:
                    xticks += [2000]
                ax.set_xscale("function", functions=(np.log1p, np.expm1))
                ax.set_xlim(-.065, end*1.1)
                ax.set_xticks(xticks, [str(t) for t in xticks])
                ax.tick_params(axis="x", labelsize=9.5, color="#97a6af")
                ax.set_yscale("log")
                if box and metric == "W2G":
                    lim, ticks = (.019, 26), [.03, .1, .5, 1, 5, 10, 20]
                elif box:
                    lim, ticks = (.004, 14), [.005, .01, .05, .1, .5, 1, 5, 10]
                elif case == "identity":
                    lim, ticks = (.25, 180), [.3, .5, 1, 5, 10, 50, 100]
                elif metric == "W2G":
                    lim, ticks = (.006, 26), [.01, .05, .1, .5, 1, 5, 20]
                else:
                    lim, ticks = (.045, 185), [.05, .1, .5, 1, 5, 10, 50, 150]
                ax.set_ylim(*lim)
                ax.set_yticks(ticks, [f"{x:g}" for x in ticks])
                ax.minorticks_off()
                ax.grid(axis="y", color="#dfe6ea", lw=.65)
                ax.axhline(TOL, color=GRAY, ls=(0, (4, 3)), lw=1)
                for vals, color, marker in ((mla, BLUE, None), (umla, RED, "o")):
                    assert lim[0] < vals.min() and vals.max() < lim[1]
                    n = np.arange(len(vals))
                    ax.fill_between(n, vals.min(1), vals.max(1), color=color, alpha=.16, lw=0)
                    ax.plot(n, vals.mean(1), color=color, marker=marker, lw=1.55, ms=3.6, mew=.85)
                if ax == axes[0, 0]:
                    ax.set_ylabel(symbol, fontsize=14)
                if not box:
                    ax.set_title(r"$G=I_d$" if case == "identity" else r"$G=\Sigma^{-1}$",
                                 fontsize=12, pad=3.5)
            fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.53, 1.015),
                       fontsize=10 if box else 11, columnspacing=1.2, handlelength=2.)
            fig.supxlabel("Outer iterations", fontsize=12, y=.008)
            if box:
                fig.subplots_adjust(left=.19, right=.966, top=.88, bottom=.177)
            else:
                fig.subplots_adjust(left=.084, right=.982, top=.789, bottom=.20, wspace=.25)
            fig.savefig(out / f"iterations_{family}_{suffix}.pdf", metadata={"CreationDate": None})
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    plot(parser.parse_args().output)
