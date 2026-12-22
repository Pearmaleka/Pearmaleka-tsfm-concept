"""Figures from results/*.json into figures/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
C = {"pretrained": "#2a78d6", "random": "#eb6834", "input": "#6b6a63"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#8a63d2", "#6b6a63"]
MUTED, GRID = "#6b6a63", "#e4e3dd"


def tidy(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=8)


def e1():
    r = json.loads((RES / "e1_probing.json").read_text())
    sizes = [s for s in ("tiny", "mini", "small", "base") if f"{s}|pretrained|0|hard: noise vs sine" in r]
    tasks = ["paper: constant vs sine", "hard: noise vs sine", "hard: noise vs trend"]
    fig, axes = plt.subplots(
        len(tasks), len(sizes), figsize=(2.6 * len(sizes), 2.2 * len(tasks)), sharey=True, squeeze=False
    )
    for i, task in enumerate(tasks):
        for j, size in enumerate(sizes):
            ax = axes[i, j]
            p = r.get(f"{size}|pretrained|0|{task}")
            q = np.array([r[k]["acc"] for k in r if k.startswith(f"{size}|random|") and k.endswith(task)])
            if p is None or not len(q):
                ax.axis("off")
                continue
            x = np.arange(len(p["acc"]))
            ax.fill_between(x, q.min(0), q.max(0), color=C["random"], alpha=0.25, lw=0)
            ax.plot(x, q.mean(0), color=C["random"], lw=1.5, label="random init (5 seeds)")
            ax.plot(x, p["acc"], color=C["pretrained"], lw=2, marker="o", ms=3, label="pretrained")
            ax.axhline(r[f"inputs|{task}"]["raw_scaled"], color=C["input"], lw=1, ls="--", label="probe on input")
            ax.set_ylim(0.45, 1.02)
            ax.set_xticks(x)
            tidy(
                ax,
                f"{task}\n{size}" if j == 0 else size,
                "layer (0 = embedding)" if i == len(tasks) - 1 else None,
                "held-out accuracy" if j == 0 else None,
            )
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "e1_probing.png", dpi=150)
    plt.close(fig)


def e2():
    s = json.loads((RES / "e2_summary.json").read_text())
    tags = list(s)
    conds = ["PAPER", "RAND", "SHUF", "AVG", "RPH"]  # transplant conditions are in the README table
    fig, axes = plt.subplots(1, len(tags), figsize=(3.4 * len(tags), 3.0), sharey=True, squeeze=False)
    for j, t in enumerate(tags):
        ax = axes[0, j]
        for k, c in enumerate(conds):
            cells = {float(key.split("|")[1]): v for key, v in s[t]["cells"].items() if key.split("|")[0] == c}
            if not cells:
                continue
            a = sorted(cells)
            m = [cells[x]["median_r2"] for x in a]
            lo = [cells[x]["ci"][0] for x in a]
            hi = [cells[x]["ci"][1] for x in a]
            ax.plot(a, m, color=SERIES[k], lw=2 if c == "PAPER" else 1.3, marker="o", ms=3, label=c)
            ax.fill_between(a, lo, hi, color=SERIES[k], alpha=0.12, lw=0)
        ax.set_xscale("log")
        tidy(ax, f"Chronos-T5 {t}", "steering strength α", "median R² of a period-128 fit" if j == 0 else None)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "e2_steering.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    for f in (e1, e2):
        try:
            f()
            print("ok", f.__name__)
        except (FileNotFoundError, ValueError, KeyError) as e:
            print("skip", f.__name__, repr(e)[:80])


if __name__ == "__main__":
    main()
