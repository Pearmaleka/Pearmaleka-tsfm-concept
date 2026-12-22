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
    rows = [
        (["PAPER", "RAND", "SHUF", "AVG", "RPH"], "median_r2", "median R² of a period-128 fit"),
        (["PAPER", "SHUF", "AVG"], "share_within_pi4", "share within 45° of source phase"),
    ]
    fig, axes = plt.subplots(2, len(tags), figsize=(3.4 * len(tags), 5.4), sharex=True, squeeze=False)
    order = ["PAPER", "RAND", "SHUF", "AVG", "RPH"]
    for i, (conds, field, ylabel) in enumerate(rows):
        for j, t in enumerate(tags):
            ax = axes[i, j]
            for c in conds:
                k = order.index(c)
                cells = {float(key.split("|")[1]): v for key, v in s[t]["cells"].items() if key.split("|")[0] == c}
                a = sorted(x for x in cells if cells[x].get(field) is not None)
                if not a:
                    continue
                ax.plot(
                    a,
                    [cells[x][field] for x in a],
                    color=SERIES[k],
                    lw=2 if c == "PAPER" else 1.3,
                    marker="o",
                    ms=3,
                    label=c,
                )
                if field == "median_r2":
                    ax.fill_between(
                        a,
                        [cells[x]["ci"][0] for x in a],
                        [cells[x]["ci"][1] for x in a],
                        color=SERIES[k],
                        alpha=0.12,
                        lw=0,
                    )
            if field == "share_within_pi4":
                ax.axhline(0.25, color=MUTED, lw=1, ls="--")
                ax.text(0.1, 0.27, "chance", color=MUTED, fontsize=7)
                ax.set_ylim(0, 1.02)
            ax.set_xscale("log")
            ax.set_xticks([0.1, 0.25, 0.5, 1], ["0.1", "0.25", "0.5", "1"])
            ax.minorticks_off()
            tidy(
                ax,
                f"Chronos-T5 {t}" if i == 0 else None,
                "steering strength α" if i == 1 else None,
                ylabel if j == 0 else None,
            )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "e2_steering.png", dpi=150)
    plt.close(fig)


def e3():
    r = json.loads((RES / "e3b.json").read_text())
    rng = np.random.default_rng(0)
    pre = np.array(r["mae"]["pretrained"])
    names = {
        "finetuned": "whole model\nfine-tuned",
        "pretrained + finetuned encoder": "fine-tuned encoder\nonly",
        "pretrained + finetuned decoder": "fine-tuned decoder\nonly",
        "pretrained + finetuned shared": "fine-tuned embedding\n/ head only",
    }
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.1), gridspec_kw={"width_ratios": [1, 1.35]})
    y = np.arange(len(names))[::-1]
    for yi, k in zip(y, names, strict=True):
        a = np.array(r["mae"][k])
        idx = rng.integers(0, len(a), (2000, len(a)))
        lo, hi = np.percentile(a[idx].mean(1) / pre[idx].mean(1), [2.5, 97.5])
        m = a.mean() / pre.mean()
        a1.barh(yi, m - 1, left=1, height=0.55, color=SERIES[0] if k == "finetuned" else "#9cc0ec")
        a1.plot([lo, hi], [yi, yi], color="#2f2e2b", lw=1.2)
        a1.text(max(hi, m) + 0.01, yi, f"×{m:.2f}", va="center", fontsize=8, color="#2f2e2b")
    a1.axvline(1, color=MUTED, lw=1)
    a1.set_yticks(y, list(names.values()), fontsize=8)
    a1.set_xlim(0.95, 1.65)
    tidy(a1, "Ability: error on held-out sines", "relative to pretrained (95% CI)")
    a1.grid(False)
    probes = {
        "lowsnr_noise_vs_sine": "faint sine in noise\n(accuracy)",
        "phase_r2": "sine phase\n(ridge R²)",
        "log_period_r2": "log period\n(ridge R²)",
    }
    groups = [
        ("pretrained", "pretrained", SERIES[0]),
        ("finetuned", "fine-tuned", SERIES[2]),
        ("random_init", "random init", SERIES[1]),
    ]
    x = np.arange(len(probes))
    for g, (key, label, col) in enumerate(groups):
        v = [r["probes"][key][p][-1] for p in probes]
        a2.bar(x + (g - 1) * 0.26, v, width=0.24, color=col, label=label)
        for xi, vi in zip(x, v, strict=True):
            a2.text(xi + (g - 1) * 0.26, max(vi, 0) + 0.02, f"{vi:.2f}", ha="center", fontsize=6, color="#2f2e2b")
    a2.set_xticks(x, list(probes.values()), fontsize=8)
    a2.set_ylim(0, 1.3)
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    a2.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    tidy(a2, "Probes on the last encoder layer", None, "held-out score")
    fig.tight_layout()
    fig.savefig(FIG / "e3_capability_vs_probes.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    for f in (e1, e2, e3):
        try:
            f()
            print("ok", f.__name__)
        except (FileNotFoundError, ValueError, KeyError) as e:
            print("skip", f.__name__, repr(e)[:80])


if __name__ == "__main__":
    main()
