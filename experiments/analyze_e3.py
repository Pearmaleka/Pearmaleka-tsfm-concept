"""Summarise E3: forecast error, probes and steering before and after fine-tuning."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def boot_ratio(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b)
    idx = RNG.integers(0, len(a), (n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def main():
    r = json.loads((ROOT / "results" / "e3.json").read_text())
    out, lines = {}, []
    for size in ("tiny", "mini", "small", "base"):
        base = next((v for k, v in r.items() if k.startswith(f"{size}|none|")), None)
        if base is None:
            continue
        for corpus in ("aperiodic", "periodic"):
            ft = next((v for k, v in r.items() if k.startswith(f"{size}|{corpus}|")), None)
            if ft is None:
                continue
            d = {}
            for m in ("mae_sines", "mae_aperiodic"):
                a, b = np.array(ft[m]), np.array(base[m])
                d[m] = {
                    "before": b.mean(),
                    "after": a.mean(),
                    "ratio": a.mean() / b.mean(),
                    "ratio_ci": boot_ratio(a, b),
                    "p": float(wilcoxon(a - b).pvalue),
                }
            for task in ("hard: noise vs sine", "hard: noise vs trend"):
                a, b = np.array(ft[f"probe|{task}"]), np.array(base[f"probe|{task}"])
                d[f"probe|{task}"] = {
                    "before_mean": b.mean(),
                    "after_mean": a.mean(),
                    "change_mean": a.mean() - b.mean(),
                    "before_last": b[-1],
                    "after_last": a[-1],
                    "change_last": a[-1] - b[-1],
                    "before_layers": b.tolist(),
                    "after_layers": a.tolist(),
                }
            for k in base:
                if k.startswith("steer|"):
                    a, b = np.array(ft[k]), np.array(base[k])
                    d[k] = {
                        "before": float(np.median(b)),
                        "after": float(np.median(a)),
                        "p": float(wilcoxon(a - b).pvalue) if np.any(a != b) else 1.0,
                    }
            d["final_loss"] = float(np.mean(ft["loss"][-50:]))
            d["first_loss"] = float(np.mean(ft["loss"][:50]))
            out[f"{size}|{corpus}"] = d
            ps = d["probe|hard: noise vs sine"]
            lines.append(
                f"| {size} | {corpus} | {d['mae_sines']['before']:.3f} → {d['mae_sines']['after']:.3f} "
                f"(×{d['mae_sines']['ratio']:.2f}) | "
                f"{d['mae_aperiodic']['before']:.3f} → {d['mae_aperiodic']['after']:.3f} "
                f"(×{d['mae_aperiodic']['ratio']:.2f}) | {ps['before_mean']:.3f} → {ps['after_mean']:.3f} | "
                f"{ps['before_last']:.3f} → {ps['after_last']:.3f} | "
                f"{d['steer|PAPER|0.5']['before']:.3f} → {d['steer|PAPER|0.5']['after']:.3f} |"
            )
    (ROOT / "results" / "e3_summary.json").write_text(json.dumps(out, indent=1, default=float))
    head = (
        "| Model | Fine-tuned on | Error on sines (scaled MAE) | Error on aperiodic series | "
        "Periodicity probe, mean over layers | Periodicity probe, last layer | Steering R², PAPER α=0.5 |\n"
        "|---|---|---|---|---|---|---|"
    )
    table = head + "\n" + "\n".join(lines)
    (ROOT / "results" / "e3_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
