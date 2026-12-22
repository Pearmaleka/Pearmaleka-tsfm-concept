"""Summarise E3b (exploratory) into results/e3b_table.md."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def ci(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b)
    idx = RNG.integers(0, len(a), (n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return np.percentile(r, [2.5, 97.5])


def main():
    r = json.loads((ROOT / "results" / "e3b.json").read_text())
    pre = np.array(r["mae"]["pretrained"])
    lines = [
        "Exploratory (not pre-registered), Chronos-T5 tiny, the aperiodic fine-tune re-run with the same seed "
        "(identical loss curve). Error on the 64 held-out sines:",
        "",
        "| Model | Scaled MAE | Relative to pretrained (95% CI) |",
        "|---|---:|---:|",
    ]
    names = {
        "pretrained": "pretrained",
        "finetuned": "fine-tuned on aperiodic data",
        "pretrained + finetuned encoder": "pretrained, fine-tuned encoder stack swapped in",
        "pretrained + finetuned decoder": "pretrained, fine-tuned decoder stack swapped in",
        "pretrained + finetuned shared": "pretrained, fine-tuned token embedding / output head swapped in",
    }
    for k, label in names.items():
        a = np.array(r["mae"][k])
        lo, hi = ci(a, pre)
        lines.append(f"| {label} | {a.mean():.3f} | ×{a.mean() / pre.mean():.2f} ({lo:.2f}-{hi:.2f}) |")
    L = len(r["cka"])
    lines += [
        "",
        "Encoder states on the held-out sines, pretrained vs fine-tuned, by layer (0 = embedding):",
        "",
        "| | " + " | ".join(str(i) for i in range(L)) + " |",
        "|---|" + "---:|" * L,
        "| linear CKA | " + " | ".join(f"{x:.3f}" for x in r["cka"]) + " |",
        "| relative change ‖ΔH‖/‖H‖ | " + " | ".join(f"{x:.2f}" for x in r["rel_change"]) + " |",
        "",
        "Probes that are not at ceiling (held-out; last layer, and best layer in brackets):",
        "",
        "| Probe | Pretrained | Fine-tuned | Random init |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [
        ("lowsnr_noise_vs_sine", "noise vs sine, amplitude 2-6 in noise sd 10 (accuracy)"),
        ("phase_r2", "sine phase (sin, cos), ridge R²"),
        ("log_period_r2", "log period, ridge R²"),
    ]:
        cells = [
            f"{r['probes'][m][key][-1]:.3f} ({max(r['probes'][m][key]):.3f})"
            for m in ("pretrained", "finetuned", "random_init")
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    w = r["weight_rel_change"]
    lines += [
        "",
        f"Relative weight change: encoder {w['encoder']:.4f}, decoder {w['decoder']:.4f}, "
        f"shared embedding {w['shared']:.4f}.",
    ]
    (ROOT / "results" / "e3b_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
