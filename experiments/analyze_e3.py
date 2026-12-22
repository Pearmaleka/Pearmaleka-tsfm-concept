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


def seed_table(r, out):
    """Exploratory: the same fine-tune with other training seeds (data order and dropout)."""
    rows = []
    for key, ft in r.items():
        size, corpus, _, seed = key.split("|")
        if corpus == "none" or seed == "0":
            continue
        base = next(v for k, v in r.items() if k.startswith(f"{size}|none|"))
        sine = np.array(ft["mae_sines"]).mean() / np.array(base["mae_sines"]).mean()
        aper = np.array(ft["mae_aperiodic"]).mean() / np.array(base["mae_aperiodic"]).mean()
        pa, pb = np.array(ft["probe|hard: noise vs sine"]), np.array(base["probe|hard: noise vs sine"])
        rows.append((size, corpus, int(seed), sine, aper, float(np.abs(pa - pb).max())))
    if not rows:
        return ""
    for size, corpus in {(a, b) for a, b, *_ in rows}:
        d0 = out[f"{size}|{corpus}"]
        p0 = d0["probe|hard: noise vs sine"]
        allr = [
            (
                0,
                d0["mae_sines"]["ratio"],
                d0["mae_aperiodic"]["ratio"],
                max(abs(a - b) for a, b in zip(p0["after_layers"], p0["before_layers"], strict=True)),
            )
        ]
        allr += [(sd, a, b, c) for z, cc, sd, a, b, c in rows if (z, cc) == (size, corpus)]
        out[f"{size}|{corpus}|seeds"] = [
            dict(zip(("seed", "sine_ratio", "aper_ratio", "probe_max_change"), x, strict=True)) for x in sorted(allr)
        ]
    lines = [
        "Exploratory: other training seeds (data order and dropout), same evaluation.",
        "",
        "| Model | Fine-tuned on | Seed | Error on sines | Error on aperiodic series | Largest probe change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for k in sorted(k for k in out if k.endswith("|seeds")):
        size, corpus, _ = k.split("|")
        for x in out[k]:
            lines.append(
                f"| {size} | {corpus} | {x['seed']} | ×{x['sine_ratio']:.2f} | ×{x['aper_ratio']:.2f} | "
                f"{x['probe_max_change']:.3f} |"
            )
    return "\n".join(lines)


def main():
    r = json.loads((ROOT / "results" / "e3.json").read_text())
    out, lines = {}, []
    for size in ("tiny", "mini", "small", "base"):
        base = next((v for k, v in r.items() if k.startswith(f"{size}|none|")), None)
        if base is None:
            continue
        for corpus in ("aperiodic", "periodic"):
            ft = next((v for k, v in r.items() if k.startswith(f"{size}|{corpus}|") and k.endswith("|0")), None)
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
    head = (
        "| Model | Fine-tuned on | Error on sines (scaled MAE) | Error on aperiodic series | "
        "Periodicity probe, mean over layers | Periodicity probe, last layer | Steering R², PAPER α=0.5 |\n"
        "|---|---|---|---|---|---|---|"
    )
    table = head + "\n" + "\n".join(lines)
    seeds = seed_table(r, out)
    if seeds:
        table += "\n\n" + seeds
    (ROOT / "results" / "e3_summary.json").write_text(json.dumps(out, indent=1, default=float))
    (ROOT / "results" / "e3_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
