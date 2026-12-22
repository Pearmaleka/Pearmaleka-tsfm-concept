"""Summarise E2 (steering) per model: medians with bootstrap CIs, paired tests with Holm.

python experiments/analyze_e2.py tiny small base
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def boot_ci(v, stat=np.median, n=2000):
    v = np.asarray(v)
    s = [stat(RNG.choice(v, len(v))) for _ in range(n)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def holm(ps):
    order = np.argsort(ps)
    adj, m, run = np.empty(len(ps)), len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def circ_mean(a):
    a = np.asarray(a)
    return float(np.angle(np.exp(1j * a).mean())), float(np.abs(np.exp(1j * a).mean()))


def summarise(tag):
    rec = json.loads((ROOT / "results" / f"e2_{tag}.json").read_text())["records"]
    by = {}
    for q in rec:
        if q["kind"] == "constant":
            continue
        by.setdefault((q["condition"], q["alpha"]), []).append(q)
    alphas = sorted({a for _, a in by})
    out = {"cells": {}, "tests": {}}
    for (c, a), qs in sorted(by.items()):
        qs = sorted(qs, key=lambda q: q["input"])
        r2 = [q["r2_source_period"] for q in qs]
        cell = {
            "n": len(qs),
            "median_r2": float(np.median(r2)),
            "ci": boot_ci(r2),
            "median_amp": float(np.median([q["amp"] for q in qs])),
            "share_broken": float(np.mean([q["broken"] for q in qs])),
            "r2_64_gt_128": float(np.mean([q["r2_at_64"] > q["r2_at_128"] for q in qs])),
        }
        pe = [q["phase_err"] for q in qs if q["phase_err"] is not None]
        if pe:
            m, R = circ_mean(pe)
            cell.update(
                {"phase_err_mean": m, "phase_resultant": R, "share_within_pi4": float(np.mean(np.abs(pe) < np.pi / 4))}
            )
        out["cells"][f"{c}|{a}"] = cell

    def paired(c1, c2, a):
        x = np.array([q["r2_source_period"] for q in sorted(by[(c1, a)], key=lambda q: q["input"])])
        y = np.array([q["r2_source_period"] for q in sorted(by[(c2, a)], key=lambda q: q["input"])])
        d = x - y
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        return {"median_diff": float(np.median(d)), "ci": boot_ci(d), "p": float(p)}

    # transplant test: does moving the source phase by pi/2 move the output phase by pi/2?
    for a in alphas:
        if ("PAPER", a) in by and ("PH90", a) in by:
            p0 = {q["input"]: q["phase_err"] for q in by[("PAPER", a)]}
            p1 = {q["input"]: q["phase_err"] + np.pi / 2 for q in by[("PH90", a)]}
            shift = [float(wrap(p1[i] - p0[i])) for i in p0]
            m, R = circ_mean(shift)
            out["tests"][f"phase_shift_PH90-PAPER|{a}"] = {
                "circ_mean": m,
                "resultant": R,
                "expected": np.pi / 2,
                "share_within_pi4_of_expected": float(np.mean(np.abs(wrap(np.array(shift) - np.pi / 2)) < np.pi / 4)),
            }
    for other in ["RAND", "RPH", "SHUF", "AVG"]:
        tests = {a: paired("PAPER", other, a) for a in alphas if (other, a) in by and ("PAPER", a) in by}
        adj = holm([t["p"] for t in tests.values()]) if tests else []
        for (a, t), pa in zip(tests.items(), adj, strict=True):
            t["p_holm"] = pa
            out["tests"][f"PAPER-{other}|{a}"] = t
    return out


def main(tags):
    allout = {t: summarise(t) for t in tags if (ROOT / "results" / f"e2_{t}.json").exists()}
    (ROOT / "results" / "e2_summary.json").write_text(json.dumps(allout, indent=1))
    lines = [
        "| Model | α | PAPER | RAND | SHUF | AVG | RPH | PAPER − RAND (95% CI) | PAPER − RPH (95% CI) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t, o in allout.items():
        for a in sorted({float(k.split("|")[1]) for k in o["cells"]}):

            def cell(c, o=o, a=a):
                v = o["cells"].get(f"{c}|{a}")
                return f"{v['median_r2']:.2f}" if v else "–"

            def diff(c, o=o, a=a):
                v = o["tests"].get(f"PAPER-{c}|{a}")
                return f"{v['median_diff']:+.2f} ({v['ci'][0]:+.2f}, {v['ci'][1]:+.2f})" if v else "–"

            lines.append(
                f"| {t} | {a:g} | {cell('PAPER')} | {cell('RAND')} | {cell('SHUF')} | {cell('AVG')} | "
                f"{cell('RPH')} | {diff('RAND')} | {diff('RPH')} |"
            )
    lines += [
        "",
        "Share of inputs whose induced oscillation is within 45° of the source sines' phase, "
        "and the phase shift produced by building the vector from phase-π/2 sines:",
        "",
        "| Model | α | PAPER | AVG | SHUF | PH90 − PAPER shift (expected +90°) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t, o in allout.items():
        for a in sorted({float(k.split("|")[1]) for k in o["cells"]}):
            c = o["cells"]
            sh = o["tests"].get(f"phase_shift_PH90-PAPER|{a}")
            if f"AVG|{a}" not in c or not sh:
                continue
            lines.append(
                f"| {t} | {a:g} | {c[f'PAPER|{a}']['share_within_pi4']:.0%} | "
                f"{c[f'AVG|{a}']['share_within_pi4']:.0%} | "
                f"{c[f'SHUF|{a}']['share_within_pi4']:.0%} | {np.degrees(sh['circ_mean']):+.0f}° "
                f"(R = {sh['resultant']:.2f}) |"
            )
    lines += [
        "",
        "| Model | α | P64: period-64 fit beats period-128 | PAPER: period-64 fit beats period-128 |",
        "|---|---:|---:|---:|",
    ]
    for t, o in allout.items():
        for a in sorted({float(k.split("|")[1]) for k in o["cells"]}):
            p64 = o["cells"].get(f"P64|{a}")
            if not p64:
                continue
            lines.append(
                f"| {t} | {a:g} | {p64['r2_64_gt_128']:.0%} | {o['cells'][f'PAPER|{a}']['r2_64_gt_128']:.0%} |"
            )
    (ROOT / "results" / "e2_table.md").write_text("\n".join(lines) + "\n")
    for t, o in allout.items():
        print(f"== {t}")
        for k, c in o["cells"].items():
            extra = (
                f" phase {c['phase_err_mean']:+.2f} R={c['phase_resultant']:.2f} within45={c['share_within_pi4']:.2f}"
                if "phase_err_mean" in c
                else ""
            )
            print(
                f"{k:12s} R2 {c['median_r2']:.3f} [{c['ci'][0]:.3f},{c['ci'][1]:.3f}] amp {c['median_amp']:.3f} "
                f"64>128 {c['r2_64_gt_128']:.2f} broken {c['share_broken']:.2f}{extra}"
            )
        for k, tt in o["tests"].items():
            if k.startswith("phase_shift"):
                print(
                    f"{k:28s} mean {tt['circ_mean']:+.2f} (expected +1.57) R={tt['resultant']:.2f} "
                    f"within45 {tt['share_within_pi4_of_expected']:.2f}"
                )
            else:
                print(
                    f"{k:16s} diff {tt['median_diff']:+.3f} [{tt['ci'][0]:+.3f},{tt['ci'][1]:+.3f}] "
                    f"p_holm {tt['p_holm']:.2g}"
                )


if __name__ == "__main__":
    main(sys.argv[1:] or ["tiny", "mini", "small", "base"])
