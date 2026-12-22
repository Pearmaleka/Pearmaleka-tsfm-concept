"""Write paper/numbers.tex: every number quoted in the paper, computed from results/."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(x, d=2):
    return f"{x:.{d}f}"


def sci(x, d=1):
    """2.3e-05 -> 2.3\\times10^{-5} (for math mode)."""
    mant, exp = f"{x:.{d}e}".split("e")
    return f"{mant}\\times10^{{{int(exp)}}}"


def main():
    m = {}
    e1 = load("e1_summary.json")
    sizes = ["tiny", "mini", "small", "base"]
    hs = [e1[f"{s}|hard: noise vs sine"] for s in sizes]
    ht = [e1[f"{s}|hard: noise vs trend"] for s in sizes]
    m["EoneRandSineLo"] = fmt(min(min(h["rand_last_range"]) for h in hs))
    m["EoneRandSineHi"] = fmt(max(max(h["rand_last_range"]) for h in hs))
    m["EoneRandTrendLo"] = fmt(min(min(h["rand_last_range"]) for h in ht))
    m["EoneRandTrendHi"] = fmt(max(max(h["rand_last_range"]) for h in ht))
    m["EoneInputSine"] = fmt(hs[0]["raw_input"])
    m["EoneInputTrend"] = fmt(ht[0]["raw_input"])
    m["EoneStatsSine"] = fmt(hs[0]["summary_stats"])
    m["EoneGapSineLo"] = fmt(min(h["gap_last"] for h in hs))
    m["EoneGapSineHi"] = fmt(max(h["gap_last"] for h in hs))
    m["EoneGapTrendLo"] = fmt(min(h["gap_last"] for h in ht))
    m["EoneGapTrendHi"] = fmt(max(h["gap_last"] for h in ht))
    pt = [e1[f"{s}|paper: constant vs trend"] for s in sizes]
    m["EoneFisherRandTrendLo"] = sci(min(min(p["fisher_rand_last"]) for p in pt))
    m["EoneFisherRandTrendHi"] = sci(max(max(p["fisher_rand_last"]) for p in pt))
    m["EoneFisherBasePre"] = sci(pt[3]["fisher_pre_last"])
    m["EoneFisherBaseRandMax"] = sci(max(pt[3]["fisher_rand_last"]))

    e2 = load("e2_summary.json")
    for t in e2:
        T = t.capitalize()
        for a, A in [(0.5, "Half"), (1.0, "One"), (0.25, "Quarter")]:
            c = e2[t]["cells"]
            if f"PAPER|{a}" not in c:
                continue
            m[f"Etwo{T}Paper{A}"] = fmt(c[f"PAPER|{a}"]["median_r2"])
            m[f"Etwo{T}Rand{A}"] = fmt(c[f"RAND|{a}"]["median_r2"])
            if f"RPH|{a}" in c:
                m[f"Etwo{T}Rph{A}"] = fmt(c[f"RPH|{a}"]["median_r2"])
                m[f"Etwo{T}Shuf{A}"] = fmt(c[f"SHUF|{a}"]["median_r2"])
            m[f"Etwo{T}PhaseWithin{A}"] = f"{100 * c[f'PAPER|{a}']['share_within_pi4']:.0f}"
            m[f"Etwo{T}PhaseR{A}"] = fmt(c[f"PAPER|{a}"]["phase_resultant"])
            sh = e2[t]["tests"].get(f"phase_shift_PH90-PAPER|{a}")
            if sh:
                m[f"Etwo{T}Shift{A}"] = f"{np.degrees(sh['circ_mean']):.0f}"
                m[f"Etwo{T}ShiftR{A}"] = fmt(sh["resultant"])
            for o in ("RAND", "RPH", "SHUF"):
                tt = e2[t]["tests"].get(f"PAPER-{o}|{a}")
                if tt:
                    m[f"Etwo{T}Diff{o.capitalize()}{A}"] = fmt(tt["median_diff"])
                    m[f"Etwo{T}Diff{o.capitalize()}{A}Lo"] = fmt(tt["ci"][0])
                    m[f"Etwo{T}Diff{o.capitalize()}{A}Hi"] = fmt(tt["ci"][1])
                    m[f"Etwo{T}P{o.capitalize()}{A}"] = sci(tt["p_holm"], 0)
    e3 = load("e3_summary.json") or {}
    for k, d in e3.items():
        if k.endswith("|seeds"):
            size, corpus, _ = k.split("|")
            T, C = size.capitalize(), corpus.capitalize()
            m[f"Ethree{T}{C}Seeds"] = str(len(d))
            m[f"Ethree{T}{C}SeedSineMin"] = fmt(min(x["sine_ratio"] for x in d))
            m[f"Ethree{T}{C}SeedSineMax"] = fmt(max(x["sine_ratio"] for x in d))
            m[f"Ethree{T}{C}SeedAperMin"] = fmt(min(x["aper_ratio"] for x in d))
            m[f"Ethree{T}{C}SeedAperMax"] = fmt(max(x["aper_ratio"] for x in d))
            m[f"Ethree{T}{C}SeedProbeMax"] = fmt(max(x["probe_max_change"] for x in d), 3)
            continue
        size, corpus = k.split("|")
        T, C = size.capitalize(), corpus.capitalize()
        m[f"Ethree{T}{C}SineRatio"] = fmt(d["mae_sines"]["ratio"])
        m[f"Ethree{T}{C}SineLo"] = fmt(d["mae_sines"]["ratio_ci"][0])
        m[f"Ethree{T}{C}SineHi"] = fmt(d["mae_sines"]["ratio_ci"][1])
        m[f"Ethree{T}{C}AperRatio"] = fmt(d["mae_aperiodic"]["ratio"])
        m[f"Ethree{T}{C}AperLo"] = fmt(d["mae_aperiodic"]["ratio_ci"][0])
        m[f"Ethree{T}{C}AperHi"] = fmt(d["mae_aperiodic"]["ratio_ci"][1])
        p = d["probe|hard: noise vs sine"]
        m[f"Ethree{T}{C}ProbeBefore"] = fmt(p["before_mean"], 3)
        m[f"Ethree{T}{C}ProbeAfter"] = fmt(p["after_mean"], 3)
        m[f"Ethree{T}{C}ProbeMaxChange"] = fmt(
            max(abs(a - b) for a, b in zip(p["after_layers"], p["before_layers"], strict=True)), 3
        )
        m[f"Ethree{T}{C}SteerBefore"] = fmt(d["steer|PAPER|1.0"]["before"])
        m[f"Ethree{T}{C}SteerAfter"] = fmt(d["steer|PAPER|1.0"]["after"])
    changes = [x["probe_max_change"] for k, d in e3.items() if k.endswith("|seeds") for x in d]
    for k, d in e3.items():
        if not k.endswith("|seeds") and f"{k}|seeds" not in e3:
            p = d["probe|hard: noise vs sine"]
            changes.append(max(abs(a - b) for a, b in zip(p["after_layers"], p["before_layers"], strict=True)))
    ratios = [x["sine_ratio"] for k, d in e3.items() if k.endswith("|seeds") for x in d]
    ratios += [d["mae_sines"]["ratio"] for k, d in e3.items() if not k.endswith("|seeds") and f"{k}|seeds" not in e3]
    if ratios:
        m["EthreeSinePctMin"] = f"{round(100 * (min(ratios) - 1)):+d}".replace("-", "$-$")
        m["EthreeSinePctMax"] = f"{round(100 * (max(ratios) - 1)):+d}"
    if changes:
        m["EthreeProbeMaxAll"] = fmt(max(changes), 3)
        m["EthreeRuns"] = str(len(changes))
    e3b = load("e3b.json")
    if e3b:
        pre = np.mean(e3b["mae"]["pretrained"])
        for k, n in [
            ("finetuned", "Full"),
            ("pretrained + finetuned encoder", "Enc"),
            ("pretrained + finetuned decoder", "Dec"),
            ("pretrained + finetuned shared", "Emb"),
        ]:
            m[f"Ebee{n}"] = fmt(np.mean(e3b["mae"][k]) / pre)
        m["EbeeCkaLast"] = fmt(e3b["cka"][-1])
        m["EbeeRelLast"] = fmt(e3b["rel_change"][-1])
        m["EbeeWeightEnc"] = fmt(100 * e3b["weight_rel_change"]["encoder"], 1)
        pr = e3b["probes"]
        for key, n in [("lowsnr_noise_vs_sine", "Lowsnr"), ("phase_r2", "Phase"), ("log_period_r2", "Period")]:
            for mm, M in [("pretrained", "Pre"), ("finetuned", "Ft"), ("random_init", "Rand")]:
                m[f"Ebee{n}{M}"] = fmt(pr[mm][key][-1], 3 if n == "Period" else 2)
    out = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(m.items()))
    (ROOT / "paper" / "numbers.tex").write_text(out + "\n")
    print(len(m), "numbers")


if __name__ == "__main__":
    main()
