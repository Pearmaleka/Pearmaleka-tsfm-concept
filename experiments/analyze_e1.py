"""Summarise E1 into results/e1_summary.json and a Markdown table."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    r = json.loads((ROOT / "results" / "e1_probing.json").read_text())
    tasks = sorted({k.split("|")[-1] for k in r if not k.startswith("inputs")})
    sizes = [s for s in ("tiny", "mini", "small", "base", "large") if any(k.startswith(s + "|") for k in r)]
    rows, out = [], {}
    for task in tasks:
        inp = r[f"inputs|{task}"]
        for size in sizes:
            pre = r.get(f"{size}|pretrained|0|{task}")
            rnd = [r[k]["acc"] for k in r if k.startswith(f"{size}|random|") and k.endswith(task)]
            if not pre or not rnd:
                continue
            p, q = np.array(pre["acc"]), np.array(rnd)
            null = np.array(pre["perm_null_last"])
            d = {
                "pre_last": p[-1],
                "pre_mean": p.mean(),
                "pre_max": p.max(),
                "pre_embed": p[0],
                "rand_last": q[:, -1].mean(),
                "rand_last_range": [q[:, -1].min(), q[:, -1].max()],
                "rand_max": q.max(1).mean(),
                "gap_last": p[-1] - q[:, -1].mean(),
                "perm_null_last_max": null.max(),
                "raw_input": inp["raw_scaled"],
                "summary_stats": inp["summary_stats"],
                "fisher_pre_last": pre["fisher_in_sample_n20"][-1],
                "fisher_rand_last": [
                    r[k]["fisher_in_sample_n20"][-1] for k in r if k.startswith(f"{size}|random|") and k.endswith(task)
                ],
                "n_random_seeds": len(q),
            }
            out[f"{size}|{task}"] = d
            rows.append(
                f"| {task} | {size} | {d['pre_embed']:.2f} | {d['pre_last']:.2f} | {d['pre_max']:.2f} | "
                f"{d['rand_last']:.2f} ({d['rand_last_range'][0]:.2f}-{d['rand_last_range'][1]:.2f}) | "
                f"{d['rand_max']:.2f} | {d['gap_last']:+.2f} | {d['raw_input']:.2f} | {d['summary_stats']:.2f} |"
            )
    (ROOT / "results" / "e1_summary.json").write_text(json.dumps(out, indent=1, default=float))
    head = (
        "| Task | Model | Pretrained, embedding | Pretrained, last layer | Pretrained, best layer | "
        "Random init, last (range) | Random init, best | Gap at last layer | Input probe | 6 statistics |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    table = head + "\n" + "\n".join(rows)
    (ROOT / "results" / "e1_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
