"""Insert generated result tables into README.md between <!-- NAME --> and <!-- /NAME --> markers."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = {
    "E1": "results/e1_table.md",
    "E2": "results/e2_table.md",
    "E3": "results/e3_table.md",
    "E3B": "results/e3b_table.md",
    "FINDINGS": "notes/findings.md",
}


def main():
    readme = ROOT / "README.md"
    text = readme.read_text()
    for name, path in BLOCKS.items():
        p = ROOT / path
        if not p.exists():
            continue
        body = p.read_text().strip()
        text, n = re.subn(
            rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)",
            lambda m, body=body: m.group(1) + body + "\n" + m.group(2),
            text,
            flags=re.S,
        )
        print(name, "replaced" if n else "marker missing")
    readme.write_text(text)


if __name__ == "__main__":
    main()
