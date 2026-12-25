"""Put the current reports into the paper drafts: everything between <!-- begin:NAME --> and
<!-- end:NAME --> becomes reports/NAME.md. Run again after any step that changes a report.

  python paper/build.py
"""

import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPORTS = PAPER.parent / "reports"
MARK = re.compile(r"(<!-- begin:(\S+) -->\n).*?(\n<!-- end:\2 -->)", re.DOTALL)


def section(name: str, reports: Path) -> str:
    path = reports / f"{name}.md"
    if not path.exists():
        return f"*Not run yet (`reports/{name}.md` does not exist).*"
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]  # the paper has its own heading
    body = "\n".join("##" + line if line.startswith("#") else line for line in lines).strip()
    return body.replace("](figures/", "](../reports/figures/")


def fill(text: str, reports: Path = REPORTS) -> str:
    return MARK.sub(lambda m: m.group(1) + section(m.group(2), reports) + m.group(3), text)


def main() -> int:
    for path in sorted(PAPER.glob("*.md")):
        before = path.read_text(encoding="utf-8")
        after = fill(before)
        if after != before:
            path.write_text(after, encoding="utf-8")
        waiting = after.count("*Not run yet")
        print(f"{path.name}: {len(MARK.findall(after))} result sections, {waiting} without results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
