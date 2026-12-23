#!/usr/bin/env python3
"""Print the section of CHANGELOG.md for one version, as release notes.

Usage: changelog_section.py VERSION [CHANGELOG]

Exits with an error when there is no such section or it is empty.
"""

import re
import sys
from pathlib import Path


def section(changelog: str, version: str) -> str:
    """Body of the ``## [version]`` section, without heading or link references."""
    match = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)",
        changelog,
        re.MULTILINE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def unwrap(text: str) -> str:
    """Join hard-wrapped lines: GitHub release notes show every line break."""
    return re.sub(r"(?<=\S)\n(?![\n#]|\s*[-*] )[ \t]*(?=\S)", " ", text)


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print(__doc__, file=sys.stderr)
        return 2
    version = argv[0]
    default = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
    path = Path(argv[1]) if len(argv) == 2 else default
    body = section(path.read_text(encoding="utf-8"), version)
    if not body:
        print(f"{path}: no section for version {version}", file=sys.stderr)
        return 1
    # Headings are not wrapped, so the line after one must stay on its own.
    sys.stdout.reconfigure(encoding="utf-8")
    print(unwrap(re.sub(r"^(#+ .*)\n(?=\S)", r"\1\n\n", body, flags=re.MULTILINE)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
