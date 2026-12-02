"""Check Markdown links and direction status blocks.

Run from the repository root:

    python -B docs/check_links.py

Exit code 1 means a broken relative link or a direction README without a
valid status block.
"""
from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", "runtime", "__pycache__"}
VALID_STATUS = {"active", "paused", "completed", "retired", "archived", "superseded"}
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
STATUS_RE = re.compile(r">\s*\*\*状态：`([a-z]+)`\*\*")


def markdown_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*.md"):
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        files.append(path)
    return sorted(files)


def strip_fences(text: str) -> str:
    out = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def check_links() -> list[str]:
    broken = []
    for path in markdown_files():
        text = strip_fences(path.read_text(encoding="utf-8", errors="replace"))
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            relative = urllib.parse.unquote(target.split("#", 1)[0])
            if not relative:
                continue
            resolved = (path.parent / relative).resolve()
            if not resolved.exists():
                broken.append(f"{path.relative_to(ROOT)} -> {target}")
    return broken


def direction_readmes() -> list[Path]:
    base = ROOT / "directions"
    if not base.exists():
        return []
    result = []
    for path in sorted(base.rglob("README.md")):
        rel = path.relative_to(ROOT)
        parts = rel.parts
        if parts == ("directions", "README.md"):
            continue
        if "_template" in parts:
            continue
        result.append(path)
    return result


def check_statuses() -> list[str]:
    errors = []
    for path in direction_readmes():
        text = path.read_text(encoding="utf-8", errors="replace")
        head = "\n".join(text.splitlines()[:12])
        match = STATUS_RE.search(head)
        if not match:
            errors.append(f"{path.relative_to(ROOT)}: missing status block")
        elif match.group(1) not in VALID_STATUS:
            errors.append(
                f"{path.relative_to(ROOT)}: invalid status `{match.group(1)}`"
            )
    return errors


def main() -> int:
    broken = check_links()
    status_errors = check_statuses()
    for line in broken:
        print("BROKEN", line)
    for line in status_errors:
        print("STATUS", line)
    if broken or status_errors:
        print(
            f"\n{len(broken)} broken link(s), {len(status_errors)} status error(s)",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: {len(markdown_files())} Markdown files, "
        f"{len(direction_readmes())} direction READMEs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
