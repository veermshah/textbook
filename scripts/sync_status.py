"""Sets each chapter's status in chapters.ts from its Markdown file:
a <StatusBadge status="draft|outline" /> tag means that status; no tag means complete.

Usage: python3 scripts/sync_status.py [filter ...]   # only chapters whose "part/slug" contains a filter"""
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent / "docs"
ts = root / ".vitepress" / "chapters.ts"
out, part = [], None
for line in ts.read_text().splitlines():
    m = re.search(r"dir: '([^']+)'", line)
    if m:
        part = m.group(1)
    m = re.search(r"slug: '([^']+)'.*status: '(\w+)'", line)
    if m and part:
        f = root / part / f"{m.group(1)}.md"
        if f.exists() and (len(sys.argv) < 2 or any(a in f'{part}/{m.group(1)}' for a in sys.argv[1:])):
            b = re.search(r'<StatusBadge status="(\w+)"', f.read_text())
            status = b.group(1) if b else "complete"
            if status != m.group(2):
                print(f"{part}/{m.group(1)}: {m.group(2)} -> {status}")
            line = re.sub(r"status: '\w+'", f"status: '{status}'", line)
    out.append(line)
ts.write_text("\n".join(out) + "\n")
