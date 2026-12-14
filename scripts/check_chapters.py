"""Lints chapters: frontmatter, title match, em dashes, Vue hazards, internal links, LeetCode links.

Usage: python3 scripts/check_chapters.py [filter ...] [--lc path/to/lc_index.json]
Exits 1 when any issue is found, so it can gate a pull request.
LeetCode links are checked against scripts/lc_index.json, a list of problem numbers, slugs and titles
verified against LeetCode itself ({"slug": {number: slug}, "title": {number: title}}). A wrong slug or
title for a listed problem is an issue. A problem that is not listed yet is only noted, so a new link
never blocks a build; `python3 scripts/update_lc_index.py` verifies and adds the missing ones.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent / "docs"
args = sys.argv[1:]
lc_path = pathlib.Path(__file__).resolve().parent / "lc_index.json"
if "--lc" in args:
    i = args.index("--lc")
    lc_path = pathlib.Path(args[i + 1])
    args = args[:i] + args[i + 2:]
lc, lc_titles, unlisted = None, {}, []
if lc_path.exists():
    _index = json.loads(lc_path.read_text())
    lc = {int(k): v for k, v in _index["slug"].items()}
    lc_titles = {int(k): v for k, v in _index.get("title", {}).items()}

# Accept dsa/, dsa/x, docs/dsa/, ./docs/dsa/x.md and absolute paths to the docs folder alike.
args = [re.sub(r'^.*?(^|/)docs/', '', re.sub(r'^\./', '', a)).removesuffix('.md') for a in args]
titles, part = {}, None
for line in (root / ".vitepress" / "chapters.ts").read_text().splitlines():
    m = re.search(r"dir: '([^']+)'", line)
    if m:
        part = m.group(1)
    m = re.search(r"slug: '([^']+)', title: '([^']+)'", line)
    if m:
        titles[f"{part}/{m.group(1)}"] = m.group(2)

problems, checked = 0, 0
for key, title in titles.items():
    if args and not any(a in key for a in args):
        continue
    checked += 1
    f = root / f"{key}.md"
    if not f.exists():
        print(f"{key}: MISSING FILE"); problems += 1; continue
    text = f.read_text()
    issues = []
    fm = re.match(r"---\n(.*?)\n---\n", text, re.S)
    if not fm:
        issues.append("no frontmatter")
    else:
        t = re.search(r'^title:\s*"?(.*?)"?\s*$', fm.group(1), re.M)
        d = re.search(r'^description:\s*"?(.*?)"?\s*$', fm.group(1), re.M)
        if not t or t.group(1) != title:
            issues.append(f"title mismatch: {t.group(1) if t else None!r}")
        if not d:
            issues.append("no description")
        elif len(d.group(1)) > 170:
            issues.append(f"description {len(d.group(1))} chars")
    prose = re.sub(r"^```.*?^```", "", text, flags=re.S | re.M)
    prose_nocode = re.sub(r"`[^`\n]*`", "", prose)
    if "—" in text:
        issues.append(f"{text.count(chr(0x2014))} em dashes")
    if re.search(r"\bPart \d", prose_nocode):
        issues.append("refers to a part by number")
    for expr in re.findall(r"\$\$.*?\$\$|\$[^$\n]+\$", prose_nocode, re.S):
        if re.search(r"</?[A-Za-z][^<>]*>", expr):
            issues.append(f"HTML-like tag inside math breaks the build: {expr[:50]}")
    reviewed = re.search(r"^reviewed:\s*(.*)$", text.split("\n---", 1)[0], re.M)
    if reviewed and not re.fullmatch(r'"\d{4}-\d{2}-\d{2}"', reviewed.group(1).strip()):
        issues.append('reviewed must be a quoted date, like reviewed: "2026-12-13"')
    if "{{" in prose_nocode:
        issues.append("double curly braces in prose")
    if not re.search(r'StatusBadge status="outline"', text):
        for h in ["## Where this fits", "## Explain it simply", "## Practice questions", "## Further reading"]:
            if h not in text:
                issues.append(f"missing section {h!r}")
        if "::: details" not in text:
            issues.append("no collapsible answers")
    for link in re.findall(r"\]\((\.{1,2}/[^)#\s]*)(?:#[^)]*)?\)", prose):
        target = (f.parent / link).resolve()
        if not (target.with_suffix(".md").exists() or (target / "index.md").exists() or target.exists()):
            issues.append(f"broken link {link}")
    for num, title, slug in re.findall(r"\[(\d+)\. ?([^\]]*)\]\(https://leetcode\.com/problems/([a-z0-9-]+)/?\)", text):
        if lc is not None:
            want = lc.get(int(num))
            if want is None:
                unlisted.append(f"{key}: LC {num} ({slug})")
            elif want != slug:
                issues.append(f"LC {num}: slug {slug!r} should be {want!r}")
            elif lc_titles.get(int(num), title) != title:
                issues.append(f"LC {num}: title {title!r} should be {lc_titles[int(num)]!r}")
    for url in re.findall(r"https://leetcode\.com/problems/[^)\s]*", text):
        if not re.fullmatch(r"https://leetcode\.com/problems/[a-z0-9-]+/", url):
            issues.append(f"bad LeetCode URL format {url}")
    if issues:
        problems += len(issues)
        print(f"{key}:")
        for i in issues:
            print(f"   - {i}")
if args and not checked:
    print(f"no chapter matched {args}"); sys.exit(2)
if unlisted:
    print(f"note: {len(unlisted)} LeetCode link(s) not in scripts/lc_index.json yet (run scripts/update_lc_index.py to verify them):")
    for u in unlisted:
        print(f"   - {u}")
print(f"{checked} chapter(s) checked, {problems} issue(s)")
sys.exit(1 if problems else 0)
