"""Lints chapters: frontmatter, title match, em dashes, Vue hazards, internal links, LeetCode links.

Usage: python3 scripts/check_chapters.py [filter ...] [--lc path/to/lc_index.json]
The optional LeetCode index is JSON {"slug": {number: slug}}; without it, LeetCode links are only format-checked.
"""
import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parent.parent / "docs"
args = sys.argv[1:]
lc = None
if "--lc" in args:
    i = args.index("--lc")
    lc = {int(k): v for k, v in json.load(open(args[i + 1]))["slug"].items()}
    args = args[:i] + args[i + 2:]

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
    for num, slug in re.findall(r"\[(\d+)\.[^\]]*\]\(https://leetcode\.com/problems/([a-z0-9-]+)/?\)", text):
        if lc is not None:
            want = lc.get(int(num))
            if want is None:
                issues.append(f"LC {num} ({slug}) not in index: verify by hand")
            elif want != slug:
                issues.append(f"LC {num}: slug {slug!r} should be {want!r}")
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
print(f"{checked} chapter(s) checked, {problems} issue(s)")

