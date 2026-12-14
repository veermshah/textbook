"""Checks every internal link in the built site: the target page must exist, and a #fragment must be an id on it.

Usage: python3 scripts/check_anchors.py            (after `npm run build`; reads dist/textbook)
Exits 1 if any link is broken, so it can gate a pull request.
"""
import html
import pathlib
import posixpath
import re
import sys
from urllib.parse import unquote, urlsplit

BASE = "/textbook/"
root = pathlib.Path(__file__).resolve().parent.parent / "dist" / "textbook"
if len(sys.argv) > 1:
    root = pathlib.Path(sys.argv[1])
if not root.exists():
    sys.exit(f"{root} not found: run `npm run build` first")

ID = re.compile(r'\sid="([^"]*)"')
HREF = re.compile(r'<a\s[^>]*?href="([^"]*)"')
MAIN = re.compile(r"<main.*?</main>", re.S)
pages = {}
for f in sorted(root.rglob("*.html")):
    text = f.read_text()
    key = str(f.relative_to(root))[: -len(".html")]
    pages[key] = text


def ids_of(key, cache={}):
    if key not in cache:
        cache[key] = {html.unescape(i) for i in ID.findall(pages[key])}
    return cache[key]


problems = 0
links = 0
for key, text in pages.items():
    main = MAIN.search(text)
    for href in HREF.findall(main.group(0) if main else text):
        href = html.unescape(href)
        parts = urlsplit(href)
        if parts.scheme or parts.netloc or href.startswith("mailto:"):
            continue
        path, frag = parts.path, unquote(parts.fragment)
        if not path:
            rel = key
        elif path.startswith(BASE):
            rel = path[len(BASE):]
        elif path.startswith("/"):
            continue
        else:
            rel = posixpath.normpath(posixpath.join(posixpath.dirname(key), path))
        if re.search(r"\.(?!html$)\w+$", rel):  # a file such as llms.txt or feed.xml
            if not (root / rel).exists():
                print(f"{key}: missing file {href}"); problems += 1
            continue
        target = rel.removesuffix(".html").rstrip("/") or "index"
        if target == ".":
            target = "index"
        links += 1
        if target not in pages:
            print(f"{key}: missing page {href}"); problems += 1
        elif frag and frag not in ids_of(target):
            print(f"{key}: no #{frag} on {target}"); problems += 1
print(f"{len(pages)} pages, {links} internal links checked, {problems} broken")
sys.exit(1 if problems else 0)
