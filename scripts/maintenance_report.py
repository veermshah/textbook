"""Weekly upkeep report: dead external links, chapters overdue for review, and LeetCode links that no longer match.

Usage: python3 scripts/maintenance_report.py [--out report.md] [--limit N]
Prints a Markdown report and exits 0. When run in GitHub Actions it also writes `findings=<count>`
to $GITHUB_OUTPUT; the Maintenance workflow turns a non-empty report into an issue.

A link is reported only when the site clearly says the page is gone (404 or 410) or the host does
not exist. Sites that refuse automated requests (403, 429), time out or return a server error are
counted as "could not verify" and never reported, so the report stays worth reading.
"""
import concurrent.futures
import datetime
import os
import pathlib
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

root = pathlib.Path(__file__).resolve().parent.parent
docs = root / "docs"
FENCE = re.compile(r"^```.*?^```[ \t]*$", re.S | re.M)
URL = re.compile(r"\]\((https?://[^)\s]+)\)|<(https?://[^>\s]+)>")
STALE_AFTER_DAYS = 365
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; textbook-link-check; +https://www.veermickey.com/textbook/)", "Accept": "*/*"}


def external_links():
    """URL -> sorted list of chapter files that use it. LeetCode links have their own, stricter check."""
    out = {}
    for f in sorted(docs.rglob("*.md")):
        if "node_modules" in f.parts:
            continue
        for a, b in URL.findall(FENCE.sub("", f.read_text())):
            url = (a or b).rstrip(".,;")
            if "leetcode.com/problems/" in url:
                continue
            out.setdefault(url, set()).add(str(f.relative_to(docs)))
    return {u: sorted(v) for u, v in out.items()}


def probe(url, timeout=20):
    """Returns ("ok" | "dead" | "unknown", detail)."""
    last = "no response"
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url.split("#")[0], headers=HEADERS, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return "ok", str(r.status)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (404, 410) and method == "GET":
                return "dead", last
            # Many servers answer HEAD with 403, 404 or 405 for pages that exist: always confirm with GET.
        except urllib.error.URLError as e:
            last = str(e.reason)
            if isinstance(e.reason, socket.gaierror) and method == "GET":
                time.sleep(3)  # a name that fails to resolve twice, seconds apart, is gone rather than flaky
                try:
                    socket.getaddrinfo(urllib.parse.urlsplit(url).hostname, 443)
                except socket.gaierror:
                    return "dead", "host not found"
        except Exception as e:  # timeouts, TLS errors, malformed responses
            last = type(e).__name__
    return "unknown", last


def stale_chapters(today):
    out = []
    for f in sorted(docs.rglob("*.md")):
        head = f.read_text().split("\n---", 1)[0]
        m = re.search(r'^reviewed:\s*"?(\d{4}-\d{2}-\d{2})"?\s*$', head, re.M)
        if m and (today - datetime.date.fromisoformat(m.group(1))).days > STALE_AFTER_DAYS:
            out.append((m.group(1), str(f.relative_to(docs))))
    return sorted(out)


def leetcode_mismatches():
    sys.path.insert(0, str(root / "scripts"))
    try:
        import update_lc_index as lc
        truth = lc.fetch()
    except Exception as e:
        return None, f"could not reach LeetCode ({type(e).__name__})"
    out = []
    for num, uses in sorted(lc.linked().items()):
        want = truth.get(num)
        for slug, title, where in uses:
            if want is None:
                out.append(f"`{where}`: problem {num} no longer exists")
            elif (slug, title) != want:
                out.append(f"`{where}`: [{num}. {title}]({slug}) should be [{num}. {want[1]}]({want[0]})")
    return out, f"{sum(len(u) for u in lc.linked().values())} links checked"


def main():
    args = sys.argv[1:]
    out_path = args[args.index("--out") + 1] if "--out" in args else None
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    today = datetime.date.today()

    links = external_links()
    urls = sorted(links)[:limit]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = dict(zip(urls, pool.map(probe, urls)))
    dead = [(u, d) for u, (s, d) in results.items() if s == "dead"]
    unknown = sum(1 for s, _ in results.values() if s == "unknown")
    stale = stale_chapters(today)
    lc_bad, lc_note = leetcode_mismatches()

    lines = [f"Generated {today.isoformat()} by the Maintenance workflow (`scripts/maintenance_report.py`).", ""]
    lines += [f"## Dead links ({len(dead)})", ""]
    if dead:
        lines += ["These pages answered 404 or 410, or their host no longer exists. Replace or remove each link.", ""]
        for url, why in dead:
            lines.append(f"- {url} ({why})")
            lines += [f"  - `docs/{f}`" for f in links[url]]
    else:
        lines.append("None.")
    lines += ["", f"{len(urls)} external links checked; {unknown} could not be verified (the site refused the request, timed out or returned a server error) and are not listed.", ""]
    lines += [f"## Chapters due for review ({len(stale)})", ""]
    if stale:
        lines += [f"These chapters cover fast-moving subjects and were last reviewed more than {STALE_AFTER_DAYS} days ago. Reread each against current sources, fix what has changed, then update `reviewed:` in its frontmatter.", ""]
        lines += [f"- `docs/{f}` (reviewed {day})" for day, f in stale]
    else:
        lines.append("None.")
    lines += ["", f"## LeetCode links ({len(lc_bad) if lc_bad is not None else 'not checked'})", ""]
    lines += ([f"- {x}" for x in lc_bad] if lc_bad else ["None." if lc_bad is not None else "Skipped this week."])
    lines += ["", lc_note, ""]
    report = "\n".join(lines)
    findings = len(dead) + len(stale) + len(lc_bad or [])
    if out_path:
        pathlib.Path(out_path).write_text(report)
    else:
        print(report)
    print(f"findings: {findings} (dead links {len(dead)}, stale chapters {len(stale)}, LeetCode {len(lc_bad or [])})", file=sys.stderr)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"findings={findings}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
