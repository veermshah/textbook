"""Browser check for page navigation and reading progress.

Run against a built site:
    npm run build && npm run preview          (serves http://localhost:4173/textbook/)
    python3 scripts/check_navigation.py [http://localhost:4173]

Needs Playwright for Python with Chromium. Exits 1 if any check fails.

The main check is the bug where a second click on a link, while its page was still downloading,
scrolled the old page to the top instead of doing nothing (see docs/.vitepress/theme/navigation.ts).
Every request is delayed by 1.5 s so the download is reliably still running when we click again.
"""
import sys
from playwright.sync_api import sync_playwright

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://localhost:4173').rstrip('/') + '/textbook'
SLOW = dict(offline=False, latency=1500, downloadThroughput=400 * 1024, uploadThroughput=200 * 1024)
failures = []


def check(cond, msg):
    print(('ok   ' if cond else 'FAIL ') + msg)
    if not cond:
        failures.append(msg)


def h1(pg):
    return pg.evaluate("(document.querySelector('.vp-doc h1')?.textContent || '').replace(/\\u200b/g, '').trim()")


def slow_page(b, path, width=1280):
    ctx = b.new_context(viewport={'width': width, 'height': 800})
    pg = ctx.new_page()
    pg.goto(f'{BASE}/{path}?notrack=1', wait_until='networkidle')
    # VitePress prefetches chunks of links in view; block that so clicks really have to download.
    pg.route('**/assets/**', lambda route, req: route.abort() if req.resource_type == 'other' else route.continue_())
    cdp = ctx.new_cdp_session(pg)
    cdp.send('Network.enable')
    cdp.send('Network.emulateNetworkConditions', SLOW)
    return ctx, pg


def repeat_click(b, name, start, selector, how, width=1280, scroll=2000):
    ctx, pg = slow_page(b, start, width)
    old = h1(pg)
    link = pg.locator(selector).first
    target = link.get_attribute('href')
    if scroll:
        pg.evaluate(f'window.scrollTo(0, {scroll})')
    else:
        link.scroll_into_view_if_needed()
    pg.wait_for_timeout(200)
    y0 = pg.evaluate('scrollY')
    how(link, pg)
    pg.wait_for_timeout(500)
    check(h1(pg) == old and pg.evaluate('scrollY') == y0,
          f'{name}: old page stays where it was while the new page loads (scrollY {y0} -> {pg.evaluate("scrollY")})')
    check(pg.evaluate("document.documentElement.hasAttribute('data-navigating')"), f'{name}: loading bar shows')
    pg.wait_for_function(f"(document.querySelector('.vp-doc h1')?.textContent || '').trim() && location.pathname === '{target}' && !document.querySelector('.vp-doc h1').textContent.includes({old!r})", timeout=20000)
    pg.wait_for_timeout(300)
    check(pg.evaluate('scrollY') == 0, f'{name}: new page opens at the top')
    check(not pg.evaluate("document.documentElement.hasAttribute('data-navigating')"), f'{name}: loading bar cleared')
    ctx.close()


def dbl(link, pg):
    link.dblclick()


def twice(link, pg):
    link.click()
    pg.wait_for_timeout(400)
    link.click()


with sync_playwright() as p:
    b = p.chromium.launch()

    # 1. Second click on a link whose page is still loading.
    side = '.VPSidebar a[href$="/dsa/big-o"]'
    repeat_click(b, 'sidebar double click', 'dsa/heaps', side, dbl)
    repeat_click(b, 'sidebar click twice', 'dsa/heaps', side, twice)
    repeat_click(b, 'next-chapter link twice', 'dsa/heaps', '.pager-link.next', twice, scroll=None)
    repeat_click(b, 'home contents link twice', '', '.book-toc a[href$="/math/probability"]', twice, scroll=None)

    # 2. Ordinary navigation still works (no throttling).
    ctx = b.new_context(viewport={'width': 1280, 'height': 800})
    pg = ctx.new_page()
    pg.goto(f'{BASE}/dsa/heaps?notrack=1', wait_until='networkidle')
    pg.evaluate('window.scrollTo(0, 3000)')
    pg.locator('.VPSidebar a[href$="/dsa/heaps"]').first.click()
    try:  # the scroll back to the top is animated, so wait for it to finish instead of a fixed delay
        pg.wait_for_function('scrollY === 0', timeout=3000)
    except Exception:
        pass
    check(pg.evaluate('scrollY') == 0, 'link to the page you are on still scrolls to the top')
    anchor = pg.locator('.VPDocAsideOutline a.outline-link').nth(2)
    hash_ = anchor.get_attribute('href')
    anchor.click()
    pg.wait_for_timeout(600)
    check(pg.evaluate('location.hash') == hash_ and pg.evaluate('scrollY') > 300, f'outline link scrolls to {hash_}')
    pg.locator('.pager-link.next').click()
    pg.wait_for_url('**/dsa/**', timeout=10000)
    pg.wait_for_timeout(500)
    check(not pg.url.endswith('/dsa/heaps' + hash_) and 'heaps' not in pg.url, f'next-chapter link navigates ({pg.url})')
    pg.go_back()
    pg.wait_for_timeout(800)
    check(pg.url.endswith('/dsa/heaps' + hash_) and 'Heap' in h1(pg), 'back button returns to the chapter')

    # 3. Reading progress.
    pg.locator('.progress-button:not(.explain)').click()
    check(pg.locator('.progress-button:not(.explain)').get_attribute('aria-pressed') == 'true', 'Mark as done toggles on')
    pg.wait_for_timeout(300)
    check(pg.locator('.VPSidebar a[href$="/dsa/heaps"][data-done]').count() == 1, 'sidebar shows the check for a done chapter')
    pg.locator('.VPNav a[href="/textbook/"]').first.click()
    pg.wait_for_timeout(1000)
    cont = pg.locator('.continue-reading a')
    check(cont.count() == 1 and 'Heaps' in cont.inner_text(), 'home page offers Continue for the last chapter')
    if cont.count():
        cont.click()
        pg.wait_for_timeout(1000)
        check('/dsa/heaps' in pg.url, 'Continue opens the chapter')
    pg.locator('.progress-button:not(.explain)').click()
    check(pg.locator('.progress-button:not(.explain)').get_attribute('aria-pressed') == 'false', 'Mark as done toggles off')
    ctx.close()
    b.close()

print(f'\n{len(failures)} failed')
sys.exit(1 if failures else 0)
