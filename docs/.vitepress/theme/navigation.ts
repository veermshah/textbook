// Click handling while a page is still loading.
//
// VitePress changes the address bar as soon as a link is clicked and only then downloads the new
// page's chunk. Until that download finishes the old page stays on screen, but location.pathname
// already names the new one. A second click on the same link (a double click, or a tap again
// because nothing seemed to happen) then looks to the router like a link to the current page, and
// the router scrolls the old page to the top instead. On a slow phone connection that could last
// several seconds, which read as "the link took me to the top of the page instead of navigating".
//
// The fix: while a navigation is pending, a click on a link to that same pending page is swallowed
// (the navigation is already under way). The guard must run before the router's own click listener,
// which VitePress adds to window in the capture phase when the app is created. This module is
// imported by the theme, and the theme module is evaluated before the app is created, so adding our
// listener here, at import time, puts it first.
//
// It also sets data-navigating on <html> while a page loads, which shows a thin progress bar
// (see progress.css), so a slow load no longer looks like an ignored click.
import type { Router } from 'vitepress'

let pending: string | null = null
let barTimer: ReturnType<typeof setTimeout> | undefined

const pathOf = (href: string) => {
  try { return new URL(href, 'http://a.invalid').pathname } catch { return href }
}

function setNavigating(on: boolean) {
  const root = document.documentElement
  if (barTimer) { clearTimeout(barTimer); barTimer = undefined }
  if (on) {
    // Only show the bar when a load is noticeably slow, so fast navigations do not flash.
    barTimer = setTimeout(() => root.setAttribute('data-navigating', ''), 150)
  } else {
    root.removeAttribute('data-navigating')
  }
}

/** True when this click is on a link to the page that is already loading. Exported for tests. */
export function isClickOnPendingPage(e: MouseEvent): boolean {
  if (!pending || e.defaultPrevented || e.button !== 0 || e.ctrlKey || e.shiftKey || e.altKey || e.metaKey) return false
  const target = e.target
  if (!(target instanceof Element)) return false
  const link = target.closest('a')
  if (!link || link.hasAttribute('target') || link.hasAttribute('download')) return false
  const href = link.getAttribute('href')
  if (href == null) return false
  let url: URL
  try { url = new URL(href, link.baseURI) } catch { return false }
  if (url.origin !== location.origin) return false
  return url.pathname.replace(/\.html$/, '') === pending && url.search === location.search
}

if (typeof window !== 'undefined') {
  window.addEventListener('click', (e) => {
    if (isClickOnPendingPage(e)) e.preventDefault()
  }, { capture: true })
}

/** Track the page being loaded through the router's hooks. Call once from enhanceApp. */
export function trackNavigation(router: Router) {
  if (typeof window === 'undefined') return
  const beforeLoad = router.onBeforePageLoad
  const afterChange = router.onAfterRouteChange ?? router.onAfterRouteChanged
  router.onBeforePageLoad = async (href) => {
    const result = await beforeLoad?.(href)
    if (result === false) return false
    pending = pathOf(href).replace(/\.html$/, '')
    setNavigating(true)
  }
  // Runs after every load (also after a superseded or failed one), so only the latest clears.
  router.onAfterRouteChange = async (href) => {
    if (pending === pathOf(href).replace(/\.html$/, '')) {
      pending = null
      setNavigating(false)
    }
    await afterChange?.(href)
  }
}
