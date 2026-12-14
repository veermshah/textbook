// Builds one PDF and one EPUB per part of the book, from the already-built site in dist/.
//
//   npm run build
//   npm i --no-save playwright && npx playwright install chromium     (once)
//   node scripts/build_offline.mjs [part-id ...]                      (pandoc is needed for the EPUBs)
//
// Output goes to offline/. The "Offline copies" workflow runs this on every push to main and
// attaches the files to the "offline" release, which the Downloads page links to.
// The script reads the built HTML in a real browser, so the PDFs match the site exactly:
// same fonts, same math, same diagrams.
import { createServer } from 'node:http'
import { createRequire } from 'node:module'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('..', import.meta.url))
const dist = join(root, 'dist')
const out = join(root, 'offline')
const SITE = 'https://www.veermickey.com/textbook/'
const BOOK = "Veer's Field Guide to CS, ML and AI"
if (!existsSync(join(dist, 'textbook', 'index.html'))) throw new Error('dist/textbook not found: run `npm run build` first')

// chapters.ts is TypeScript; read the few fields needed with the same patterns scripts/check_chapters.py uses.
function readParts() {
  const parts = []
  for (const line of readFileSync(join(root, 'docs/.vitepress/chapters.ts'), 'utf8').split('\n')) {
    const dir = line.match(/^\s*dir: '([^']+)'(?:, id: '([^']+)')?, title: '((?:[^'\\]|\\.)*)'/)
    if (dir) parts.push({ dir: dir[1], id: dir[2] ?? dir[1], title: dir[3].replace(/\\'/g, "'"), chapters: [] })
    const ch = line.match(/slug: '([^']+)', title: '((?:[^'\\]|\\.)*)', status: '(\w+)'/)
    if (ch && parts.length && ch[3] !== 'outline') parts.at(-1).chapters.push({ slug: ch[1], title: ch[2].replace(/\\'/g, "'") })
  }
  return parts
}

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.json': 'application/json' }
const server = createServer((req, res) => {
  let path = join(dist, decodeURIComponent(new URL(req.url, 'http://x').pathname))
  if (existsSync(path) && statSync(path).isDirectory()) path = join(path, 'index.html')
  if (!existsSync(path) && existsSync(path + '.html')) path += '.html'
  if (!existsSync(path)) { res.writeHead(404).end(); return }
  res.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' }).end(readFileSync(path))
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const origin = `http://127.0.0.1:${server.address().port}`

const require = createRequire(import.meta.url)
let chromium
try { ({ chromium } = require('playwright')) } catch { throw new Error('playwright is not installed: npm i --no-save playwright && npx playwright install chromium') }
let hasPandoc = true
try { execFileSync('pandoc', ['--version'], { stdio: 'ignore' }) } catch { hasPandoc = false; console.warn('pandoc not found: skipping EPUB files') }

const PRINT_CSS = `
  :root { --vp-layout-max-width: none; }
  body { margin: 0; background: #fff; }
  .vp-doc { max-width: none; padding: 0; font-size: 11.5pt; }
  .offline-title { margin: 30vh 0 0; text-align: center; font-family: var(--book-font-sans); page-break-after: always; }
  .offline-title h1 { font-size: 30pt; border: 0; } .offline-title p { color: #555; }
  .offline-chapter { page-break-before: always; }
  .offline-chapter:first-of-type { page-break-before: auto; }
  h2, h3, h4 { page-break-after: avoid; } figure, pre, table, .katex-display { page-break-inside: avoid; }
  .vp-doc div[class*='language-'] { margin: 12px 0; border: 1px solid #ddd; background: #fafafa; }
  .vp-doc div[class*='language-'] pre { white-space: pre-wrap; overflow-wrap: anywhere; overflow: visible; }
  .vp-doc div[class*='language-'] code { font-size: 9pt; white-space: pre-wrap; }
  .vp-doc .katex-display { overflow: visible; } .vp-doc table { display: table; width: 100%; font-size: 10pt; }
  a { color: inherit; text-decoration: none; } .vp-doc a[href^='http'] { color: #1f5f8b; }
`

// Runs in the page: returns the chapter body cleaned of interactive bits, with links made absolute.
function extract({ site, forEpub }) {
  const doc = document.querySelector('.vp-doc > div') ?? document.querySelector('.vp-doc')
  const node = doc.cloneNode(true)
  node.querySelectorAll('button, .header-anchor, span.lang, .chapter-meta, .chapter-next, .pq-marks, .pq-summary, .run-output, .progress-toggle, script, style').forEach((el) => el.remove())
  node.querySelectorAll('details').forEach((d) => d.setAttribute('open', ''))
  node.querySelectorAll('a[href]').forEach((a) => {
    const href = a.getAttribute('href')
    if (href.startsWith('#')) return
    const url = new URL(href, location.href)
    if (url.origin === location.origin) a.setAttribute('href', site + url.pathname.replace(/^\/textbook\//, '').replace(/\.html$/, '') + url.hash)
  })
  node.querySelectorAll('[id]').forEach((el) => el.removeAttribute('id'))
  if (forEpub) {
    // E-readers handle MathML far better than KaTeX's positioned spans, and plain <pre> better than highlighted spans.
    node.querySelectorAll('.katex').forEach((k) => {
      const math = k.querySelector('math')
      if (!math) return
      math.querySelectorAll('annotation').forEach((a) => a.remove())
      const display = k.parentElement?.classList.contains('katex-display')
      if (display) { math.setAttribute('display', 'block'); k.parentElement.replaceWith(math) } else k.replaceWith(math)
    })
    node.querySelectorAll("div[class*='language-']").forEach((d) => {
      const pre = document.createElement('pre')
      const code = document.createElement('code')
      code.textContent = d.querySelector('pre code')?.textContent ?? ''
      pre.appendChild(code)
      d.replaceWith(pre)
    })
    node.querySelectorAll('figure svg').forEach((svg, i) => { const img = document.createElement('img'); img.setAttribute('src', `__FIG_${i}__`); img.setAttribute('alt', svg.getAttribute('aria-label') ?? 'diagram'); svg.replaceWith(img) })
    node.querySelectorAll('[class], [style], [tabindex], [aria-hidden]').forEach((el) => { el.removeAttribute('class'); el.removeAttribute('style'); el.removeAttribute('tabindex'); el.removeAttribute('aria-hidden') })
  }
  return node.innerHTML
}

const only = process.argv.slice(2)
const parts = readParts().filter((p) => p.chapters.length && (!only.length || only.includes(p.id)))
mkdirSync(out, { recursive: true })
const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 820, height: 1100 }, colorScheme: 'light', deviceScaleFactor: 2 })
const page = await context.newPage()
const date = new Date().toISOString().slice(0, 10)

try {
  for (const part of parts) {
    const pdfChapters = []
    const epubChapters = []
    const work = join(out, `.work-${part.id}`)
    mkdirSync(work, { recursive: true })
    let css = ''
    for (const ch of part.chapters) {
      await page.goto(`${origin}/textbook/${part.dir}/${ch.slug}.html`, { waitUntil: 'networkidle' })
      await page.waitForSelector('.vp-doc h1')
      css ||= await page.evaluate(() => [...document.querySelectorAll('link[rel~="stylesheet"]')].map((l) => `<link rel="stylesheet" href="${l.href}">`).join('\n'))
      pdfChapters.push(await page.evaluate(extract, { site: SITE, forEpub: false }))
      let html = await page.evaluate(extract, { site: SITE, forEpub: true })
      if (hasPandoc) {
        const figs = page.locator('.vp-doc figure svg')
        for (let i = 0; i < (await figs.count()); i++) {
          const name = `${ch.slug}-${i}.png`
          await figs.nth(i).screenshot({ path: join(work, name) })
          html = html.replace(`__FIG_${i}__`, name)
        }
      }
      epubChapters.push(html)
    }
    const title = `${part.title}`
    const cover = `<div class="offline-title"><h1>${title}</h1><p>From ${BOOK}<br>by Veer Mickey Shah<br>${SITE}<br>Built ${date}</p></div>`
    await page.goto(`${origin}/textbook/`, { waitUntil: 'domcontentloaded' })
    await page.setContent(`<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="${origin}/textbook/">${css}<style>${PRINT_CSS}</style><title>${title}</title></head><body><div class="vp-doc">${cover}${pdfChapters.map((c) => `<section class="offline-chapter">${c}</section>`).join('\n')}</div></body></html>`, { waitUntil: 'networkidle' })
    await page.evaluate(() => document.fonts.ready)
    await page.pdf({
      path: join(out, `${part.id}.pdf`), format: 'A4', printBackground: true,
      margin: { top: '18mm', bottom: '18mm', left: '17mm', right: '17mm' },
      displayHeaderFooter: true,
      headerTemplate: '<span></span>',
      footerTemplate: `<div style="width:100%;font-size:8px;color:#777;text-align:center;font-family:sans-serif">${title.replace(/</g, '&lt;')} · <span class="pageNumber"></span> / <span class="totalPages"></span></div>`,
    })
    console.log(`  ${part.id}.pdf  ${(statSync(join(out, `${part.id}.pdf`)).size / 1e6).toFixed(1)} MB, ${part.chapters.length} chapters`)
    if (hasPandoc) {
      const src = join(work, 'part.html')
      writeFileSync(src, `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${title}</title></head><body>${epubChapters.join('\n')}</body></html>`)
      writeFileSync(join(work, 'epub.css'), 'body{line-height:1.5} pre{white-space:pre-wrap;font-size:.8em;background:#f5f5f5;padding:.6em} code{font-size:.9em} img{max-width:100%} table{border-collapse:collapse;font-size:.9em} td,th{border:1px solid #ccc;padding:.3em .5em} figcaption{font-size:.9em;color:#555;text-align:center}')
      execFileSync('pandoc', [src, '-f', 'html', '-t', 'epub3', '--mathml', '--toc', '--toc-depth=2', '--split-level=1', '--css', join(work, 'epub.css'),
        '--resource-path', work, '--metadata', `title=${title}`, '--metadata', 'author=Veer Mickey Shah', '--metadata', 'lang=en-US', '--metadata', `date=${date}`,
        '-o', join(out, `${part.id}.epub`)], { stdio: ['ignore', 'ignore', 'inherit'] })
      console.log(`  ${part.id}.epub ${(statSync(join(out, `${part.id}.epub`)).size / 1e6).toFixed(1)} MB`)
    }
    rmSync(work, { recursive: true, force: true })
  }
} finally {
  await browser.close()
  server.close()
}
