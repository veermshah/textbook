// Small reader conveniences added to rendered chapter pages in the browser:
//   run and edit buttons on Python samples (Pyodide, loaded only when first used)
//   "got it / missed" marks on practice questions, plus a flashcard download
//   copy-link on heading anchors and copy-LaTeX on display formulas
//   hover previews for links to other chapters
// Everything is appended inside existing elements and never moves them, so Vue's static content stays intact.
import { withBase } from 'vitepress'
import { initPractice, getMark, toggleMark, counts, practice } from './practice'
import { watch } from 'vue'

const PYODIDE_VERSION = '314.0.8'
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`

// ---------- toast ----------
let toastTimer: ReturnType<typeof setTimeout> | undefined
function toast(message: string) {
  let el = document.querySelector<HTMLElement>('.book-toast')
  if (!el) {
    el = document.createElement('div')
    el.className = 'book-toast'
    el.setAttribute('role', 'status')
    document.body.appendChild(el)
  }
  el.textContent = message
  el.classList.add('show')
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => el!.classList.remove('show'), 1600)
}

async function copy(text: string, done: string) {
  try {
    await navigator.clipboard.writeText(text)
    toast(done)
  } catch {
    toast('Copying is blocked in this browser')
  }
}

// ---------- running Python ----------
const WORKER_SOURCE = `
import { loadPyodide } from '${PYODIDE_URL}pyodide.mjs'
let ready
self.onmessage = async (e) => {
  const { id, setup, code, tests } = e.data
  const out = []
  try {
    ready = ready || loadPyodide({ indexURL: '${PYODIDE_URL}' })
    const py = await ready
    self.postMessage({ id, stage: 'running' })
    await py.loadPackagesFromImports(setup + '\\n' + code)
    const ns = py.toPy({ __name__: 'chapter' })
    const quiet = { batched: () => {} }
    const loud = { batched: (s) => out.push(s) }
    py.setStdout(quiet); py.setStderr(quiet)
    if (setup.trim()) await py.runPythonAsync(setup, { globals: ns })
    py.setStdout(loud); py.setStderr(loud)
    await py.runPythonAsync(code, { globals: ns })
    for (const t of tests) {
      await py.runPythonAsync(t + '()', { globals: ns })
      out.push(t + ' passed')
    }
    ns.destroy()
    self.postMessage({ id, ok: true, out: out.join('\\n') })
  } catch (err) {
    self.postMessage({ id, ok: false, out: out.join('\\n'), error: String((err && err.message) || err) })
  }
}
`
let worker: Worker | undefined
let runId = 0
const pending = new Map<number, (m: any) => void>()

function getWorker() {
  if (worker) return worker
  const url = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: 'text/javascript' }))
  worker = new Worker(url, { type: 'module' })
  worker.onmessage = (e) => pending.get(e.data.id)?.(e.data)
  worker.onerror = () => { for (const f of pending.values()) f({ ok: false, out: '', error: 'Could not load the Python runtime. Check your connection and try again.' }) }
  return worker
}
function stopWorker() {
  worker?.terminate()
  worker = undefined
  for (const f of pending.values()) f({ ok: false, out: '', error: 'Stopped.' })
}

const originalCode = (block: Element) => (block.querySelector('pre code')?.textContent ?? '').replace(/\n$/, '')
/** The code a block will run: the reader's edited version if they opened the editor, else the sample as written. */
const codeOf = (block: Element) => block.querySelector<HTMLTextAreaElement>('textarea.run-editor')?.value ?? originalCode(block)

/** Swap the highlighted sample for a plain editable copy, or put the original back. */
function toggleEditor(block: HTMLElement, button: HTMLButtonElement) {
  const existing = block.querySelector<HTMLTextAreaElement>('textarea.run-editor')
  if (existing) {
    existing.remove()
    block.classList.remove('editing')
    button.textContent = 'Edit'
    button.title = 'Change this sample and run your version'
    return
  }
  const area = document.createElement('textarea')
  area.className = 'run-editor'
  area.value = originalCode(block)
  area.spellcheck = false
  area.setAttribute('autocapitalize', 'off')
  area.setAttribute('autocomplete', 'off')
  area.setAttribute('aria-label', 'Editable copy of this Python sample')
  const fit = () => { area.style.height = 'auto'; area.style.height = area.scrollHeight + 2 + 'px' }
  area.addEventListener('input', fit)
  area.addEventListener('keydown', (e) => {
    if (e.key !== 'Tab' || e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return
    e.preventDefault()
    const { selectionStart: a, selectionEnd: b } = area
    area.value = area.value.slice(0, a) + '    ' + area.value.slice(b)
    area.selectionStart = area.selectionEnd = a + 4
  })
  block.insertBefore(area, block.querySelector('.run-output'))
  block.classList.add('editing')
  button.textContent = 'Reset'
  button.title = 'Discard your changes and show the original sample'
  fit()
  area.focus()
}
/** The last line of a Python traceback is the useful one; keep a few lines of context above it. */
const shortError = (e: string) => e.trim().split('\n').slice(-6).join('\n')

function addRunButtons(doc: Element) {
  const blocks = Array.from(doc.querySelectorAll<HTMLElement>('div.language-python'))
  blocks.forEach((block, index) => {
    if (block.querySelector('.run-python')) return
    const button = document.createElement('button')
    button.type = 'button'
    button.className = 'run-python'
    button.textContent = 'Run'
    button.title = 'Run this sample in your browser. Earlier samples on the page run first, without output.'
    block.appendChild(button)
    const edit = document.createElement('button')
    edit.type = 'button'
    edit.className = 'edit-python'
    edit.textContent = 'Edit'
    edit.title = 'Change this sample and run your version'
    edit.addEventListener('click', () => toggleEditor(block, edit))
    block.appendChild(edit)
    let running = false
    button.addEventListener('click', async () => {
      if (running) { stopWorker(); return }
      running = true
      let output = block.querySelector<HTMLElement>('.run-output')
      if (!output) {
        output = document.createElement('pre')
        output.className = 'run-output'
        output.setAttribute('aria-live', 'polite')
        block.appendChild(output)
      }
      output.classList.remove('error')
      output.textContent = 'Loading Python (first run only, a few seconds)...'
      button.textContent = 'Stop'
      const code = codeOf(block)
      const setup = blocks.slice(0, index).map(codeOf).join('\n\n')
      const tests = Array.from(code.matchAll(/^def (test_\w+)\(\s*\)\s*(?:->[^:]+)?:/gm)).map((m) => m[1])
      const id = ++runId
      const result = await new Promise<any>((resolve) => {
        pending.set(id, (m) => { if (m.stage) output!.textContent = 'Running...'; else resolve(m) })
        try { getWorker().postMessage({ id, setup, code, tests }) } catch { resolve({ ok: false, out: '', error: 'This browser cannot run Python here.' }) }
      })
      pending.delete(id)
      running = false
      button.textContent = 'Run'
      if (result.ok) output.textContent = result.out || 'Ran with no output. Every assert passed.'
      else {
        output.classList.add('error')
        output.textContent = (result.out ? result.out + '\n' : '') + shortError(result.error)
      }
    })
  })
}

// ---------- practice questions ----------
function questionItems(doc: Element): HTMLLIElement[] {
  const h2 = doc.querySelector('h2#practice-questions')
  if (!h2) return []
  const items: HTMLLIElement[] = []
  for (let el = h2.nextElementSibling; el && el.tagName !== 'H2' && !el.matches('details'); el = el.nextElementSibling) {
    if (el.tagName !== 'OL') continue
    const start = Number(el.getAttribute('start') || 1)
    Array.from(el.children).forEach((li, i) => { (li as HTMLElement).dataset.q = String(start + i); items.push(li as HTMLLIElement) })
  }
  return items
}

function addPracticeMarks(doc: Element, path: string) {
  const items = questionItems(doc)
  if (!items.length) return
  for (const li of items) {
    if (li.querySelector('.pq-marks')) continue
    const n = Number(li.dataset.q)
    const box = document.createElement('span')
    box.className = 'pq-marks'
    for (const [mark, label] of [['r', 'Got it'], ['w', 'Missed']] as const) {
      const b = document.createElement('button')
      b.type = 'button'
      b.dataset.mark = mark
      b.textContent = label
      b.addEventListener('click', () => toggleMark(path, n, mark))
      box.appendChild(b)
    }
    li.appendChild(box)
  }
  const details = doc.querySelector('h2#practice-questions ~ details')
  const last = items[items.length - 1].parentElement!
  let summary = doc.querySelector<HTMLElement>('.pq-summary')
  if (!summary) {
    summary = document.createElement('p')
    summary.className = 'pq-summary'
    ;(details ?? last).insertAdjacentElement(details ? 'beforebegin' : 'afterend', summary)
  }
  const paint = () => {
    for (const li of items) {
      const mark = getMark(path, Number(li.dataset.q))
      li.querySelectorAll<HTMLButtonElement>('.pq-marks button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.mark === mark)))
    }
    const c = counts(path)
    const tally = c.right + c.missed ? `${c.right} right, ${c.missed} missed. ` : 'Try each question, open the answers, then mark how you did. '
    summary!.innerHTML = ''
    summary!.append(tally)
    if (c.right + c.missed) {
      const a = document.createElement('a')
      a.href = withBase('/review')
      a.textContent = 'They will come back in your daily review'
      summary!.append(a, ' · ')
    }
    const cards = document.createElement('a')
    cards.href = withBase(`/flashcards/${path}.tsv`)
    cards.setAttribute('download', `${path.replace('/', '-')}-flashcards.tsv`)
    cards.textContent = 'Download these as flashcards'
    summary!.append(cards)
  }
  paint()
  stopPracticeWatch?.()
  stopPracticeWatch = watch(() => practice.marks, paint)
}
let stopPracticeWatch: (() => void) | undefined

// ---------- copy LaTeX ----------
function addFormulaCopy(doc: Element) {
  doc.querySelectorAll<HTMLElement>('.katex-display').forEach((el) => {
    if (el.querySelector('.copy-tex')) return
    const tex = el.querySelector('annotation[encoding="application/x-tex"]')?.textContent
    if (!tex) return
    const b = document.createElement('button')
    b.type = 'button'
    b.className = 'copy-tex'
    b.textContent = 'TeX'
    b.title = 'Copy this formula as LaTeX'
    b.setAttribute('aria-label', 'Copy this formula as LaTeX')
    b.addEventListener('click', () => copy(tex.trim(), 'LaTeX copied'))
    el.appendChild(b)
  })
}

// ---------- link previews ----------
let previews: Record<string, [string, string, Record<string, string>]> | undefined
let card: HTMLElement | undefined
let hoverTimer: ReturnType<typeof setTimeout> | undefined
function hideCard() {
  clearTimeout(hoverTimer)
  card?.classList.remove('show')
}
async function showCard(a: HTMLAnchorElement, base: string) {
  const url = new URL(a.href, location.href)
  if (url.origin !== location.origin || !url.pathname.startsWith(base)) return
  const path = url.pathname.slice(base.length).replace(/\.html$/, '').replace(/\/$/, '')
  if (path === location.pathname.slice(base.length).replace(/\.html$/, '')) return
  previews ??= (await import('virtual:book-previews')).default
  const entry = previews[path]
  if (!entry || !a.matches(':hover')) return
  const [title, description, headings] = entry
  const section = url.hash ? headings[decodeURIComponent(url.hash.slice(1))] : undefined
  if (!card) {
    card = document.createElement('div')
    card.className = 'link-preview'
    card.setAttribute('aria-hidden', 'true')
    document.body.appendChild(card)
  }
  card.innerHTML = ''
  const t = document.createElement('strong')
  t.textContent = title
  card.append(t)
  if (section) {
    const s = document.createElement('span')
    s.className = 'link-preview-section'
    s.textContent = 'Section: ' + section
    card.append(s)
  }
  const d = document.createElement('span')
  d.textContent = description
  card.append(d)
  const r = a.getBoundingClientRect()
  const width = Math.min(340, window.innerWidth - 24)
  card.style.width = width + 'px'
  card.style.left = Math.max(12, Math.min(r.left, window.innerWidth - width - 12)) + window.scrollX + 'px'
  card.classList.add('show')
  const below = r.bottom + card.offsetHeight + 12 < window.innerHeight
  card.style.top = (below ? r.bottom + 8 : r.top - card.offsetHeight - 8) + window.scrollY + 'px'
}

// ---------- wiring ----------
let wired = false
function wireOnce() {
  if (wired) return
  wired = true
  initPractice()
  const base = withBase('/')
  // Heading anchors: clicking the # also copies the link to that section.
  document.addEventListener('click', (e) => {
    const a = (e.target as Element | null)?.closest?.('.vp-doc a.header-anchor') as HTMLAnchorElement | null
    if (a) copy(new URL(a.getAttribute('href') || '', location.href).href, 'Link to this section copied')
  })
  if (window.matchMedia('(hover: hover)').matches) {
    document.addEventListener('mouseover', (e) => {
      const a = (e.target as Element | null)?.closest?.('.vp-doc a[href]:not(.header-anchor), .chapter-meta a[href], .chapter-next a[href]') as HTMLAnchorElement | null
      if (!a) return
      clearTimeout(hoverTimer)
      hoverTimer = setTimeout(() => { showCard(a, base).catch(() => {}) }, 350)
    })
    document.addEventListener('mouseout', (e) => { if ((e.target as Element | null)?.closest?.('a[href]')) hideCard() })
    window.addEventListener('scroll', hideCard, { passive: true })
  }
}

/** Call after every page render. Safe to call repeatedly. */
export function enhancePage(path: string, isChapter: boolean) {
  if (typeof document === 'undefined') return
  wireOnce()
  hideCard()
  const doc = document.querySelector('.vp-doc')
  if (!doc) return
  addFormulaCopy(doc)
  addRunButtons(doc)
  if (isChapter) addPracticeMarks(doc, path)
}
