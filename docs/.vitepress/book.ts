// Build-time facts about the book, derived from the Markdown sources and chapters.ts:
// word counts and reading time, prerequisites (the chapters each "Where this fits" links to),
// headings for link previews, glossary terms, practice questions for flashcards, and the git changelog.
// Everything here runs in Node during `vitepress build` or `vitepress dev`; nothing ships to the browser
// except what config.mts and the virtual modules in bookPlugin() hand over.
import { readFileSync, existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { dirname, join, posix } from 'node:path'
import { parts, partLabel, navTitle } from './chapters'

export interface Heading { id: string; text: string; level: number }
export interface QA { n: number; q: string; a: string }
export interface ChapterInfo {
  path: string
  title: string
  part: string
  description: string
  words: number
  minutes: number
  prereqs: string[]
  leadsTo: string[]
  next: string | null
  headings: Heading[]
  questions: QA[]
  /** Day the chapter was last checked against current sources (frontmatter `reviewed`), if it tracks one. */
  reviewed: string | null
  src: string
}
export interface Book { chapters: Map<string, ChapterInfo>; order: string[]; words: number; minutes: number }

const WORDS_PER_MINUTE = 200
const CODE_WORDS_PER_MINUTE = 100

// Same rules as VitePress's default slugify (@mdit-vue/shared), so ids match the built pages.
const rControl = /[\u0000-\u001f]/g
const rSpecial = /[\s~`!@#$%^&*()\-_+=[\]{}|\;:"'“”‘’<>,.?/]+/g
const rCombining = /[̀-ͯ]/g
export const slugify = (s: string) =>
  s.normalize('NFKD').replace(rCombining, '').replace(rControl, '').replace(rSpecial, '-')
    .replace(/-{2,}/g, '-').replace(/^-+|-+$/g, '').replace(/^(\d)/, '_$1').toLowerCase()

const FENCE = /^```[^\n]*\n[\s\S]*?^```[ \t]*$/gm
const stripFrontmatter = (src: string) => src.replace(/^---\n[\s\S]*?\n---\n/, '')
const count = (s: string) => (s.match(/\S+/g) || []).length

/** Heading text as a reader sees it: no backticks, emphasis marks or link syntax. */
export const plainInline = (s: string) =>
  s.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1').replace(/`([^`]*)`/g, '$1').replace(/\*\*([^*]+)\*\*/g, '$1').replace(/\*([^*]+)\*/g, '$1').trim()

function measure(body: string) {
  const code = (body.match(FENCE) || []).join('\n')
  const prose = body.replace(FENCE, '').replace(/<svg[\s\S]*?<\/svg>/g, '').replace(/<[^>]+>/g, ' ')
  const words = count(prose)
  const codeWords = count(code)
  return { words: words + codeWords, minutes: Math.max(1, Math.round(words / WORDS_PER_MINUTE + codeWords / CODE_WORDS_PER_MINUTE)) }
}

function headingsOf(body: string): Heading[] {
  const out: Heading[] = []
  const seen = new Map<string, number>()
  for (const line of body.replace(FENCE, '').split('\n')) {
    const m = line.match(/^(#{2,3}) +(.+?)\s*$/)
    if (!m || m[2].includes('$')) continue
    const text = plainInline(m[2])
    let id = slugify(text)
    const n = seen.get(id) ?? 0
    seen.set(id, n + 1)
    if (n) id = `${id}-${n}`
    out.push({ id, text, level: m[1].length })
  }
  return out
}

/** Chapters linked from "Where this fits": what the author says to know first. */
function prereqsOf(path: string, body: string, known: Set<string>): string[] {
  const m = body.match(/^## Where this fits\s*\n([\s\S]*?)(?=^## )/m)
  if (!m) return []
  const out: string[] = []
  for (const [, href] of m[1].matchAll(/\]\((\.{1,2}\/[^)#\s]*)(?:#[^)]*)?\)/g)) {
    const target = posix.normalize(posix.join(posix.dirname(path), href)).replace(/\.md$/, '')
    if (target !== path && known.has(target) && !out.includes(target)) out.push(target)
  }
  return out
}

/** Numbered items of a Markdown list, with continuation lines kept. */
function numbered(block: string): Map<number, string> {
  const items = new Map<number, string>()
  let cur = 0
  let inFence = false
  for (const line of block.split('\n')) {
    if (/^\s*```/.test(line)) inFence = !inFence
    const m = !inFence && line.match(/^(\d+)\.\s+(.*)$/)
    if (m) { cur = Number(m[1]); items.set(cur, m[2]) }
    else if (cur && (inFence || /^\s+\S/.test(line) || line.trim() === '')) items.set(cur, items.get(cur) + '\n' + line.replace(/^ {1,4}/, ''))
    else if (cur && line.trim()) cur = 0
  }
  for (const [k, v] of items) items.set(k, v.trim())
  return items
}

function questionsOf(body: string): QA[] {
  const sec = body.match(/^## Practice questions\s*\n([\s\S]*?)(?=^## |(?![\s\S]))/m)
  if (!sec) return []
  const det = sec[1].match(/^::: details[^\n]*\n([\s\S]*?)^:::\s*$/m)
  if (!det) return []
  const qs = numbered(sec[1].slice(0, det.index))
  const as = numbered(det[1])
  const out: QA[] = []
  for (const [n, q] of qs) if (as.has(n)) out.push({ n, q, a: as.get(n)! })
  return out
}

let cached: { srcDir: string; book: Book } | undefined
export function loadBook(srcDir: string, fresh = false): Book {
  if (cached && cached.srcDir === srcDir && !fresh) return cached.book
  const chapters = new Map<string, ChapterInfo>()
  const order: string[] = []
  const known = new Set(parts.flatMap((p) => p.chapters.map((c) => `${p.dir}/${c.slug}`)))
  parts.forEach((p, i) => {
    p.chapters.forEach((c, j) => {
      const path = `${p.dir}/${c.slug}`
      const file = join(srcDir, `${path}.md`)
      if (!existsSync(file)) return
      const src = readFileSync(file, 'utf8')
      const body = stripFrontmatter(src)
      const description = src.match(/^description:\s*"?(.*?)"?\s*$/m)?.[1] ?? ''
      const nextChapter = p.chapters[j + 1]
      chapters.set(path, {
        path, title: navTitle(c), part: partLabel(p, i), description,
        ...measure(body),
        prereqs: prereqsOf(path, body, known),
        leadsTo: [],
        next: nextChapter ? `${p.dir}/${nextChapter.slug}` : null,
        headings: headingsOf(body),
        questions: questionsOf(body),
        reviewed: src.match(/^reviewed:\s*"?(\d{4}-\d{2}-\d{2})"?\s*$/m)?.[1] ?? null,
        src: body,
      })
      order.push(path)
    })
  })
  // "Where this fits" links both backward (what to know first) and forward (where the idea is used).
  // Earlier chapters are prerequisites; later ones are where this chapter leads.
  const at = new Map(order.map((p, i) => [p, i]))
  for (const c of chapters.values()) {
    const linked = c.prereqs
    c.prereqs = linked.filter((p) => at.get(p)! < at.get(c.path)!)
    for (const p of linked) if (at.get(p)! > at.get(c.path)!) c.leadsTo.push(p)
  }
  for (const c of chapters.values()) for (const pre of c.prereqs) {
    const target = chapters.get(pre)
    if (target && !target.leadsTo.includes(c.path)) target.leadsTo.push(c.path)
  }
  let words = 0
  let minutes = 0
  for (const c of chapters.values()) { words += c.words; minutes += c.minutes }
  const book = { chapters, order, words, minutes }
  cached = { srcDir, book }
  return book
}

/** What a chapter page needs in its frontmatter: sizes and the chapters around it. */
export function pageMeta(book: Book, path: string) {
  const c = book.chapters.get(path)
  if (!c) return undefined
  const link = (p: string) => ({ path: p, title: book.chapters.get(p)?.title ?? p })
  // Same-part chapters first, then book order, so the short lists stay relevant.
  const dir = path.split('/')[0]
  const rank = (p: string) => (p.startsWith(dir + '/') ? 0 : 1) * 1000 + book.order.indexOf(p)
  const leadsTo = [...c.leadsTo].filter((p) => p !== c.next).sort((a, b) => rank(a) - rank(b)).slice(0, 4)
  return {
    words: c.words,
    minutes: c.minutes,
    reviewed: c.reviewed,
    prereqs: c.prereqs.slice(0, 5).map(link),
    next: c.next ? link(c.next) : null,
    leadsTo: leadsTo.map(link),
  }
}

export const roundWords = (n: number) => Math.round(n / 10000) * 10000

/** The one-sentence size of the book, shared by the home page component and the plain-text copies. */
export function statsSentence(book: Book) {
  const hours = Math.round(book.minutes / 60 / 10) * 10
  return `The book currently runs to about ${roundWords(book.words).toLocaleString('en-US')} words across ${book.chapters.size} chapters, roughly ${hours} hours of reading.`
}

// ---------- Glossary ----------
export interface Term { term: string; text: string; path: string; chapter: string; anchor: string }

// A term counts as defined in two shapes only, to keep emphasis and asides out of the glossary:
//   "A **heap** is ...", "**Entropy** measures ..."   (the term opens the sentence and a defining verb follows)
//   "... called the **memtable**", "... known as **backpressure**"
const DEFINING = /^(?:\([^)]{1,60}\) )?(?:is|are|means|refers to|measures|describes)\b(?! (?:not|why|what|how|where|when|also|still|just|only|the other|the same)\b)/
const OPENS = /^(?:(?:An?|The|Each|Every) )?$/
const NAMED = /\b(?:called|named|termed|known as|call (?:it|this|them|that)) (?:an? |the )?$/

/** Bold terms that are being defined: "A **heap** is ...", "... called a **trie**". First definition wins. */
export function glossary(book: Book): Term[] {
  const seen = new Map<string, Term>()
  for (const path of book.order) {
    const c = book.chapters.get(path)!
    let anchor = ''
    const body = c.src.replace(FENCE, '').replace(/^::: details[\s\S]*?^:::\s*$/gm, '').replace(/<figure>[\s\S]*?<\/figure>/g, '')
    for (const para of body.split(/\n{2,}/)) {
      const h = para.match(/^(#{2,3}) +(.+?)\s*$/m)
      // Headings with math get ids this file cannot predict; link to the page top instead.
      if (h) { anchor = h[2].includes('$') ? '' : slugify(plainInline(h[2])); if (/^#{1,6} /.test(para.trim())) continue }
      if (anchor === 'explain-it-simply' || /^\s*(\||<|:::|\$\$)/.test(para)) continue
      const flat = para.replace(/\n/g, ' ').replace(/^\s*(?:[-*]|\d+\.)\s+/, '')
      for (const m of flat.matchAll(/\*\*([^*]{2,60})\*\*/g)) {
        const term = m[1].trim().replace(/[.:,;]$/, '').replace(/^(?:An?|The) /, '')
        if (!/^[A-Za-z0-9]/.test(term) || term.split(/\s+/).length > 4 || /[.!?]$/.test(m[1].trim())) continue
        const before = flat.slice(0, m.index)
        const after = flat.slice(m.index! + m[0].length).trimStart()
        // The sentence around the term.
        const startRel = Math.max(before.lastIndexOf('. '), before.lastIndexOf('? '), before.lastIndexOf('! '))
        const start = startRel < 0 ? 0 : startRel + 2
        const rest = flat.slice(m.index! + m[0].length)
        const endRel = rest.search(/[.?!](?:\s|$)/)
        const end = endRel < 0 ? flat.length : m.index! + m[0].length + endRel + 1
        const text = flat.slice(start, end).trim()
        const lead = flat.slice(start, m.index)
        if (!((OPENS.test(lead) && DEFINING.test(after)) || NAMED.test(before))) continue
        if (/:$/.test(text) || text.length < 40 || text.length > 280 || /\{\{|<[a-zA-Z]/.test(text) || (text.match(/\$/g) || []).length % 2) continue
        const key = term.toLowerCase().replace(/s$/, '')
        if (!seen.has(key)) seen.set(key, { term, text, path, chapter: c.title, anchor })
      }
    }
  }
  return [...seen.values()].sort((a, b) => a.term.toLowerCase().localeCompare(b.term.toLowerCase()))
}

// ---------- Flashcards ----------
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

/** Light Markdown to the HTML subset Anki shows, with math left as MathJax delimiters. */
export function cardHtml(mdText: string): string {
  const keep: string[] = []
  const stash = (html: string) => { keep.push(html); return `\u0000${keep.length - 1}\u0000` }
  let s = mdText
    .replace(/```[^\n]*\n([\s\S]*?)```/g, (_, code) => stash(`<pre><code>${esc(code.replace(/\n$/, ''))}</code></pre>`))
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => stash(`\\[${esc(tex.trim())}\\]`))
    .replace(/\$([^$\n]+)\$/g, (_, tex) => stash(`\\(${esc(tex)}\\)`))
    .replace(/`([^`\n]+)`/g, (_, code) => stash(`<code>${esc(code)}</code>`))
  s = esc(s)
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>')
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<i>$2</i>')
    .replace(/\n{2,}/g, '<br><br>')
    .replace(/\n/g, ' ')
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[Number(i)]).replace(/\t/g, ' ')
}

function ankiFile(deck: string, rows: { q: string; a: string; tag: string; source: string }[]) {
  const head = ['#separator:tab', '#html:true', '#notetype:Basic', `#deck:${deck}`, '#tags column:3', '#columns:Front\tBack\tTags']
  const lines = rows.map((r) => `${cardHtml(r.q)}\t${cardHtml(r.a)}<br><br><small>${esc(r.source)}</small>\t${r.tag}`)
  return [...head, ...lines].join('\n') + '\n'
}

/** One tab-separated file per chapter plus one for the whole book, importable by Anki or any spreadsheet. */
export function writeFlashcards(book: Book, outDir: string, bookTitle: string, url: (path: string) => string) {
  const all: { q: string; a: string; tag: string; source: string }[] = []
  let files = 0
  for (const path of book.order) {
    const c = book.chapters.get(path)!
    if (!c.questions.length) continue
    const rows = c.questions.map((x) => ({ q: x.q, a: x.a, tag: path.replace('/', '::'), source: `${c.title}, ${url(path)}` }))
    all.push(...rows)
    const file = join(outDir, 'flashcards', `${path}.tsv`)
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, ankiFile(`${bookTitle}::${c.title.replace(/::/g, ' ')}`, rows))
    files++
  }
  mkdirSync(join(outDir, 'flashcards'), { recursive: true })
  writeFileSync(join(outDir, 'flashcards', 'all.tsv'), ankiFile(bookTitle, all))
  return { files, cards: all.length }
}

// ---------- Changelog ----------
export interface Change { hash: string; date: string; subject: string; added: { path: string; title: string }[]; changed: number }

/** Commits that touched chapters, newest first. Empty when git or history is unavailable. */
export function changelog(book: Book, srcDir: string, limit = 60): Change[] {
  let raw = ''
  try {
    raw = execFileSync('git', ['log', '--no-merges', '--date=short', '--format=%x01%h%x02%ad%x02%s', '--name-status', '--', '.'], { cwd: srcDir, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'ignore'] })
  } catch { return [] }
  const out: Change[] = []
  for (const block of raw.split('\u0001').slice(1)) {
    const [head, ...files] = block.split('\n')
    const [hash, date, subject] = head.split('\u0002')
    const added: Change['added'] = []
    let changed = 0
    for (const f of files) {
      const m = f.match(/^([AM])\t(?:docs\/)?(.+)\.md$/)
      if (!m) continue
      const path = m[2].replace(/^docs\//, '')
      const c = book.chapters.get(path)
      if (!c) continue
      if (m[1] === 'A') added.push({ path, title: c.title })
      else changed++
    }
    if (added.length || changed) out.push({ hash, date, subject, added, changed })
    if (out.length >= limit) break
  }
  return out
}

const xml = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

export function writeFeed(changes: Change[], outDir: string, title: string, description: string, url: (path: string) => string) {
  const items = changes.slice(0, 30).map((c) => {
    const body = (c.added.length ? `<p>New chapters:</p><ul>${c.added.map((a) => `<li><a href="${url(a.path)}">${xml(a.title)}</a></li>`).join('')}</ul>` : '') +
      (c.changed ? `<p>${c.changed} existing chapter${c.changed === 1 ? '' : 's'} updated.</p>` : '')
    return `  <item>\n    <title>${xml(c.subject)}</title>\n    <link>${url('changelog')}#${c.hash}</link>\n    <guid isPermaLink="false">${c.hash}</guid>\n    <pubDate>${new Date(c.date + 'T12:00:00Z').toUTCString()}</pubDate>\n    <description>${xml(body)}</description>\n  </item>`
  })
  const feed = `<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">\n<channel>\n  <title>${xml(title)}: what's new</title>\n  <link>${url('changelog')}</link>\n  <atom:link href="${url('feed.xml')}" rel="self" type="application/rss+xml" />\n  <description>${xml(description)}</description>\n  <language>en-us</language>\n${items.join('\n')}\n</channel>\n</rss>\n`
  writeFileSync(join(outDir, 'feed.xml'), feed)
}

// ---------- Prerequisite map ----------
export interface MapPart {
  id: string
  title: string
  /** Chapters in book order. depth = length of the longest chain of in-part prerequisites above it. */
  nodes: { path: string; title: string; depth: number }[]
  /** [prerequisite, dependent] as indexes into nodes. */
  edges: [number, number][]
  /** Prerequisites that live in another part. */
  outside: { path: string; title: string; needs: { path: string; title: string }[] }[]
  /** Chapters (other than the part's first) whose "Where this fits" links no earlier chapter at all. */
  unanchored: { path: string; title: string }[]
}

export function prereqMap(book: Book): MapPart[] {
  const out: MapPart[] = []
  parts.forEach((p, i) => {
    const paths = p.chapters.map((c) => `${p.dir}/${c.slug}`).filter((x) => book.chapters.has(x))
    if (!paths.length) return
    const index = new Map(paths.map((x, j) => [x, j]))
    const depth = new Map<string, number>()
    const edges: [number, number][] = []
    const outside: MapPart['outside'] = []
    const unanchored: MapPart['unanchored'] = []
    paths.forEach((path, j) => {
      const c = book.chapters.get(path)!
      const inside = c.prereqs.filter((x) => index.has(x))
      depth.set(path, inside.length ? 1 + Math.max(...inside.map((x) => depth.get(x) ?? 0)) : 0)
      for (const x of inside) edges.push([index.get(x)!, j])
      const needs = c.prereqs.filter((x) => !index.has(x)).map((x) => ({ path: x, title: book.chapters.get(x)!.title }))
      if (needs.length) outside.push({ path, title: c.title, needs })
      if (j > 0 && !c.prereqs.length) unanchored.push({ path, title: c.title })
    })
    out.push({
      id: p.id ?? p.dir, title: partLabel(p, i),
      nodes: paths.map((path) => ({ path, title: book.chapters.get(path)!.title, depth: depth.get(path)! })),
      edges, outside, unanchored,
    })
  })
  return out
}

// ---------- Sources ----------
export interface SourceChapter { path: string; title: string; items: string[]; cited: { text: string; url: string }[] }
export interface SourcePart { title: string; chapters: SourceChapter[] }

/**
 * Every source the book points to, chapter by chapter: the entries of each "Further reading"
 * section (as Markdown, for the page to render), plus any other external link cited in the text.
 * LeetCode problem links are practice problems, not sources, so they are left out.
 */
export function sources(book: Book): { parts: SourcePart[]; urls: number; entries: number } {
  const LINK = /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g
  const out: SourcePart[] = []
  const all = new Set<string>()
  let entries = 0
  for (const path of book.order) {
    const c = book.chapters.get(path)!
    const m = c.src.match(/^## Further reading\s*\n([\s\S]*?)(?=^## |(?![\s\S]))/m)
    const items: string[] = []
    if (m) {
      for (const line of m[1].split('\n')) {
        if (/^[-*] /.test(line)) items.push(line.replace(/^[-*] /, '').trim())
        else if (items.length && /^\s+\S/.test(line)) items[items.length - 1] += ' ' + line.trim()
      }
    }
    const listed = new Set<string>()
    for (const item of items) for (const [, , url] of item.matchAll(LINK)) listed.add(url)
    const body = (m ? c.src.replace(m[0], '') : c.src).replace(FENCE, '')
    const cited: SourceChapter['cited'] = []
    for (const [, text, url] of body.matchAll(LINK)) {
      if (listed.has(url) || url.includes('leetcode.com/problems/') || cited.some((x) => x.url === url)) continue
      cited.push({ text: plainInline(text), url })
    }
    if (!items.length && !cited.length) continue
    for (const u of listed) all.add(u)
    for (const x of cited) all.add(x.url)
    entries += items.length + cited.length
    let part = out[out.length - 1]
    if (!part || part.title !== c.part) { part = { title: c.part, chapters: [] }; out.push(part) }
    part.chapters.push({ path, title: c.title, items, cited })
  }
  return { parts: out, urls: all.size, entries }
}
