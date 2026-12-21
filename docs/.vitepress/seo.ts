// Search and answer-engine metadata: JSON-LD structured data, social cards and page lookups.
// Used by config.mts (transformPageData for the head tags, buildEnd for the card images).
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { parts, partLabel, partId, type Chapter, type Part } from './chapters'

export const ORIGIN = 'https://www.veermshah.com'
export const BASE = '/textbook/'
export const TITLE = "Veer's Field Guide to CS, ML and AI"
export const DESCRIPTION =
  'A free online textbook by Veer Mickey Shah: math, algorithms, ML, LLMs, agents and system design, from the ground up.'
export const BOOK_URL = (ORIGIN + BASE).replace(/\/$/, '')

const AUTHOR = 'Veer Mickey Shah'
// Same @id as the Person node on www.veermshah.com, so search engines treat them as one entity.
const PERSON_ID = ORIGIN + '/#person'
const BOOK_ID = BOOK_URL + '#book'
const WEBSITE_ID = BOOK_URL + '#website'

export const pageUrl = (relativePath: string) =>
  (ORIGIN + BASE + relativePath.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')).replace(/\/$/, '')

/** Where a page sits in the book: its part (if a chapter) and its chapter entry. */
export interface PageInfo { path: string; part?: Part; partIndex?: number; chapter?: Chapter }

export function pageInfo(relativePath: string): PageInfo {
  const path = relativePath.replace(/\.md$/, '')
  for (const [i, p] of parts.entries()) {
    const c = p.chapters.find((c) => `${p.dir}/${c.slug}` === path)
    if (c) return { path, part: p, partIndex: i, chapter: c }
  }
  return { path }
}

// ---------- Social cards ----------

export const OG_WIDTH = 1200
export const OG_HEIGHT = 630
export const ogImagePath = (path: string) => `og/${path}.png`
export const ogImageUrl = (path: string) => ORIGIN + BASE + ogImagePath(path)

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

// Advance widths of Inter Bold for printable ASCII (code points 32 to 126), in thousandths of an em,
// read from the bundled font so titles wrap without a layout engine. Other characters count as a wide letter.
// Titles are set with -0.02em letter spacing, like the book's h1.
const TITLE_TRACKING = -0.02
const INTER_BOLD_WIDTHS = [237,338,552,649,655,1016,672,339,377,377,559,679,334,468,334,388,674,431,630,646,676,639,649,582,651,649,334,343,679,679,679,560,1016,747,662,740,722,607,587,750,747,281,584,719,565,932,762,771,648,777,657,655,667,732,747,1038,738,731,664,377,388,377,487,476,365,581,630,588,630,596,398,632,623,271,271,580,271,913,623,613,630,630,407,560,366,623,600,850,580,602,573,469,372,469,679]

function textWidth(s: string, size: number) {
  let w = 0
  for (const ch of s) {
    const c = ch.codePointAt(0)!
    w += (c >= 32 && c <= 126 ? INTER_BOLD_WIDTHS[c - 32] : 700) / 1000 + TITLE_TRACKING
  }
  return w * size
}

function wrap(text: string, size: number, maxWidth: number) {
  const lines: string[] = []
  let line = ''
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word
    if (line && textWidth(next, size) > maxWidth) {
      lines.push(line)
      line = word
    } else line = next
  }
  if (line) lines.push(line)
  return lines
}

/** Wraps into as few lines as fit, then evens them out so no line is left with a single short word. */
function balancedWrap(text: string, size: number, maxWidth: number) {
  const lines = wrap(text, size, maxWidth)
  if (lines.length < 2) return lines
  let lo = maxWidth / lines.length
  let hi = maxWidth
  while (hi - lo > 4) {
    const mid = (lo + hi) / 2
    if (wrap(text, size, mid).length > lines.length) lo = mid
    else hi = mid
  }
  return wrap(text, size, hi)
}

// Colors and type follow the book's own theme (custom.css): white page, Inter headings, brand blue #1f5f8b.
function cardSvg(kicker: string, title: string) {
  const maxWidth = OG_WIDTH - 180
  // Largest size that fits in two lines, else in three; long titles shrink further.
  let size = 80
  let lines = balancedWrap(title, size, maxWidth)
  while ((lines.length > 3 || (lines.length === 3 && size > 66)) && size > 48) {
    size -= 6
    lines = balancedWrap(title, size, maxWidth)
  }
  const lineHeight = Math.round(size * 1.15)
  // Center the title block in the band between the header (ends near y=170) and the footer rule (y=500).
  const blockHeight = (lines.length - 1) * lineHeight + size * 0.72
  const top = Math.round(335 - blockHeight / 2 + size * 0.72)
  const titleText = lines
    .map((l, i) => `<text x="90" y="${top + i * lineHeight}" font-family="Inter" font-weight="700" font-size="${size}" letter-spacing="${(TITLE_TRACKING * size).toFixed(1)}" fill="#1b1b1f">${esc(l)}</text>`)
    .join('')
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${OG_WIDTH}" height="${OG_HEIGHT}" viewBox="0 0 ${OG_WIDTH} ${OG_HEIGHT}">
<rect width="${OG_WIDTH}" height="${OG_HEIGHT}" fill="#ffffff"/>
<rect x="0" y="0" width="${OG_WIDTH}" height="10" fill="#1f5f8b"/>
<text x="90" y="112" font-family="Inter" font-weight="700" font-size="30" fill="#1f5f8b">${esc(TITLE)}</text>
<text x="90" y="156" font-family="Inter" font-weight="400" font-size="28" fill="#67676c">${esc(kicker)}</text>
${titleText}
<line x1="90" y1="500" x2="${OG_WIDTH - 90}" y2="500" stroke="#e2e2e3" stroke-width="2"/>
<text x="90" y="556" font-family="Inter" font-weight="400" font-size="28" fill="#67676c">Free online textbook by ${esc(AUTHOR)}</text>
<text x="${OG_WIDTH - 90}" y="556" text-anchor="end" font-family="Inter" font-weight="700" font-size="28" fill="#1f5f8b">veermshah.com/textbook</text>
</svg>`
}

const frontTitle = (src: string) => src.match(/^title:\s*"?(.*?)"?\s*$/m)?.[1]

/** Every page gets its own card: the home page, every chapter, and any other page (titled from its frontmatter). */
export function cardPages(srcDir: string, pagePaths: string[] = []) {
  const chapters = parts.flatMap((p, i) => p.chapters.map((c) => ({ path: `${p.dir}/${c.slug}`, kicker: partLabel(p, i), title: c.title })))
  const known = new Set(chapters.map((c) => c.path))
  const others = ['index', 'how-to-use', 'learn-with-ai', ...pagePaths.map((p) => p.replace(/\.md$/, ''))]
    .filter((path, i, all) => all.indexOf(path) === i && !known.has(path))
    .flatMap((path) => {
      let src = ''
      try { src = readFileSync(join(srcDir, path + '.md'), 'utf8') } catch { return [] }
      if (path === 'index') return [{ path, kicker: 'Free to read, no sign-up', title: 'Math, algorithms, ML, LLMs, agents and system design, from the ground up' }]
      return [{ path, kicker: ['how-to-use', 'learn-with-ai'].includes(path) ? 'Introduction' : 'Study tools', title: frontTitle(src) ?? TITLE }]
    })
  return [...others, ...chapters]
}

/** Renders a 1200x630 PNG card per page into outDir/og/. Takes a few seconds for the whole book. */
export async function writeOgImages(srcDir: string, outDir: string, pagePaths: string[] = []) {
  const { Resvg } = await import('@resvg/resvg-js')
  const fontDir = join(dirname(new URL(import.meta.url).pathname), 'og', 'fonts')
  const fontFiles = [join(fontDir, 'Inter-Regular.otf'), join(fontDir, 'Inter-Bold.otf')]
  const pages = cardPages(srcDir, pagePaths)
  for (const page of pages) {
    const png = new Resvg(cardSvg(page.kicker, page.title), {
      font: { fontFiles, loadSystemFonts: false, defaultFontFamily: 'Inter' },
      fitTo: { mode: 'width', value: OG_WIDTH },
    }).render().asPng()
    const out = join(outDir, ogImagePath(page.path))
    mkdirSync(dirname(out), { recursive: true })
    writeFileSync(out, png)
  }
  return pages.length
}

// ---------- Dates from git ----------

const firstCommit = new Map<string, string | undefined>()
/** ISO date of the commit that first added a file (following renames), or undefined outside a git checkout. */
export function datePublished(file: string) {
  if (!firstCommit.has(file)) {
    let date: string | undefined
    try {
      const out = execFileSync('git', ['log', '--follow', '--diff-filter=A', '--format=%cI', '--', file], { cwd: dirname(file), encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] })
      date = out.trim().split('\n').filter(Boolean).pop()
    } catch {}
    firstCommit.set(file, date)
  }
  return firstCommit.get(file)
}

// ---------- JSON-LD ----------

const person = {
  '@type': 'Person',
  '@id': PERSON_ID,
  name: AUTHOR,
  url: ORIGIN + '/',
  sameAs: ['https://github.com/veermshah', 'https://www.linkedin.com/in/veermickeyshah/', 'https://devpost.com/veermickey', 'https://unsplash.com/@veermickey', 'https://huggingface.co/veermshah'],
}
const personRef = { '@type': 'Person', '@id': PERSON_ID, name: AUTHOR, url: ORIGIN + '/' }

const website = {
  '@type': 'WebSite',
  '@id': WEBSITE_ID,
  name: TITLE,
  alternateName: "Veer's Field Guide",
  url: BOOK_URL,
  description: DESCRIPTION,
  inLanguage: 'en-US',
  author: personRef,
  publisher: personRef,
}

const book = (withParts: boolean) => ({
  '@type': 'Book',
  '@id': BOOK_ID,
  name: TITLE,
  url: BOOK_URL,
  description: DESCRIPTION,
  author: personRef,
  publisher: personRef,
  inLanguage: 'en-US',
  bookFormat: 'https://schema.org/EBook',
  isAccessibleForFree: true,
  image: ogImageUrl('index'),
  about: ['Computer science', 'Data structures and algorithms', 'Machine learning', 'Large language models', 'AI agents', 'System design'],
  ...(withParts
    ? {
        hasPart: parts.flatMap((p) =>
          p.chapters.map((c) => ({ '@type': 'Chapter', name: c.title, url: `${BOOK_URL}/${p.dir}/${c.slug}` })),
        ),
      }
    : {}),
})

function educationalLevel(dir: string, title: string) {
  // Course pages: UT Dallas numbers CS 5000 and up as graduate courses.
  const num = title.match(/^CS (\d)\d{3}/)?.[1]
  if (dir === 'coursework' && num) return Number(num) >= 5 ? 'Graduate' : 'Undergraduate'
  if (dir === 'coursework') return 'Undergraduate and graduate'
  if (['python', 'dsa', 'math', 'systems-and-theory', 'concurrency-networking', 'appendix'].includes(dir)) return 'Undergraduate'
  return 'Advanced undergraduate and graduate'
}

const stripMd = (s: string) =>
  s
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\*\*|__|`/g, '')
    .replace(/\s+/g, ' ')
    .trim()

/** Question and answer pairs from "## Practice questions", only when every pair extracts as plain text. */
export function practiceFaq(src: string) {
  const section = src.match(/^## Practice questions\n([\s\S]*?)(?=^## |(?![\s\S]))/m)?.[1]
  if (!section) return []
  const details = section.match(/^::: details[^\n]*\n([\s\S]*?)^:::/m)
  if (!details) return []
  const items = (text: string) => {
    const out: string[] = []
    for (const line of text.split('\n')) {
      const m = line.match(/^(\d+)\.\s+(.*)$/)
      if (m) out.push(m[2])
      else if (line.trim() && out.length && /^\s+\S/.test(line)) out[out.length - 1] += ' ' + line.trim()
      else if (line.trim() && out.length) return null // tables, code or extra paragraphs: not clean
    }
    return out
  }
  const qs = items(section.slice(0, details.index))
  const as = items(details[1])
  if (!qs || !as || !qs.length || qs.length !== as.length) return []
  const pairs = qs.map((q, i) => [stripMd(q), stripMd(as[i])])
  // Skip pairs with math, HTML or code that would read badly as plain text, and questions that only make
  // sense next to the chapter ("from this chapter", "the cell above") once quoted on their own.
  const needsPage = /\bthis (chapter|book|page|section|code|function|snippet|example)\b|\bwhat does this\b|\b(code|example|table|figure|cell|diagram) (above|below)\b|\bin the gridworld\b/i
  return pairs.filter(([q, a]) => !/[$<>{}]|\\\(|```/.test(q + a) && !needsPage.test(q) && q.length > 10 && a.length > 10)
}

interface LdInput {
  relativePath: string
  title: string
  description: string
  lastUpdated?: number
  file: string
  src: string
}

/** The JSON-LD graph for one page, as a string safe to put inside a script tag. */
export function jsonLd({ relativePath, title: fullTitle, description, lastUpdated, file, src }: LdInput) {
  const title = fullTitle.replace(/ \| Veer's Field Guide$/, '')
  const url = pageUrl(relativePath)
  const info = pageInfo(relativePath)
  const modified = lastUpdated ? new Date(lastUpdated).toISOString() : undefined
  const published = datePublished(file)
  const graph: object[] = [website, person]

  if (info.path === 'index') {
    graph.push(book(true), {
      '@type': 'WebPage',
      '@id': url + '#webpage',
      url,
      name: TITLE,
      description,
      isPartOf: { '@id': WEBSITE_ID },
      mainEntity: { '@id': BOOK_ID },
      inLanguage: 'en-US',
      ...(modified ? { dateModified: modified } : {}),
    })
  } else if (info.chapter && info.part) {
    const { chapter, part } = info
    const partName = part.title
    const crumbs: [string, string][] = [
      ["Veer's Field Guide", BOOK_URL],
      [partName, `${BOOK_URL}#${partId(part)}`],
      [chapter.title, url],
    ]
    // Graduate titles read "CS 6375: Machine Learning"; undergraduate review titles "CS 4348 Operating Systems Concepts (UT Dallas): exam review".
    const course = part.dir === 'coursework' && (chapter.title.match(/^(CS \d{4}): (.*)$/) || chapter.title.match(/^(CS \d{4}) (.*?) \(UT Dallas\): exam review$/))
    const faq = practiceFaq(src)
    graph.push(book(false), {
      '@type': ['Article', 'LearningResource'],
      '@id': url + '#article',
      headline: chapter.title,
      name: title,
      description,
      url,
      mainEntityOfPage: url,
      image: ogImageUrl(info.path),
      author: personRef,
      publisher: personRef,
      ...(published ? { datePublished: published } : {}),
      ...(modified ? { dateModified: modified } : {}),
      inLanguage: 'en-US',
      isAccessibleForFree: true,
      isPartOf: { '@id': BOOK_ID },
      articleSection: partName,
      learningResourceType: 'Textbook chapter',
      educationalLevel: educationalLevel(part.dir, chapter.title),
      teaches: chapter.topics ?? chapter.title,
      keywords: chapter.topics ?? chapter.title,
      ...(course
        ? {
            about: {
              '@type': 'Course',
              name: `${course[1]} ${course[2]}`,
              courseCode: course[1],
              provider: { '@type': 'CollegeOrUniversity', name: 'The University of Texas at Dallas', sameAs: 'https://www.utdallas.edu/' },
            },
          }
        : {}),
    }, {
      '@type': 'BreadcrumbList',
      '@id': url + '#breadcrumb',
      itemListElement: crumbs.map(([name, item], i) => ({ '@type': 'ListItem', position: i + 1, name, item })),
    })
    if (faq.length) {
      graph.push({
        '@type': 'FAQPage',
        '@id': url + '#faq',
        url,
        isPartOf: { '@id': url + '#article' },
        mainEntity: faq.map(([q, a]) => ({ '@type': 'Question', name: q, acceptedAnswer: { '@type': 'Answer', text: a } })),
      })
    }
  } else {
    graph.push(book(false), {
      '@type': 'WebPage',
      '@id': url + '#webpage',
      url,
      name: title,
      description,
      isPartOf: [{ '@id': WEBSITE_ID }, { '@id': BOOK_ID }],
      inLanguage: 'en-US',
      ...(modified ? { dateModified: modified } : {}),
    }, {
      '@type': 'BreadcrumbList',
      '@id': url + '#breadcrumb',
      itemListElement: [
        { '@type': 'ListItem', position: 1, name: "Veer's Field Guide", item: BOOK_URL },
        { '@type': 'ListItem', position: 2, name: title, item: url },
      ],
    })
  }
  return JSON.stringify({ '@context': 'https://schema.org', '@graph': graph }).replace(/</g, '\\u003c')
}
