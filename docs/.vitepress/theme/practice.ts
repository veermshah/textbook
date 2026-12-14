// Practice-question results and their review schedule, kept only in this browser (localStorage).
//
// Each answered question is a card: { m: 'r' | 'w', s: step, d: due day, t: day last answered }.
// Missing a question brings it back tomorrow. Each time it is then answered correctly it moves one
// step up the ladder below, so a question you keep getting right is asked less and less often.
// Shape in storage: { "dsa/heaps": { "3": { m: "w", s: 0, d: "2026-12-14", t: "2026-12-13" } } }
// (Older versions stored just "r" or "w"; those are upgraded when read.)
import { reactive } from 'vue'

export const PRACTICE_KEY = 'fieldguide-practice'
export type Mark = 'r' | 'w'
export interface Card { m: Mark; s: number; d: string; t: string }
export type Cards = Record<string, Record<string, Card>>

/** Days until a question comes back, by step. Step 0 is "just missed". */
export const LADDER = [1, 3, 7, 21, 60, 180]
/** A question answered correctly the first time starts here: no need to see it again tomorrow. */
const FIRST_CORRECT_STEP = 2

export const practice = reactive({ marks: {} as Cards, loaded: false })

const PATH_RE = /^[a-z0-9-]+\/[a-z0-9-]+$/
const DAY_RE = /^\d{4}-\d{2}-\d{2}$/

const pad = (n: number) => String(n).padStart(2, '0')
export const dayOf = (d: Date) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
export const today = () => dayOf(new Date())
export function addDays(day: string, n: number) {
  const [y, m, d] = day.split('-').map(Number)
  return dayOf(new Date(y, m - 1, d + n))
}
export function daysBetween(from: string, to: string) {
  const at = (s: string) => { const [y, m, d] = s.split('-').map(Number); return Date.UTC(y, m - 1, d) }
  return Math.round((at(to) - at(from)) / 86400000)
}

/** Keep only well-formed cards, so a hand-edited or foreign file cannot break the page. */
export function sanitizeCards(raw: unknown): Cards {
  const out: Cards = {}
  if (!raw || typeof raw !== 'object') return out
  const now = today()
  for (const [path, cards] of Object.entries(raw as Record<string, unknown>)) {
    if (!PATH_RE.test(path) || !cards || typeof cards !== 'object') continue
    for (const [n, v] of Object.entries(cards as Record<string, unknown>)) {
      if (!/^\d{1,3}$/.test(n)) continue
      let card: Card | undefined
      if (v === 'r' || v === 'w') card = { m: v, s: v === 'r' ? FIRST_CORRECT_STEP : 0, d: v === 'r' ? addDays(now, LADDER[FIRST_CORRECT_STEP]) : now, t: now }
      else if (v && typeof v === 'object') {
        const c = v as Record<string, unknown>
        if ((c.m === 'r' || c.m === 'w') && typeof c.d === 'string' && DAY_RE.test(c.d)) {
          const s = typeof c.s === 'number' && isFinite(c.s) ? Math.max(0, Math.min(LADDER.length - 1, Math.round(c.s))) : 0
          card = { m: c.m, s, d: c.d, t: typeof c.t === 'string' && DAY_RE.test(c.t) ? c.t : now }
        }
      }
      if (card) (out[path] ??= {})[n] = card
    }
  }
  return out
}

function read(): Cards {
  try { return sanitizeCards(JSON.parse(window.localStorage.getItem(PRACTICE_KEY) || '{}')) } catch { return {} }
}
function write() {
  try { window.localStorage.setItem(PRACTICE_KEY, JSON.stringify(practice.marks)) } catch { /* kept for this tab only */ }
}

let started = false
export function initPractice() {
  if (started || typeof window === 'undefined') return
  started = true
  practice.marks = read()
  practice.loaded = true
  try {
    window.addEventListener('storage', (e) => { if (e.key === PRACTICE_KEY || e.key === null) practice.marks = read() })
  } catch { /* ignore */ }
}

export const getCard = (path: string, n: number): Card | undefined => practice.marks[path]?.[String(n)]
export const getMark = (path: string, n: number): Mark | undefined => getCard(path, n)?.m

function put(path: string, n: number, card: Card | undefined) {
  const chapter = { ...(practice.marks[path] ?? {}) }
  if (card) chapter[String(n)] = card
  else delete chapter[String(n)]
  const next = { ...practice.marks }
  if (Object.keys(chapter).length) next[path] = chapter
  else delete next[path]
  practice.marks = next
  write()
}

/** Record an answer and schedule the question's next appearance. */
export function answer(path: string, n: number, mark: Mark) {
  const prev = getCard(path, n)
  const now = today()
  const s = mark === 'w' ? 0 : prev ? Math.min(prev.s + 1, LADDER.length - 1) : FIRST_CORRECT_STEP
  put(path, n, { m: mark, s, d: addDays(now, LADDER[s]), t: now })
}

/** On a chapter page: choose a mark, or clear it by choosing the same one again. */
export function toggleMark(path: string, n: number, mark: Mark) {
  if (getMark(path, n) === mark) put(path, n, undefined)
  else answer(path, n, mark)
}
export const forget = (path: string, n: number) => put(path, n, undefined)

export function counts(path: string) {
  const cards = Object.values(practice.marks[path] ?? {})
  return { right: cards.filter((c) => c.m === 'r').length, missed: cards.filter((c) => c.m === 'w').length }
}

/** Questions whose due day has arrived, grouped by chapter, most overdue chapters first. */
export function due(day = today()): { path: string; numbers: number[] }[] {
  return Object.entries(practice.marks)
    .map(([path, cards]) => ({
      path,
      numbers: Object.entries(cards).filter(([, c]) => c.d <= day).map(([n]) => Number(n)).sort((a, b) => a - b),
      oldest: Object.values(cards).reduce((min, c) => (c.d < min ? c.d : min), '9999'),
    }))
    .filter((x) => x.numbers.length)
    .sort((a, b) => a.oldest.localeCompare(b.oldest))
    .map(({ path, numbers }) => ({ path, numbers }))
}
export const dueCount = (day = today()) => due(day).reduce((n, g) => n + g.numbers.length, 0)

/** How many questions are tracked, and how many come due tomorrow, within a week, and later. */
export function outlook(day = today()) {
  let total = 0, tomorrow = 0, week = 0, later = 0
  for (const cards of Object.values(practice.marks)) for (const c of Object.values(cards)) {
    total++
    const gap = daysBetween(day, c.d)
    if (gap === 1) tomorrow++
    else if (gap > 1 && gap <= 7) week++
    else if (gap > 7) later++
  }
  return { total, tomorrow, week, later }
}

/** Merge cards from an exported file: for each question, the more recently answered card wins. */
export function importCards(raw: unknown): number {
  const incoming = sanitizeCards(raw)
  const next: Cards = { ...practice.marks }
  let changed = 0
  for (const [path, cards] of Object.entries(incoming)) {
    const chapter = { ...(next[path] ?? {}) }
    for (const [n, card] of Object.entries(cards)) {
      if (!chapter[n] || card.t > chapter[n].t) { chapter[n] = card; changed++ }
    }
    next[path] = chapter
  }
  practice.marks = next
  write()
  return changed
}

export function clearPractice() {
  practice.marks = {}
  try { window.localStorage.removeItem(PRACTICE_KEY) } catch { /* ignore */ }
}
