// Practice-question results, kept only in this browser (localStorage), like reading progress.
// Shape: { "dsa/heaps": { "3": "w", "4": "r" } } where r = got it and w = missed.
import { reactive } from 'vue'

export const PRACTICE_KEY = 'fieldguide-practice'
export type Mark = 'r' | 'w'
export const practice = reactive({ marks: {} as Record<string, Record<string, Mark>>, loaded: false })

const PATH_RE = /^[a-z0-9-]+\/[a-z0-9-]+$/

function read(): Record<string, Record<string, Mark>> {
  const out: Record<string, Record<string, Mark>> = {}
  try {
    const raw = JSON.parse(window.localStorage.getItem(PRACTICE_KEY) || '{}')
    if (!raw || typeof raw !== 'object') return out
    for (const [path, marks] of Object.entries(raw as Record<string, unknown>)) {
      if (!PATH_RE.test(path) || !marks || typeof marks !== 'object') continue
      for (const [n, v] of Object.entries(marks as Record<string, unknown>)) {
        if (/^\d{1,3}$/.test(n) && (v === 'r' || v === 'w')) (out[path] ??= {})[n] = v
      }
    }
  } catch { /* storage blocked or corrupt: start empty */ }
  return out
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

export const getMark = (path: string, n: number): Mark | undefined => practice.marks[path]?.[String(n)]

/** Set a mark, or clear it when the same mark is chosen again. */
export function toggleMark(path: string, n: number, mark: Mark) {
  const chapter = { ...(practice.marks[path] ?? {}) }
  if (chapter[String(n)] === mark) delete chapter[String(n)]
  else chapter[String(n)] = mark
  const next = { ...practice.marks }
  if (Object.keys(chapter).length) next[path] = chapter
  else delete next[path]
  practice.marks = next
  write()
}

export function counts(path: string) {
  const marks = Object.values(practice.marks[path] ?? {})
  return { right: marks.filter((m) => m === 'r').length, missed: marks.filter((m) => m === 'w').length }
}

export function missed(): { path: string; numbers: number[] }[] {
  return Object.entries(practice.marks)
    .map(([path, marks]) => ({ path, numbers: Object.entries(marks).filter(([, m]) => m === 'w').map(([n]) => Number(n)).sort((a, b) => a - b) }))
    .filter((x) => x.numbers.length)
}

export function clearPractice() {
  practice.marks = {}
  try { window.localStorage.removeItem(PRACTICE_KEY) } catch { /* ignore */ }
}
