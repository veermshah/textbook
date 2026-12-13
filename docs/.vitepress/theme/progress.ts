// Reading progress, kept only in this browser (localStorage). No accounts, no server.
// Every storage call is wrapped in try/catch: with storage blocked, the site works and progress
// simply lasts until the tab is closed.
import { reactive } from 'vue'
import { parts } from '../chapters'

export const STORAGE_KEY = 'fieldguide-progress'
const VERSION = 1

export interface LastVisit { path: string; heading?: string; headingText?: string; at: number }
export interface ProgressData { done: Record<string, string>; last: LastVisit | null }

/** Chapter paths like "dsa/heaps" with their titles, in book order. Pages listed in chapters.ts only. */
export const chapterTitles = new Map<string, string>()
for (const p of parts) for (const c of p.chapters) chapterTitles.set(`${p.dir}/${c.slug}`, c.title)

/** Each part with its chapter paths, for counts. Titles are the plain part titles. */
export interface PartInfo { dir: string; title: string; paths: string[] }
export const partInfos: PartInfo[] = parts.map((p) => ({
  dir: p.dir,
  title: p.title,
  paths: p.chapters.map((c) => `${p.dir}/${c.slug}`),
}))
export const partOf = (path: string) => partInfos.find((p) => p.paths.includes(path))

export const progress = reactive({
  done: {} as Record<string, string>,
  last: null as LastVisit | null,
  loaded: false,
  storageOk: true,
})

const PATH_RE = /^[a-z0-9-]+\/[a-z0-9-]+$/

/** Keep only well-formed fields, so a hand-edited or foreign file cannot break the page. */
export function sanitize(input: unknown): ProgressData {
  const out: ProgressData = { done: {}, last: null }
  if (!input || typeof input !== 'object') return out
  const obj = input as Record<string, unknown>
  if (obj.done && typeof obj.done === 'object' && !Array.isArray(obj.done)) {
    for (const [k, v] of Object.entries(obj.done as Record<string, unknown>)) {
      if (PATH_RE.test(k)) out.done[k] = typeof v === 'string' ? v.slice(0, 32) : ''
    }
  }
  const last = obj.last as Record<string, unknown> | null | undefined
  if (last && typeof last === 'object' && typeof last.path === 'string' && PATH_RE.test(last.path)) {
    out.last = {
      path: last.path,
      heading: typeof last.heading === 'string' && /^[\w-]{1,200}$/.test(last.heading) ? last.heading : undefined,
      headingText: typeof last.headingText === 'string' ? last.headingText.slice(0, 200) : undefined,
      at: typeof last.at === 'number' && isFinite(last.at) ? last.at : 0,
    }
  }
  return out
}

function readStorage(): ProgressData | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    progress.storageOk = true
    return raw ? sanitize(JSON.parse(raw)) : { done: {}, last: null }
  } catch {
    progress.storageOk = false
    return null
  }
}

function writeStorage() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot()))
    progress.storageOk = true
  } catch {
    progress.storageOk = false
  }
}

function apply(data: ProgressData) {
  progress.done = data.done
  progress.last = data.last
}

export function snapshot() {
  return { v: VERSION, done: { ...progress.done }, last: progress.last ? { ...progress.last } : null }
}

let started = false
/** Load once on the client and keep other tabs in sync. Safe to call many times. */
export function initProgress() {
  if (started || typeof window === 'undefined') return
  started = true
  const data = readStorage()
  if (data) apply(data)
  progress.loaded = true
  try {
    window.addEventListener('storage', (e) => {
      if (e.key === STORAGE_KEY || e.key === null) {
        const fresh = readStorage()
        if (fresh) apply(fresh)
      }
    })
  } catch { /* ignore */ }
}

const today = () => {
  const d = new Date()
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

export const isDone = (path: string) => Object.prototype.hasOwnProperty.call(progress.done, path)

export function setDone(path: string, done: boolean) {
  const next = { ...progress.done }
  if (done) next[path] = today()
  else delete next[path]
  progress.done = next
  writeStorage()
}

export function setLast(last: LastVisit) {
  const prev = progress.last
  if (prev && prev.path === last.path && prev.heading === last.heading && last.at - prev.at < 5000) return
  progress.last = last
  writeStorage()
}

/** Merge an imported file into the current progress: union of done chapters, newer last visit wins. */
export function importProgress(text: string): { ok: boolean; added: number } {
  let parsed: unknown
  try { parsed = JSON.parse(text) } catch { return { ok: false, added: 0 } }
  if (!parsed || typeof parsed !== 'object' || !('done' in (parsed as object))) return { ok: false, added: 0 }
  const data = sanitize(parsed)
  const merged = { ...progress.done }
  let added = 0
  for (const [k, v] of Object.entries(data.done)) if (!(k in merged)) { merged[k] = v; added++ }
  progress.done = merged
  if (data.last && (!progress.last || data.last.at > progress.last.at)) progress.last = data.last
  writeStorage()
  return { ok: true, added }
}

export function resetProgress() {
  progress.done = {}
  progress.last = null
  try {
    window.localStorage.removeItem(STORAGE_KEY)
    progress.storageOk = true
  } catch {
    progress.storageOk = false
  }
}

/** "/textbook/dsa/heaps.html#x" or "https://.../textbook/dsa/heaps" to "dsa/heaps". */
export function pathFromHref(href: string, base: string): string {
  let p = href
  try { p = new URL(href, 'https://x.invalid').pathname } catch { /* keep */ }
  if (p.startsWith(base)) p = p.slice(base.length)
  return p.replace(/^\/+/, '').replace(/\.html$/, '').replace(/\/+$/, '')
}

export const pathFromRelative = (relativePath: string) => relativePath.replace(/\.md$/, '')
