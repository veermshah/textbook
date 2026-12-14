<script setup lang="ts">
// Wraps the default layout to add reading progress: a "Mark as done" toggle on chapter pages,
// "Continue" and a one-line progress summary on the home page, and checkmarks plus "n of m" counts in the
// sidebar and the home page contents. All state is in progress.ts (this browser only).
import DefaultTheme from 'vitepress/theme'
import { useData, useRoute, withBase, onContentUpdated } from 'vitepress'
import { computed, nextTick, onMounted, onBeforeUnmount, watch } from 'vue'
import ProgressToggle from './ProgressToggle.vue'
import ContinueReading from './ContinueReading.vue'
import ProgressSummary from './ProgressSummary.vue'
import ChapterNext from './ChapterNext.vue'
import { enhancePage } from './enhance'
import { progress, initProgress, isDone, canExplain, setLast, chapterTitles, pathFromHref, pathFromRelative } from './progress'
import { practice, initPractice, dueCount } from './practice'

const { page } = useData()
const route = useRoute()
const path = computed(() => pathFromRelative(page.value.relativePath))
const isChapter = computed(() => chapterTitles.has(path.value))
const isHome = computed(() => page.value.relativePath === 'index.md')

// ---------- Checkmarks and counts ----------
// Data attributes only: Vue does not manage them, so re-renders of the sidebar keep them.
const base = withBase('/')
function markGroup(links: Element[], label: HTMLElement | null) {
  let total = 0
  let done = 0
  for (const a of links) {
    const p = pathFromHref(a.getAttribute('href') || '', base)
    if (!chapterTitles.has(p)) continue
    total++
    if (isDone(p)) { done++; a.setAttribute('data-done', '') } else a.removeAttribute('data-done')
    if (canExplain(p)) a.setAttribute('data-explain', ''); else a.removeAttribute('data-explain')
  }
  if (!label) return
  if (total > 0) {
    label.setAttribute('data-progress', `${done} of ${total}`)
    label.style.setProperty('--part-done', `${(100 * done) / total}%`)
    if (done > 0) label.setAttribute('data-started', '')
    else label.removeAttribute('data-started')
  } else {
    label.removeAttribute('data-progress')
    label.removeAttribute('data-started')
  }
}
function decorate() {
  if (typeof document === 'undefined') return
  document.querySelectorAll('.VPSidebar .VPSidebarItem.level-0').forEach((g) => {
    markGroup(Array.from(g.querySelectorAll('.items a[href]')), g.querySelector<HTMLElement>(':scope > .item .text'))
  })
  // How many practice questions are due today, next to the "Daily review" link.
  const n = practice.loaded ? dueCount() : 0
  document.querySelectorAll<HTMLElement>('.VPSidebar a[href$="/review"], .VPSidebar a[href$="/review.html"]').forEach((a) => {
    if (n) a.setAttribute('data-due', String(n)); else a.removeAttribute('data-due')
  })
  document.querySelectorAll('.book-toc section').forEach((s) => {
    markGroup(Array.from(s.querySelectorAll('a[href]')), s.querySelector<HTMLElement>('h3'))
  })
}
let frame = 0
function scheduleDecorate() {
  if (frame) return
  frame = requestAnimationFrame(() => { frame = 0; decorate() })
}

// ---------- Where the reader is ----------
function currentHeading(): { id?: string; text?: string } {
  const hs = document.querySelectorAll<HTMLElement>('.vp-doc h2[id], .vp-doc h3[id]')
  let found: HTMLElement | null = null
  for (const h of hs) {
    if (h.getBoundingClientRect().top <= 140) found = h
    else break
  }
  if (!found) return {}
  return { id: found.id, text: (found.textContent || '').replace(/\u200b/g, '').trim() }
}
function recordPosition() {
  if (!isChapter.value) return
  const h = currentHeading()
  setLast({ path: path.value, heading: h.id, headingText: h.text, at: Date.now() })
}
let scrollTimer: ReturnType<typeof setTimeout> | undefined
function onScroll() {
  if (scrollTimer) return
  scrollTimer = setTimeout(() => { scrollTimer = undefined; recordPosition() }, 700)
}
function onHide() { if (document.visibilityState === 'hidden') recordPosition() }

let observer: MutationObserver | undefined
onMounted(() => {
  initProgress()
  initPractice()
  decorate()
  const app = document.getElementById('app')
  if (app && 'MutationObserver' in window) {
    observer = new MutationObserver(scheduleDecorate)
    observer.observe(app, { childList: true, subtree: true })
  }
  window.addEventListener('scroll', onScroll, { passive: true })
  document.addEventListener('visibilitychange', onHide)
  setTimeout(recordPosition, 400)
})
onBeforeUnmount(() => {
  observer?.disconnect()
  window.removeEventListener('scroll', onScroll)
  document.removeEventListener('visibilitychange', onHide)
})
watch(() => route.path, () => nextTick(() => { scheduleDecorate(); setTimeout(recordPosition, 400) }))
watch(() => [progress.done, progress.explain, practice.marks], scheduleDecorate)
// Run buttons, practice marks, formula copy and link previews (enhance.ts), after each page renders.
onContentUpdated(() => enhancePage(path.value, isChapter.value))
</script>

<template>
  <DefaultTheme.Layout>
    <template #doc-before>
      <ContinueReading v-if="isHome" />
    </template>
    <template #doc-footer-before>
      <ChapterNext v-if="isChapter" />
      <ProgressToggle v-if="isChapter" :path="path" />
      <ProgressSummary v-else-if="isHome" />
    </template>
  </DefaultTheme.Layout>
</template>
