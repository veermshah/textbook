<script setup lang="ts">
// Daily review: every practice question whose due day has arrived, pulled live from its chapter page
// so the wording is always current. Answering moves the question along the schedule in practice.ts.
// Nothing is sent anywhere.
import { computed, onMounted, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import { practice, initPractice, due, answer, forget, outlook, getCard, LADDER } from './practice'
import { chapterTitles } from './progress'

interface Item { n: number; question: string; answer: string }
interface Group { path: string; title: string; items: Item[]; failed?: boolean }
const groups = ref<Group[]>([])
const loading = ref(true)
const doneToday = ref(0)
const cache = new Map<string, Document>()

async function pageOf(path: string) {
  if (!cache.has(path)) {
    const res = await fetch(withBase(`/${path}.html`))
    if (!res.ok) throw new Error(String(res.status))
    cache.set(path, new DOMParser().parseFromString(await res.text(), 'text/html'))
  }
  return cache.get(path)!
}

function numberedItems(start: Element | null, stop: (el: Element) => boolean) {
  const out = new Map<number, string>()
  for (let el = start; el && !stop(el); el = el.nextElementSibling) {
    if (el.tagName !== 'OL') continue
    const first = Number(el.getAttribute('start') || 1)
    Array.from(el.children).forEach((li, i) => out.set(first + i, li.innerHTML))
  }
  return out
}

async function load() {
  const out: Group[] = []
  for (const { path, numbers } of due()) {
    const title = chapterTitles.get(path) ?? path
    try {
      const doc = await pageOf(path)
      const h2 = doc.querySelector('h2#practice-questions')
      const details = doc.querySelector('h2#practice-questions ~ details')
      const qs = numberedItems(h2?.nextElementSibling ?? null, (el) => el.tagName === 'H2' || el.tagName === 'DETAILS')
      const as = numberedItems(details?.firstElementChild ?? null, () => false)
      out.push({ path, title, items: numbers.filter((n) => qs.has(n)).map((n) => ({ n, question: qs.get(n)!, answer: as.get(n) ?? '' })) })
    } catch {
      out.push({ path, title, items: [], failed: true })
    }
  }
  groups.value = out
  loading.value = false
}

const ahead = computed(() => (practice.loaded ? outlook() : { total: 0, tomorrow: 0, week: 0, later: 0 }))
const dueNow = computed(() => groups.value.reduce((n, g) => n + g.items.length, 0))
/** "Comes back in 7 days" for the Got it button, so the reader sees what the choice does. */
function nextGap(path: string, n: number) {
  const card = getCard(path, n)
  const days = LADDER[card ? Math.min(card.s + 1, LADDER.length - 1) : 2]
  return days === 1 ? 'tomorrow' : `in ${days} days`
}
function mark(path: string, n: number, m: 'r' | 'w') {
  answer(path, n, m)
  doneToday.value++
}

onMounted(() => { initPractice(); load() })
watch(() => practice.marks, load)
</script>

<template>
  <div class="review">
    <p v-if="loading">Loading today's questions...</p>
    <template v-else>
      <p class="review-summary">
        <strong>{{ dueNow }}</strong> due today<template v-if="doneToday">, {{ doneToday }} answered this visit</template>.
        <template v-if="ahead.total">Coming up: {{ ahead.tomorrow }} tomorrow, {{ ahead.week }} more this week, {{ ahead.later }} later. {{ ahead.total }} questions tracked in all.</template>
      </p>
      <p v-if="!ahead.total">Nothing is being tracked yet. At the end of any chapter, mark each practice question "Got it" or "Missed" and it will be scheduled here.</p>
      <p v-else-if="!dueNow">You are done for today. Come back tomorrow, or read a new chapter and mark its questions.</p>
    </template>
    <section v-for="g in groups" :key="g.path">
      <h2><a :href="withBase('/' + g.path) + '#practice-questions'">{{ g.title }}</a></h2>
      <p v-if="g.failed">Could not load this chapter. Open it from the link above.</p>
      <div v-for="item in g.items" :key="item.n" class="review-item vp-doc">
        <div class="review-question"><span class="review-number">{{ item.n }}.</span> <span v-html="item.question" /></div>
        <details v-if="item.answer" class="details custom-block">
          <summary>Answer</summary>
          <div v-html="item.answer" />
        </details>
        <p class="pq-marks review-actions">
          <button type="button" data-mark="r" :title="'Asks again ' + nextGap(g.path, item.n)" @click="mark(g.path, item.n, 'r')">Got it ({{ nextGap(g.path, item.n) }})</button>
          <button type="button" data-mark="w" title="Asks again tomorrow" @click="mark(g.path, item.n, 'w')">Missed (tomorrow)</button>
          <button type="button" class="review-forget" title="Stop tracking this question" @click="forget(g.path, item.n)">Stop tracking</button>
        </p>
      </div>
    </section>
  </div>
</template>
