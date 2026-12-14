<script setup lang="ts">
// "Review what I missed": every practice question marked Missed in this browser, pulled live from
// its chapter page so the wording is always current. Nothing is sent anywhere.
import { onMounted, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import { practice, initPractice, missed, toggleMark, clearPractice } from './practice'
import { chapterTitles } from './progress'

interface Item { n: number; question: string; answer: string }
interface Group { path: string; title: string; items: Item[]; failed?: boolean }
const groups = ref<Group[]>([])
const loading = ref(true)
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
  for (const { path, numbers } of missed()) {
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

onMounted(() => { initPractice(); load() })
watch(() => practice.marks, load)
const reset = () => { if (window.confirm('Clear every practice mark saved in this browser?')) clearPractice() }
</script>

<template>
  <div class="review">
    <p v-if="loading">Loading your missed questions...</p>
    <p v-else-if="!groups.length">Nothing to review yet. Mark a practice question as "Missed" at the end of any chapter and it will show up here.</p>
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
          <button type="button" @click="toggleMark(g.path, item.n, 'r')">Got it now</button>
          <button type="button" @click="toggleMark(g.path, item.n, 'w')">Remove</button>
        </p>
      </div>
    </section>
    <p v-if="groups.length" class="review-reset"><button type="button" @click="reset">Clear all practice marks</button></p>
  </div>
</template>
