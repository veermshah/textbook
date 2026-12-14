<script setup lang="ts">
// Under each chapter title: how long the chapter is and which chapters it builds on.
// The numbers and links are computed at build time (book.ts) and arrive in the page's frontmatter.
import { computed, onMounted, ref } from 'vue'
import { useData, withBase } from 'vitepress'

const { frontmatter } = useData()
const book = computed(() => frontmatter.value.book as
  | { words: number; minutes: number; reviewed: string | null; prereqs: { path: string; title: string }[] }
  | undefined)
const length = computed(() => {
  const m = book.value?.minutes ?? 0
  return m >= 60 ? `${Math.floor(m / 60)} hr ${m % 60 ? `${m % 60} min` : ''}`.trim() : `${m} min`
})
// "Last reviewed" is tracked for chapters on fast-moving subjects. Whether that date is old depends on
// today's date, so staleness is decided in the browser, after the page has loaded.
const STALE_AFTER_DAYS = 365
const reviewedLabel = computed(() => {
  const r = book.value?.reviewed
  return r ? new Date(r + 'T12:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'long', timeZone: 'UTC' }) : ''
})
const now = ref(0)
onMounted(() => { now.value = Date.now() })
const stale = computed(() => {
  const r = book.value?.reviewed
  return !!r && now.value > 0 && now.value - Date.parse(r + 'T12:00:00Z') > STALE_AFTER_DAYS * 86400000
})
</script>

<template>
  <div v-if="book" class="chapter-meta">
    <p class="chapter-meta-size">{{ length }} read · {{ book.words.toLocaleString('en-US') }} words<template v-if="reviewedLabel"> · last reviewed {{ reviewedLabel }}</template></p>
    <p v-if="stale" class="chapter-meta-stale">This subject moves quickly and this chapter was last reviewed in {{ reviewedLabel }}. The ideas should hold, but check names, versions and numbers against current sources.</p>
    <p v-if="book.prereqs.length" class="chapter-meta-pre">
      <span class="chapter-meta-label">Builds on</span>
      <template v-for="(p, i) in book.prereqs" :key="p.path"><span v-if="i">, </span><a :href="withBase('/' + p.path)">{{ p.title }}</a></template>
    </p>
  </div>
</template>
