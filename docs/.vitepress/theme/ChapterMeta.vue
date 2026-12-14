<script setup lang="ts">
// Under each chapter title: how long the chapter is and which chapters it builds on.
// The numbers and links are computed at build time (book.ts) and arrive in the page's frontmatter.
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

const { frontmatter } = useData()
const book = computed(() => frontmatter.value.book as
  | { words: number; minutes: number; prereqs: { path: string; title: string }[] }
  | undefined)
const length = computed(() => {
  const m = book.value?.minutes ?? 0
  return m >= 60 ? `${Math.floor(m / 60)} hr ${m % 60 ? `${m % 60} min` : ''}`.trim() : `${m} min`
})
</script>

<template>
  <div v-if="book" class="chapter-meta">
    <p class="chapter-meta-size">{{ length }} read · {{ book.words.toLocaleString('en-US') }} words</p>
    <p v-if="book.prereqs.length" class="chapter-meta-pre">
      <span class="chapter-meta-label">Builds on</span>
      <template v-for="(p, i) in book.prereqs" :key="p.path"><span v-if="i">, </span><a :href="withBase('/' + p.path)">{{ p.title }}</a></template>
    </p>
  </div>
</template>
