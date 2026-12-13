<script setup lang="ts">
// At the end of each chapter: the next chapter in its part and the chapters that build on this one.
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

const { frontmatter } = useData()
const book = computed(() => frontmatter.value.book as
  | { next: { path: string; title: string } | null; leadsTo: { path: string; title: string }[] }
  | undefined)
</script>

<template>
  <nav v-if="book && (book.next || book.leadsTo.length)" class="chapter-next" aria-label="Where to go next">
    <p v-if="book.next"><span class="chapter-meta-label">Next up</span> <a :href="withBase('/' + book.next.path)">{{ book.next.title }}</a></p>
    <p v-if="book.leadsTo.length">
      <span class="chapter-meta-label">Builds on this</span>
      <template v-for="(p, i) in book.leadsTo" :key="p.path"><span v-if="i">, </span><a :href="withBase('/' + p.path)">{{ p.title }}</a></template>
    </p>
  </nav>
</template>
