<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { progress, chapterTitles } from './progress'

const last = computed(() => {
  const l = progress.loaded ? progress.last : null
  if (!l || !chapterTitles.has(l.path)) return null
  return {
    title: chapterTitles.get(l.path)!,
    href: withBase(`/${l.path}`) + (l.heading ? `#${l.heading}` : ''),
    section: l.heading && l.headingText ? l.headingText : '',
  }
})
</script>

<template>
  <p v-if="last" class="continue-reading">
    <a :href="last.href">
      <span class="continue-label">Continue:</span>
      <span class="continue-title">{{ last.title }}</span>
      <span v-if="last.section" class="continue-section">at {{ last.section }}</span>
    </a>
  </p>
</template>
