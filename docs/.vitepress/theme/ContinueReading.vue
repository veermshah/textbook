<script setup lang="ts">
// "Continue: <chapter>" at the top of the home page. Shown only to readers who have opened a
// chapter before in this browser, so first-time visitors never see it.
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
  <nav v-if="last" class="continue-reading" aria-label="Continue reading">
    <a :href="last.href">
      <span class="continue-text">
        <span class="continue-line"><span class="continue-label">Continue:</span> <span class="continue-title">{{ last.title }}</span></span>
        <span v-if="last.section" class="continue-section">From “{{ last.section }}”</span>
      </span>
      <svg class="continue-arrow" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M3 8h10M9 4l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" /></svg>
    </a>
  </nav>
</template>
