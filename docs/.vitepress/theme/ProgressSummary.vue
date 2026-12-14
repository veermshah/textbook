<script setup lang="ts">
// One line at the bottom of the home page: how far you are, with a link to the full Your progress page.
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { progress, chapterTitles } from './progress'

const done = computed(() => (progress.loaded ? Object.keys(progress.done).filter((p) => chapterTitles.has(p)).length : 0))
</script>

<template>
  <p v-if="progress.loaded" class="progress-summary">
    <template v-if="done"><strong>{{ done }} of {{ chapterTitles.size }}</strong> chapters done. </template>
    <a :href="withBase('/progress')">{{ done ? 'See your progress' : 'Track your progress through the book' }}</a>
  </p>
</template>
