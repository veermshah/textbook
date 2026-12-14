<script setup lang="ts">
// "Mark as done" and "I can explain this" at the end of every chapter. Rendered only after progress has loaded in the
// browser, so server-rendered pages and pages without JavaScript simply do not show it.
import { computed } from 'vue'
import { progress, isDone, setDone, canExplain, setExplain, partOf } from './progress'

const props = defineProps<{ path: string }>()
const done = computed(() => isDone(props.path))
const part = computed(() => partOf(props.path))
const summary = computed(() => {
  const p = part.value
  if (!p) return ''
  const n = p.paths.filter((x) => x in progress.done).length
  return `${n} of ${p.paths.length} done in ${p.title}`
})
const explain = computed(() => canExplain(props.path))
const toggle = () => { if (done.value) setExplain(props.path, false); setDone(props.path, !done.value) }
const toggleExplain = () => setExplain(props.path, !explain.value)
</script>

<template>
  <div v-if="progress.loaded" class="progress-toggle" :class="{ done }">
    <button
      type="button"
      class="progress-button"
      :aria-pressed="done ? 'true' : 'false'"
      @click="toggle"
    >
      <span class="progress-check" aria-hidden="true">
        <svg viewBox="0 0 16 16" width="12" height="12"><path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" /></svg>
      </span>
      <span class="progress-label">{{ done ? 'Done' : 'Mark as done' }}</span>
    </button>
    <button
      type="button"
      class="progress-button explain"
      :class="{ on: explain }"
      :aria-pressed="explain ? 'true' : 'false'"
      title="Mark this once you could teach the chapter to someone else without looking at it"
      @click="toggleExplain"
    >
      <span class="progress-check" aria-hidden="true">
        <svg viewBox="0 0 16 16" width="12" height="12"><path d="M8 1.8l1.9 3.9 4.3.6-3.1 3 .7 4.3L8 11.6l-3.8 2 .7-4.3-3.1-3 4.3-.6z" fill="currentColor" /></svg>
      </span>
      <span class="progress-label">I can explain this</span>
    </button>
    <span class="progress-hint" aria-live="polite">
      <template v-if="!progress.storageOk">Kept until you close this tab, because this browser blocks storage.</template>
      <template v-else>{{ summary }}</template>
    </span>
  </div>
</template>
