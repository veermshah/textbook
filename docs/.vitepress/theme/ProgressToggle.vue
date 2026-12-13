<script setup lang="ts">
// "Mark as done" at the end of every chapter. Rendered only after progress has loaded in the
// browser, so server-rendered pages and pages without JavaScript simply do not show it.
import { computed } from 'vue'
import { progress, isDone, setDone, partOf } from './progress'

const props = defineProps<{ path: string }>()
const done = computed(() => isDone(props.path))
const part = computed(() => partOf(props.path))
const summary = computed(() => {
  const p = part.value
  if (!p) return ''
  const n = p.paths.filter((x) => x in progress.done).length
  return `${n} of ${p.paths.length} done in ${p.title}`
})
const toggle = () => setDone(props.path, !done.value)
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
    <span class="progress-hint" aria-live="polite">
      <template v-if="!progress.storageOk">Kept until you close this tab, because this browser blocks storage.</template>
      <template v-else>{{ summary }}</template>
    </span>
  </div>
</template>
