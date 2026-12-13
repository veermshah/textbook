<script setup lang="ts">
import { computed } from 'vue'
import { progress, isDone, setDone } from './progress'

const props = defineProps<{ path: string }>()
const done = computed(() => progress.loaded && isDone(props.path))
const toggle = () => setDone(props.path, !done.value)
</script>

<template>
  <div class="progress-toggle">
    <button
      type="button"
      class="progress-button"
      :class="{ done }"
      :aria-pressed="done ? 'true' : 'false'"
      @click="toggle"
    >
      <span class="progress-box" aria-hidden="true">{{ done ? '✓' : '' }}</span>
      <span>{{ done ? 'Done' : 'Mark as done' }}</span>
    </button>
    <span class="progress-hint" aria-live="polite">
      <template v-if="!progress.storageOk">Progress cannot be saved in this browser, so it lasts until you close the tab.</template>
      <template v-else-if="done">Saved in this browser.</template>
    </span>
  </div>
</template>
