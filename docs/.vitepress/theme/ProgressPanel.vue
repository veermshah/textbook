<script setup lang="ts">
import { computed, ref, nextTick } from 'vue'
import { parts, partId } from '../chapters'
import { progress, snapshot, importProgress, resetProgress } from './progress'

const rows = computed(() =>
  parts.map((p) => {
    const total = p.chapters.length
    const done = progress.loaded ? p.chapters.filter((c) => `${p.dir}/${c.slug}` in progress.done).length : 0
    return { dir: partId(p), label: p.title, total, done }
  }),
)
const totals = computed(() => rows.value.reduce((a, r) => ({ done: a.done + r.done, total: a.total + r.total }), { done: 0, total: 0 }))
const pct = (d: number, t: number) => (t ? Math.round((100 * d) / t) : 0)

const status = ref('')
const confirming = ref(false)
const fileInput = ref<HTMLInputElement | null>(null)
const resetButton = ref<HTMLButtonElement | null>(null)
const confirmButton = ref<HTMLButtonElement | null>(null)

function exportFile() {
  try {
    const data = { ...snapshot(), exported: new Date().toISOString() }
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `field-guide-progress-${new Date().toISOString().slice(0, 10)}.json`
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
    status.value = 'Progress file downloaded.'
  } catch {
    status.value = 'Could not create the file in this browser.'
  }
}

function pickFile() {
  status.value = ''
  fileInput.value?.click()
}

async function onFile(e: Event) {
  const input = e.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  if (file.size > 1_000_000) { status.value = 'That file is too large to be a progress file.'; return }
  try {
    const result = importProgress(await file.text())
    status.value = result.ok
      ? `Imported. ${result.added} ${result.added === 1 ? 'chapter' : 'chapters'} added.`
      : 'That file is not a progress file from this book.'
  } catch {
    status.value = 'Could not read that file.'
  }
}

async function askReset() {
  confirming.value = true
  status.value = ''
  await nextTick()
  confirmButton.value?.focus()
}
async function cancelReset() {
  confirming.value = false
  await nextTick()
  resetButton.value?.focus()
}
async function doReset() {
  resetProgress()
  confirming.value = false
  status.value = 'Progress reset.'
  await nextTick()
  resetButton.value?.focus()
}
</script>

<template>
  <section v-if="progress.loaded" class="progress-panel vp-doc" aria-labelledby="your-progress">
    <h2 id="your-progress" tabindex="-1">
      Your progress
      <a class="header-anchor" href="#your-progress" aria-label="Permalink to Your progress">&#8203;</a>
    </h2>
    <div class="progress-overall">
      <p class="progress-overall-count"><strong>{{ totals.done }} of {{ totals.total }}</strong> chapters done</p>
      <span
        class="progress-bar"
        role="progressbar"
        aria-label="Chapters done in the whole book"
        :aria-valuenow="totals.done"
        aria-valuemin="0"
        :aria-valuemax="totals.total"
      ><span :style="{ width: pct(totals.done, totals.total) + '%' }" /></span>
    </div>
    <ul class="progress-parts">
      <li v-for="r in rows" :key="r.dir">
        <div class="progress-part-row">
          <a :href="'#' + r.dir">{{ r.label }}</a>
          <span class="progress-count">{{ r.done }} of {{ r.total }}</span>
        </div>
        <span class="progress-bar" aria-hidden="true"><span :style="{ width: pct(r.done, r.total) + '%' }" /></span>
      </li>
    </ul>
    <p class="progress-note">
      Progress is kept only in this browser and is never sent anywhere.
      <template v-if="!progress.storageOk">This browser blocks storage, so it lasts until you close the tab.</template>
      To move it to another browser, export a file here and import it there.
    </p>
    <div class="progress-actions">
      <button type="button" class="progress-action" @click="exportFile">Export progress</button>
      <button type="button" class="progress-action" @click="pickFile">Import progress</button>
      <input ref="fileInput" class="progress-file" type="file" accept="application/json,.json" tabindex="-1" aria-hidden="true" @change="onFile" />
      <button v-if="!confirming" ref="resetButton" type="button" class="progress-action quiet" @click="askReset">Reset</button>
      <span v-else class="progress-confirm" role="group" aria-label="Confirm reset">
        <span>Erase all progress in this browser?</span>
        <button ref="confirmButton" type="button" class="progress-action danger" @click="doReset">Yes, reset</button>
        <button type="button" class="progress-action" @click="cancelReset">Cancel</button>
      </span>
    </div>
    <p class="progress-status" role="status" aria-live="polite">{{ status }}</p>
  </section>
</template>
