<script setup lang="ts">
// One outline per part: chapters in book order, indented under the chapters they build on, with a
// line from each prerequisite to the chapters that need it. Built from each chapter's
// "Where this fits" links (prereqMap in book.ts). Filled dots are chapters you have read; stars are
// chapters you marked "I can explain this".
import { onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import parts from 'virtual:book-map'
import { progress, initProgress } from './progress'

const ROW = 32
const STEP = 22
const X0 = 9
// Progress is applied only after mounting, so the first client render matches the server-rendered page.
const ready = ref(false)
onMounted(() => { initProgress(); ready.value = true })

const state = (path: string) => (!ready.value || !progress.loaded ? '' : path in progress.explain ? 'explain' : path in progress.done ? 'done' : '')
const x = (depth: number) => X0 + depth * STEP
const y = (row: number) => row * ROW + ROW / 2
/** Down from the prerequisite, then across to the chapter that needs it. */
function edge(part: (typeof parts)[number], [from, to]: [number, number]) {
  const a = part.nodes[from]
  const b = part.nodes[to]
  return `M${x(a.depth)} ${y(from) + 6} V${y(to) - 6} Q${x(a.depth)} ${y(to)} ${x(a.depth) + 6} ${y(to)} H${x(b.depth) - 7}`
}
const width = (part: (typeof parts)[number]) => X0 * 2 + Math.max(...part.nodes.map((n) => n.depth)) * STEP
</script>

<template>
  <div class="prereq-map">
    <p class="prereq-legend">
      <span class="prereq-dot" /> not read
      <span class="prereq-dot done" /> read
      <span class="prereq-dot explain" /> can explain
    </p>
    <section v-for="part in parts" :key="part.id">
      <h2 :id="'map-' + part.id">{{ part.title }}</h2>
      <div class="prereq-part" :style="{ height: part.nodes.length * ROW + 'px' }">
        <svg :width="width(part)" :height="part.nodes.length * ROW" aria-hidden="true">
          <path v-for="(e, i) in part.edges" :key="i" :d="edge(part, e)" fill="none" stroke="currentColor" stroke-width="1.2" opacity="0.35" />
        </svg>
        <a
          v-for="(n, row) in part.nodes" :key="n.path" class="prereq-row" :class="state(n.path)" :href="withBase('/' + n.path)"
          :style="{ top: row * ROW + 'px', paddingLeft: x(n.depth) + 12 + 'px', height: ROW + 'px', lineHeight: ROW + 'px' }"
        ><span class="prereq-dot" :class="state(n.path)" :style="{ left: x(n.depth) - 5 + 'px' }" />{{ n.title }}</a>
      </div>
      <details v-if="part.outside.length" class="details custom-block">
        <summary>Prerequisites from other parts ({{ part.outside.length }})</summary>
        <ul>
          <li v-for="o in part.outside" :key="o.path">
            <a :href="withBase('/' + o.path)">{{ o.title }}</a> builds on
            <template v-for="(n, i) in o.needs" :key="n.path"><span v-if="i">, </span><a :href="withBase('/' + n.path)">{{ n.title }}</a></template>
          </li>
        </ul>
      </details>
      <p v-if="part.unanchored.length" class="prereq-unanchored">
        No earlier chapter named as a prerequisite:
        <template v-for="(n, i) in part.unanchored" :key="n.path"><span v-if="i">, </span><a :href="withBase('/' + n.path)">{{ n.title }}</a></template>
      </p>
    </section>
  </div>
</template>
