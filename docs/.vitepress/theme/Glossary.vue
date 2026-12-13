<script setup lang="ts">
// Every term the book defines in bold ("A **heap** is ..."), collected at build time with the
// sentence that defines it and a link back to the section. See glossary() in book.ts.
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'
import terms from 'virtual:book-glossary'

const query = ref('')
const shown = computed(() => {
  const q = query.value.trim().toLowerCase()
  return q ? terms.filter((t) => t.term.toLowerCase().includes(q)) : terms
})
const groups = computed(() => {
  const out = new Map<string, typeof terms>()
  for (const t of shown.value) {
    const first = t.term[0].toUpperCase()
    const letter = /[A-Z]/.test(first) ? first : '#'
    if (!out.has(letter)) out.set(letter, [])
    out.get(letter)!.push(t)
  }
  return [...out.entries()].sort(([a], [b]) => a.localeCompare(b))
})
</script>

<template>
  <div class="glossary">
    <p class="glossary-tools">
      <input v-model="query" type="search" placeholder="Filter terms" aria-label="Filter glossary terms" />
      <span>{{ shown.length.toLocaleString('en-US') }} of {{ terms.length.toLocaleString('en-US') }} terms</span>
    </p>
    <nav v-if="!query" class="glossary-letters" aria-label="Jump to a letter">
      <a v-for="[letter] in groups" :key="letter" :href="'#glossary-' + letter">{{ letter }}</a>
    </nav>
    <section v-for="[letter, list] in groups" :key="letter">
      <h2 :id="'glossary-' + letter">{{ letter }}</h2>
      <dl>
        <template v-for="t in list" :key="t.term + t.path">
          <dt>{{ t.term }}</dt>
          <dd>
            <span v-html="t.html" />
            <a class="glossary-source" :href="withBase('/' + t.path) + (t.anchor ? '#' + t.anchor : '')">{{ t.chapter }}</a>
          </dd>
        </template>
      </dl>
    </section>
  </div>
</template>
