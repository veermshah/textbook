<script setup lang="ts">
// Every source the book points to, grouped by part and chapter. Collected at build time from each
// chapter's "Further reading" section and from the external links in its text (sources() in book.ts).
import { computed, ref } from 'vue'
import { withBase } from 'vitepress'
import data from 'virtual:book-sources'

const query = ref('')
const strip = (html: string) => html.replace(/<[^>]+>/g, ' ')
const parts = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return data.parts
  return data.parts
    .map((p) => ({
      title: p.title,
      chapters: p.chapters
        .map((c) => (c.title.toLowerCase().includes(q) ? c : {
          ...c,
          items: c.items.filter((i) => strip(i).toLowerCase().includes(q)),
          cited: c.cited.filter((x) => (x.text + ' ' + x.url).toLowerCase().includes(q)),
        }))
        .filter((c) => c.items.length || c.cited.length),
    }))
    .filter((p) => p.chapters.length)
})
const shown = computed(() => parts.value.reduce((n, p) => n + p.chapters.reduce((m, c) => m + c.items.length + c.cited.length, 0), 0))
const host = (url: string) => { try { return new URL(url).hostname.replace(/^www\./, '') } catch { return url } }
</script>

<template>
  <div class="sources">
    <p class="glossary-tools">
      <input v-model="query" type="search" placeholder="Filter by title, author or site" aria-label="Filter sources" />
      <span>{{ shown.toLocaleString('en-US') }} of {{ data.entries.toLocaleString('en-US') }} entries</span>
    </p>
    <section v-for="p in parts" :key="p.title">
      <h2 :id="'sources-' + p.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')">{{ p.title }}</h2>
      <div v-for="c in p.chapters" :key="c.path" class="sources-chapter">
        <h3><a :href="withBase('/' + c.path)">{{ c.title }}</a></h3>
        <ul v-if="c.items.length">
          <li v-for="(item, i) in c.items" :key="i" v-html="item" />
        </ul>
        <p v-if="c.cited.length" class="sources-cited">
          <span class="chapter-meta-label">Also linked in the text</span>
          <template v-for="(x, i) in c.cited" :key="x.url"><span v-if="i">; </span><a :href="x.url" target="_blank" rel="noreferrer">{{ x.text }}</a> <span class="sources-host">({{ host(x.url) }})</span></template>
        </p>
      </div>
    </section>
  </div>
</template>
