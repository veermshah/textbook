<script setup lang="ts">
// What changed in the book, read from git history at build time. See changelog() in book.ts.
import { withBase } from 'vitepress'
import changes from 'virtual:book-changelog'

const date = (iso: string) => new Date(iso + 'T12:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' })
</script>

<template>
  <div class="changelog">
    <p v-if="!changes.length">The history is not available in this build.</p>
    <article v-for="c in changes" :id="c.hash" :key="c.hash">
      <h3>{{ c.subject }}</h3>
      <p class="changelog-meta">
        <time :datetime="c.date">{{ date(c.date) }}</time>
        <template v-if="c.changed"> · {{ c.changed }} existing chapter{{ c.changed === 1 ? '' : 's' }} updated</template>
      </p>
      <ul v-if="c.added.length">
        <li v-for="a in c.added" :key="a.path"><a :href="withBase('/' + a.path)">{{ a.title }}</a> <span class="changelog-new">new</span></li>
      </ul>
    </article>
  </div>
</template>
