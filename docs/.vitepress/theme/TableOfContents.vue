<script setup lang="ts">
import { withBase } from 'vitepress'
import { parts } from '../chapters'
</script>

<template>
  <div class="book-toc">
    <section v-for="p in parts" :key="p.dir">
      <h3>{{ p.title }}</h3>
      <p class="blurb">{{ p.blurb }}</p>
      <ol>
        <li v-for="c in p.chapters" :key="c.slug">
          <a :href="withBase(`/${p.dir}/${c.slug}`)">{{ c.title }}</a>
          <span v-if="c.status !== 'complete'" class="pill" :class="c.status">{{ c.status === 'draft' ? 'Draft' : 'Outline' }}</span>
        </li>
      </ol>
    </section>
  </div>
</template>
