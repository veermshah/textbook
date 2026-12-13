<script setup lang="ts">
// Links to the per-part PDF and EPUB files that the "offline" GitHub Actions workflow attaches to a release.
import { parts, partLabel, partId } from '../chapters'
const RELEASE = 'https://github.com/veermshah/textbook/releases/download/offline/'
</script>

<template>
  <table class="part-downloads">
    <thead><tr><th>Part</th><th>PDF</th><th>EPUB</th></tr></thead>
    <tbody>
      <tr v-for="(p, i) in parts" :key="partId(p)">
        <td>{{ partLabel(p, i) }}</td>
        <td><a :href="RELEASE + partId(p) + '.pdf'">PDF</a></td>
        <td><a :href="RELEASE + partId(p) + '.epub'">EPUB</a></td>
      </tr>
    </tbody>
  </table>
</template>
