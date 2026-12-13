<script setup lang="ts">
// One sentence on the home page saying how big the book is. Computed at build time, so it never goes stale.
import { useData } from 'vitepress'
const { theme } = useData()
</script>

<template><span class="book-stats">{{ (theme as any).bookStats }}</span></template>
