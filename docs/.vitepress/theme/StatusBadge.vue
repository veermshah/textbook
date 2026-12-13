<script setup lang="ts">
defineProps<{ status: 'draft' | 'outline' }>()
</script>

<template>
  <p class="status-note" :class="status">
    <strong>{{ status === 'draft' ? 'Draft' : 'Outline' }}.</strong>
    <template v-if="status === 'draft'">
      This chapter is correct as far as it goes but still thin. It will be expanded.
    </template>
    <template v-else>
      This chapter is a placeholder. Only the planned topics are listed for now.
    </template>
  </p>
</template>
