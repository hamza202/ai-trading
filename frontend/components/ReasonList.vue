<script setup lang="ts">
defineProps<{ reasons: string[] }>()
const { t } = useI18n()
// Backend sends stable keys; we localize, falling back to the raw key if unknown.
const label = (key: string) => {
  const k = 'reason.' + key
  const v = t(k)
  return v === k ? key : v
}
</script>

<template>
  <div class="reasons">
    <span v-for="r in reasons" :key="r" class="chip">{{ label(r) }}</span>
    <span v-if="!reasons || reasons.length === 0" class="chip">—</span>
  </div>
</template>
