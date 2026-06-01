<script setup lang="ts">
const props = defineProps<{ direction: string; confidence: number }>()
const { t } = useI18n()

const color = computed(() => {
  if (props.confidence >= 70) return 'var(--long)'
  if (props.confidence >= 55) return 'var(--accent)'
  return 'var(--neutral)'
})
</script>

<template>
  <div>
    <span class="badge" :class="direction">{{ t('direction.' + direction) }}</span>
    <div class="conf ltr-num" :style="{ color }">{{ confidence }}%</div>
    <div class="conf-bar"><div :style="{ width: confidence + '%', background: color }" /></div>
  </div>
</template>
