<script setup lang="ts">
// Per-engine alignment bars (0-100). TRANSPARENCY ONLY — these explain which kinds
// of evidence agree with the proposed side; they are NOT the probability.
const props = defineProps<{ factors: Record<string, number> | null | undefined }>()
const { t } = useI18n()

// Stable group order; labels localized via i18n.
const ORDER = ['trend', 'momentum', 'price_action', 'smc', 'liquidity', 'mtf']
const rows = computed(() =>
  ORDER.filter((g) => props.factors && g in props.factors).map((g) => ({
    key: g,
    value: Math.max(0, Math.min(100, Number(props.factors?.[g] ?? 0))),
  })),
)
const barColor = (v: number) =>
  v >= 67 ? 'var(--long)' : v >= 34 ? 'var(--accent)' : 'var(--neutral)'
</script>

<template>
  <div v-if="rows.length" class="factor-meter">
    <div v-for="r in rows" :key="r.key" class="factor-row">
      <span class="factor-label">{{ t('factor.' + r.key) }}</span>
      <div class="factor-track">
        <div class="factor-fill" :style="{ width: r.value + '%', background: barColor(r.value) }" />
      </div>
      <span class="factor-val ltr-num">{{ r.value }}</span>
    </div>
  </div>
</template>

<style scoped>
.factor-meter { display: flex; flex-direction: column; gap: 6px; }
.factor-row { display: grid; grid-template-columns: 140px 1fr 32px; align-items: center; gap: 8px; }
.factor-label { font-size: 12px; color: var(--muted); }
.factor-track { height: 8px; border-radius: 4px; background: var(--panel-2, #1c2230); overflow: hidden; }
.factor-fill { height: 100%; border-radius: 4px; transition: width .3s ease; }
.factor-val { font-size: 11px; color: var(--muted); text-align: end; }
</style>
