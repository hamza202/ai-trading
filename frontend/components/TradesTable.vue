<script setup lang="ts">
// Table of the last N strategy trades with entry/exit zones and win/loss outcome.
const props = defineProps<{ timeframe: string; mode: 'all' | 'taken'
  variant?: 'baseline' | 'llm_filtered'; refresh?: any }>()
const { t } = useI18n()
const { getTrades } = useApi()

const trades = ref<any[]>([])

const load = async () => {
  if (!import.meta.client) return
  try {
    const r = await getTrades(props.timeframe, 60, props.mode, props.variant || 'baseline')
    trades.value = (r.trades || []).slice().reverse()  // newest first
  } catch {
    trades.value = []
  }
}

onMounted(load)
watch(() => [props.timeframe, props.mode, props.variant, props.refresh], load)

const fmt = (n: number | null | undefined) => (n === null || n === undefined ? '—' : Number(n).toFixed(2))
const fmtTime = (s: number | null | undefined) =>
  s ? new Date(s * 1000).toISOString().replace('T', ' ').slice(0, 16) + 'Z' : '—'
const resultKey = (o: string) =>
  o === 'tp' ? 'win' : o === 'sl' ? 'loss' : o === 'open' ? 'open' : o === 'breakeven' ? 'breakeven' : 'timeout'
// in baseline view, a trade with filter_reasons is one the LLM filters would drop
const isDropped = (tr: any) => (props.variant !== 'llm_filtered') && tr.filter_reasons && tr.filter_reasons.length
</script>

<template>
  <div class="card">
    <h2>{{ t('trades.table_title') }} <span class="pill" style="font-size:12px">{{ timeframe }}</span></h2>
    <div v-if="!trades.length" style="color:var(--muted);padding:8px 0">{{ t('trades.none') }}</div>
    <table v-else class="rel trades">
      <thead>
        <tr>
          <th>{{ t('trades.col_time') }}</th>
          <th>{{ t('signal.direction') }}</th>
          <th>{{ t('trades.col_entry') }}</th>
          <th>{{ t('signal.stop_loss') }}</th>
          <th>TP1</th>
          <th>TP2</th>
          <th>TP3</th>
          <th>{{ t('signal.confidence') }}</th>
          <th>{{ t('trades.col_filter') }}</th>
          <th>{{ t('trades.col_result') }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(tr, i) in trades" :key="i" :class="{ faded: !tr.taken, dropped: isDropped(tr) }">
          <td class="ltr-num">{{ fmtTime(tr.t_entry) }}</td>
          <td :class="tr.side > 0 ? 'dir-long' : 'dir-short'">{{ t('direction.' + tr.direction) }}</td>
          <td class="ltr-num">{{ fmt(tr.entry_zone.low) }} – {{ fmt(tr.entry_zone.high) }}</td>
          <td class="ltr-num">{{ fmt(tr.sl) }}</td>
          <td class="ltr-num">{{ fmt(tr.tp1) }}</td>
          <td class="ltr-num">{{ fmt(tr.tp2) }}</td>
          <td class="ltr-num">{{ fmt(tr.tp3) }}</td>
          <td class="ltr-num">{{ tr.confidence }}%</td>
          <td>
            <template v-if="tr.filter_reasons && tr.filter_reasons.length">
              <span v-for="r in tr.filter_reasons" :key="r" class="chip">{{ t('trades.filter.' + r) }}</span>
            </template>
            <span v-else class="chip chip-ok">{{ t('trades.filter.kept') }}</span>
          </td>
          <td><span :class="'res res-' + resultKey(tr.outcome)">{{ t('trades.result.' + resultKey(tr.outcome)) }}</span></td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.chip { display: inline-block; font-size: 11px; padding: 1px 6px; border-radius: 6px;
  background: #3a2f1a; color: #f59e0b; margin: 1px; white-space: nowrap; }
.chip-ok { background: #14321f; color: #26a69a; }
tr.dropped { opacity: 0.5; }
.res-breakeven { color: #eab308; }
</style>
