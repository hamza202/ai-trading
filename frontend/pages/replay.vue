<script setup lang="ts">
// Replay & Backtest: historical, causal strategy outcomes. Equity is in R-multiples,
// GROSS of costs (the cost-aware OOS verdict lives on the Performance page). This page
// compares the BASELINE strategy against the round-19 LLM modifications (T1–T5) side by
// side so the difference is visible. Numbers stay LTR for readability in both locales.
const { t } = useI18n()
const { getBacktestSummary } = useApi()

const timeframe = ref('5m')
const mode = ref<'all' | 'taken'>('all')
const base = ref<any | null>(null)
const llm = ref<any | null>(null)
const loading = ref(false)

const load = async () => {
  loading.value = true
  try {
    const [b, l] = await Promise.all([
      getBacktestSummary(timeframe.value, mode.value, 'baseline'),
      getBacktestSummary(timeframe.value, mode.value, 'llm_filtered'),
    ])
    base.value = b; llm.value = l
  } catch (e) {
    console.error('backtest summary failed', e)
    base.value = null; llm.value = null
  } finally {
    loading.value = false
  }
}

onMounted(load)
watch([timeframe, mode], load)

const fmt = (n: number | null | undefined, d = 2) =>
  n === null || n === undefined ? '—' : Number(n).toFixed(d)
const pct = (n: number | null | undefined) =>
  n === null || n === undefined ? '—' : (Number(n) * 100).toFixed(1) + '%'

// Metric rows for the comparison table.
const rows = computed(() => {
  const b = base.value, l = llm.value
  if (!b || !l) return []
  return [
    { k: t('replay.n_trades'), b: b.n_closed, l: l.n_closed },
    { k: t('replay.win_rate'), b: pct(b.win_rate), l: pct(l.win_rate) },
    { k: t('replay.avg_rr'), b: fmt(b.avg_rr) + 'R', l: fmt(l.avg_rr) + 'R' },
    { k: t('replay.expectancy'), b: fmt(b.expectancy_r, 3) + 'R', l: fmt(l.expectancy_r, 3) + 'R',
      pos: [b.expectancy_r, l.expectancy_r] },
    { k: t('replay.net_total'), b: fmt(b.net_total_r, 2) + 'R', l: fmt(l.net_total_r, 2) + 'R',
      pos: [b.net_total_r, l.net_total_r] },
    { k: t('replay.wins') + ' / ' + t('replay.losses') + ' / ' + t('replay.open'),
      b: `${b.wins} / ${b.losses} / ${b.open}`, l: `${l.wins} / ${l.losses} / ${l.open}` },
  ]
})

// Dual equity curve: baseline + LLM-filtered on a shared scale.
const W = 720, H = 220, PAD = 8
const curves = computed(() => {
  const be = base.value?.equity || [], le = llm.value?.equity || []
  if (be.length < 2 && le.length < 2) return null
  const all = [...be.map((p: any) => p.r), ...le.map((p: any) => p.r), 0]
  const lo = Math.min(...all), hi = Math.max(...all), span = (hi - lo) || 1
  const poly = (eq: any[]) => {
    if (eq.length < 2) return ''
    const x = (i: number) => PAD + (i / (eq.length - 1)) * (W - 2 * PAD)
    const y = (r: number) => PAD + (1 - (r - lo) / span) * (H - 2 * PAD)
    return eq.map((p: any, i: number) => `${x(i).toFixed(1)},${y(p.r).toFixed(1)}`).join(' ')
  }
  const zeroY = (PAD + (1 - (0 - lo) / span) * (H - 2 * PAD)).toFixed(1)
  return { base: poly(be), llm: poly(le), zeroY }
})
</script>

<template>
  <div class="content">
    <div class="card" style="grid-column:1/-1">
      <h2>{{ t('replay.compare_title') }}</h2>
      <div style="color:var(--muted);font-size:13px;margin-bottom:10px">{{ t('replay.subtitle') }}</div>

      <div style="display:flex;gap:10px;align-items:center;margin-bottom:14px;flex-wrap:wrap">
        <select v-model="timeframe" class="pill">
          <option v-for="tf in ['1m','5m','15m','1h','4h']" :key="tf" :value="tf">{{ tf }}</option>
        </select>
        <span class="seg">
          <button class="seg-btn" :class="{ on: mode === 'all' }" @click="mode = 'all'">{{ t('replay.mode_all') }}</button>
          <button class="seg-btn" :class="{ on: mode === 'taken' }" @click="mode = 'taken'">{{ t('replay.mode_taken') }}</button>
        </span>
      </div>

      <div v-if="loading">{{ t('replay.loading') }}</div>
      <div v-else-if="!base || !base.n_closed">{{ t('replay.empty') }}</div>
      <template v-else>
        <table class="cmp">
          <thead>
            <tr>
              <th>{{ t('replay.col_metric') }}</th>
              <th>{{ t('replay.variant_baseline') }}</th>
              <th class="hl">{{ t('replay.variant_filtered') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(r, i) in rows" :key="i">
              <td class="mk">{{ r.k }}</td>
              <td class="ltr-num" :class="r.pos ? (r.pos[0] > 0 ? 'pos' : 'neg') : ''">{{ r.b }}</td>
              <td class="ltr-num hl" :class="r.pos ? (r.pos[1] > 0 ? 'pos' : 'neg') : ''">{{ r.l }}</td>
            </tr>
          </tbody>
        </table>

        <div style="margin-top:18px">
          <div class="k" style="color:var(--muted);margin-bottom:6px">
            {{ t('replay.equity_title') }}
            <span style="color:#5b8def">— {{ t('replay.variant_baseline') }}</span>
            <span style="color:#26a69a"> · {{ t('replay.variant_filtered') }}</span>
          </div>
          <svg v-if="curves" :viewBox="`0 0 ${W} ${H}`" class="equity" preserveAspectRatio="none">
            <line :x1="PAD" :x2="W - PAD" :y1="curves.zeroY" :y2="curves.zeroY" stroke="#3a3f4a" stroke-dasharray="4 3" />
            <polyline v-if="curves.base" :points="curves.base" fill="none" stroke="#5b8def" stroke-width="1.5" />
            <polyline v-if="curves.llm" :points="curves.llm" fill="none" stroke="#26a69a" stroke-width="1.5" />
          </svg>
        </div>

        <div class="disclaimer">{{ t('replay.llm_note') }}</div>
        <div class="disclaimer">{{ t('replay.disclaimer') }}</div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.cmp { width: 100%; border-collapse: collapse; }
.cmp th, .cmp td { text-align: start; padding: 9px 12px; border-bottom: 1px solid var(--border, #232838); }
.cmp th { font-size: 12px; color: var(--muted); font-weight: 600; }
.cmp td.mk { color: var(--muted); font-size: 13px; }
.cmp td { font-size: 16px; font-weight: 600; }
.cmp .hl { background: rgba(38, 166, 154, 0.06); }
.cmp .pos { color: var(--long, #26a69a); }
.cmp .neg { color: var(--short, #ef5350); }
.equity { width: 100%; height: 220px; background: #131722; border-radius: 8px; }
.disclaimer { margin-top: 12px; font-size: 12px; color: var(--muted); font-style: italic; }
</style>
