<script setup lang="ts">
const props = defineProps<{ signal: any | null }>()
const { t } = useI18n()

const fmt = (n: number | null | undefined) =>
  n === null || n === undefined ? '—' : Number(n).toFixed(2)
const fmtPct = (n: number | null | undefined) =>
  n === null || n === undefined ? '—' : (Number(n) * 100).toFixed(1) + '%'
const fmtR = (n: number | null | undefined) =>
  n === null || n === undefined ? '—' : (Number(n) >= 0 ? '+' : '') + Number(n).toFixed(2) + 'R'
const fmtTime = (s: string | null | undefined) =>
  s ? new Date(s).toISOString().replace('T', ' ').slice(0, 16) + 'Z' : '—'
const actionable = computed(() => props.signal && props.signal.direction !== 'NO_TRADE')
</script>

<template>
  <div class="card">
    <h2>{{ t('signal.title') }}</h2>
    <div v-if="!signal">{{ t('signal.loading') }}</div>
    <template v-else>
      <ConfidenceBadge :direction="signal.direction" :confidence="signal.confidence" />
      <div class="calib-note">{{ t('signal.calibrated_note') }}</div>

      <div style="margin-top:12px">
        <div class="kv"><span class="k">{{ t('signal.timeframe') }}</span><span class="v ltr-num">{{ signal.timeframe }}</span></div>
        <div class="kv"><span class="k">{{ t('signal.regime') }}</span><span class="v">{{ t('regime.' + signal.regime) }}</span></div>
        <div class="kv" v-if="signal.session"><span class="k">{{ t('signal.session') }}</span>
          <span class="v">{{ t('session.' + (signal.session || 'none')) }}</span></div>
        <div class="kv" v-if="signal.strategy"><span class="k">{{ t('signal.strategy') }}</span>
          <span class="v">{{ t('strategy.' + signal.strategy) }}</span></div>
        <div class="kv"><span class="k">{{ t('signal.market_safety') }}</span>
          <span class="v"><span class="safety-badge" :class="signal.market_safety">{{ t('safety.' + (signal.market_safety || 'safe')) }}</span></span></div>
        <div class="kv"><span class="k">{{ t('signal.status') }}</span><span class="v">{{ t('status.' + signal.status) }}</span></div>

        <template v-if="actionable">
          <div class="kv"><span class="k">{{ t('signal.entry_zone') }}</span>
            <span class="v ltr-num">{{ fmt(signal.entry_zone?.low) }} – {{ fmt(signal.entry_zone?.high) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.entry_safe') }}</span><span class="v ltr-num">{{ fmt(signal.entry_safe) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.entry_aggressive') }}</span><span class="v ltr-num">{{ fmt(signal.entry_aggressive) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.stop_loss') }}</span><span class="v ltr-num">{{ fmt(signal.sl) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.take_profit_1') }}</span><span class="v ltr-num">{{ fmt(signal.tp1) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.take_profit_2') }}</span><span class="v ltr-num">{{ fmt(signal.tp2) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.take_profit_3') }}</span><span class="v ltr-num">{{ fmt(signal.tp3) }}</span></div>
          <div class="kv"><span class="k">{{ t('signal.risk_reward') }}</span>
            <span class="v ltr-num">{{ fmt(signal.risk_reward?.to_tp1) }}R / {{ fmt(signal.risk_reward?.to_tp2) }}R / {{ fmt(signal.risk_reward?.to_tp3) }}R</span></div>
          <div class="kv"><span class="k">{{ t('signal.rr_best_case') }}</span>
            <span class="v ltr-num">{{ fmt(signal.risk_reward?.to_tp1_safe) }}R</span></div>

          <div class="honest-block">
            <div class="kv"><span class="k">{{ t('signal.breakeven_win_rate') }}</span>
              <span class="v ltr-num">{{ fmtPct(signal.breakeven_win_rate) }}</span></div>
            <div class="kv"><span class="k">{{ t('signal.expected_r') }}</span>
              <span class="v ltr-num" :class="{ pos: (signal.expected_r ?? 0) > 0, neg: (signal.expected_r ?? 0) < 0 }">{{ fmtR(signal.expected_r) }}</span></div>
            <div class="honest-note">{{ t('signal.honest_note') }}</div>
          </div>
        </template>

        <div class="kv"><span class="k">{{ t('signal.valid_until') }}</span><span class="v ltr-num">{{ fmtTime(signal.valid_until) }}</span></div>
        <div class="kv"><span class="k">{{ t('signal.generated_at') }}</span><span class="v ltr-num">{{ fmtTime(signal.generated_at) }}</span></div>
      </div>

      <div v-if="actionable && signal.factors && Object.keys(signal.factors).length" style="margin-top:12px">
        <div class="k" style="color:var(--muted);margin-bottom:6px">{{ t('signal.factors_title') }}</div>
        <FactorMeter :factors="signal.factors" />
      </div>

      <div style="margin-top:12px">
        <div class="k" style="color:var(--muted);margin-bottom:6px">{{ t('signal.reasons') }}</div>
        <ReasonList :reasons="signal.reason || []" />
      </div>

      <div class="kv" style="margin-top:10px">
        <span class="k">{{ t('signal.no_repaint') }}</span>
        <span class="v ltr-num" style="font-size:11px;color:var(--muted)">{{ signal.no_repaint_hash }}</span>
      </div>
    </template>
  </div>
</template>

<style scoped>
.calib-note { margin-top: 6px; font-size: 11px; color: var(--muted); font-style: italic; }
.honest-block { margin-top: 8px; padding: 8px 10px; border: 1px dashed var(--border, #2a2e39); border-radius: 8px; }
.honest-note { margin-top: 4px; font-size: 11px; color: var(--muted); font-style: italic; }
.v.pos { color: var(--long, #26a69a); }
.v.neg { color: var(--short, #ef5350); }
.safety-badge { padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 600; }
.safety-badge.safe { background: rgba(38,166,154,.18); color: var(--long, #26a69a); }
.safety-badge.caution { background: rgba(245,158,11,.18); color: #f59e0b; }
.safety-badge.danger { background: rgba(239,83,80,.18); color: var(--short, #ef5350); }
</style>
