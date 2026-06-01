<script setup lang="ts">
const { t } = useI18n()
const { getPerformance } = useApi()
const { data: perf } = await useAsyncData('performance', () => getPerformance())

const verdictKey = computed(() => perf.value?.verdict_key || 'no_model')
const verdictClass = computed(() => (verdictKey.value === 'edge' ? 'verdict-edge' : 'verdict-no_edge'))
const pct = (x: number | null | undefined) => (x === null || x === undefined ? '—' : (x * 100).toFixed(0) + '%')
const num = (x: number | null | undefined, d = 3) => (x === null || x === undefined ? '—' : Number(x).toFixed(d))
const cal = computed(() => perf.value?.calibration || {})
</script>

<template>
  <div style="padding:14px;max-width:980px;margin:0 auto">
    <div class="card">
      <h2>{{ t('performance.title') }}</h2>
      <div v-if="!perf?.model_present">{{ t('performance.no_model') }}</div>
      <template v-else>
        <div class="kv"><span class="k">{{ t('performance.verdict') }}</span>
          <span class="v" :class="verdictClass">{{ t('verdict.' + verdictKey) }}</span></div>
        <div class="kv"><span class="k">{{ t('performance.events') }}</span><span class="v ltr-num">{{ perf.n_events }}</span></div>
        <div class="kv"><span class="k">{{ t('performance.win_base_rate') }}</span><span class="v ltr-num">{{ pct(perf.win_base_rate) }}</span></div>
        <div class="kv"><span class="k">{{ t('performance.oos_auc') }}</span><span class="v ltr-num">{{ num(perf.purged_cv?.auc) }}</span></div>
        <div class="kv"><span class="k">{{ t('performance.brier') }} ({{ t('performance.raw') }} → {{ t('performance.calibrated') }})</span>
          <span class="v ltr-num">{{ num(cal.brier_raw) }} → {{ num(cal.brier_calibrated) }}</span></div>
        <div class="kv"><span class="k">{{ t('performance.ece') }} ({{ t('performance.raw') }} → {{ t('performance.calibrated') }})</span>
          <span class="v ltr-num">{{ num(cal.ece_raw) }} → {{ num(cal.ece_calibrated) }}</span></div>

        <div class="disclaimer">{{ t('performance.disclaimer.' + (perf.disclaimer_key || 'no_proven_edge')) }}</div>
      </template>
    </div>

    <div v-if="perf?.model_present && cal.reliability?.length" class="card" style="margin-top:14px">
      <h2>{{ t('performance.reliability_title') }}</h2>
      <table class="rel">
        <thead><tr>
          <th>{{ t('performance.predicted') }}</th>
          <th>{{ t('performance.realized') }}</th>
          <th>{{ t('performance.count') }}</th>
          <th></th>
        </tr></thead>
        <tbody>
          <tr v-for="b in cal.reliability" :key="b.bin">
            <td class="ltr-num">{{ (b.p_mean * 100).toFixed(0) }}%</td>
            <td class="ltr-num">{{ (b.empirical * 100).toFixed(0) }}%</td>
            <td class="ltr-num">{{ b.count }}</td>
            <td style="width:50%">
              <div class="conf-bar" style="position:relative">
                <div :style="{ width: (b.p_mean * 100) + '%', background: 'var(--neutral)' }" />
                <div :style="{ width: (b.empirical * 100) + '%', background: 'var(--accent)', marginTop: '-8px' }" />
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
