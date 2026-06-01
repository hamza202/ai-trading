<script setup lang="ts">
const { t } = useI18n()

const timeframe = ref('1h')
const signal = ref<any | null>(null)
const candleMsg = ref<any | null>(null)
const tradesMode = ref<'all' | 'taken'>('all')  // chart trade overlay: setups vs gate-passed
const candleStyle = ref<'japanese' | 'heikin'>('japanese')  // chart candle rendering
const variant = ref<'baseline' | 'llm_filtered'>('baseline')  // baseline vs round-19 LLM mods

// Everything on this page is live data. The stream sends an initial snapshot
// (candles + signal) the moment it connects, then incremental updates — so we
// drive both the chart and the signal panel from it rather than fetching on the
// server (which also avoids a 404 for timeframes whose history is created lazily
// on first subscribe). Client-only: the chart needs the DOM.
if (import.meta.client) {
  // Clear stale state on switch so the panel never shows another timeframe's
  // signal; the new connection's snapshot repopulates it immediately.
  watch(timeframe, () => { signal.value = null; candleMsg.value = null })
  useStream(timeframe, (msg) => {
    if (msg.type === 'signal') signal.value = msg
    else if (msg.type === 'candles') candleMsg.value = msg
  })
}
</script>

<template>
  <div class="content">
    <div class="card">
      <h2>
        XAUUSD
        <select v-model="timeframe" class="pill" style="margin-inline-start:10px">
          <option v-for="tf in ['1m','5m','15m','1h','4h']" :key="tf" :value="tf">{{ tf }}</option>
        </select>
        <span class="seg" style="margin-inline-start:10px">
          <button class="seg-btn" :class="{ on: tradesMode === 'all' }" @click="tradesMode = 'all'">{{ t('trades.all') }}</button>
          <button class="seg-btn" :class="{ on: tradesMode === 'taken' }" @click="tradesMode = 'taken'">{{ t('trades.taken') }}</button>
        </span>
        <span class="seg" style="margin-inline-start:10px">
          <button class="seg-btn" :class="{ on: candleStyle === 'japanese' }" @click="candleStyle = 'japanese'">{{ t('chart.japanese') }}</button>
          <button class="seg-btn" :class="{ on: candleStyle === 'heikin' }" @click="candleStyle = 'heikin'">{{ t('chart.heikin') }}</button>
        </span>
        <span class="seg" style="margin-inline-start:10px">
          <button class="seg-btn" :class="{ on: variant === 'baseline' }" @click="variant = 'baseline'">{{ t('trades.variant.baseline') }}</button>
          <button class="seg-btn" :class="{ on: variant === 'llm_filtered' }" @click="variant = 'llm_filtered'">{{ t('trades.variant.llm_filtered') }}</button>
        </span>
      </h2>
      <ClientOnly>
        <PriceChart :candle-msg="candleMsg" :signal="signal" :timeframe="timeframe" :trades-mode="tradesMode" :candle-style="candleStyle" :variant="variant" />
        <template #fallback><div class="chart-wrap" /></template>
      </ClientOnly>
    </div>
    <SignalPanel :signal="signal" />
  </div>
  <ClientOnly>
    <TradesTable :timeframe="timeframe" :mode="tradesMode" :variant="variant" :refresh="signal" />
  </ClientOnly>
</template>
