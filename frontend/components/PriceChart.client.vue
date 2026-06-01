<script setup lang="ts">
// Client-only (".client" suffix): Lightweight Charts needs the DOM.
import { createChart, ColorType } from 'lightweight-charts'
import { TradesOverlay } from '~/utils/tradePrimitive'

const props = defineProps<{
  candleMsg: any | null
  signal: any | null
  timeframe: string
  tradesMode: 'all' | 'taken'
  candleStyle?: 'japanese' | 'heikin'
  variant?: 'baseline' | 'llm_filtered'
}>()

// Heikin-Ashi transform for DISPLAY only. `bars` stays real (Japanese) OHLC — the source
// of truth for trades, levels and prices — so entry/SL/TP overlays always show real prices.
const toHA = (arr: any[]): any[] => {
  const out: any[] = []
  let pO: number | null = null, pC = 0
  for (const b of arr) {
    const haClose = (b.open + b.high + b.low + b.close) / 4
    const haOpen = pO === null ? (b.open + b.close) / 2 : (pO + pC) / 2
    out.push({ time: b.time, open: haOpen, close: haClose,
               high: Math.max(b.high, haOpen, haClose), low: Math.min(b.low, haOpen, haClose) })
    pO = haOpen; pC = haClose
  }
  return out
}
const displayBars = () => (props.candleStyle === 'heikin' ? toHA(bars) : bars)
const paint = () => series?.setData(displayBars())
const { getCandles, getTrades } = useApi()

const el = ref<HTMLElement | null>(null)
let chart: any = null
let series: any = null

// Canonical ascending bar array — the single source of truth for the series.
let bars: any[] = []
let loadingOlder = false
let hasMoreHistory = true

// Trade overlay state.
let overlay: TradesOverlay | null = null  // draws entry-zone boxes + SL/TP lines+labels
let tradesLoading = false
let tradesGen = 0             // bumped on tf/mode change to drop stale async draws

const HISTORY_PAGE = 500

// -- candle data ---------------------------------------------------------- //
const resetData = (incoming: any[]) => {
  bars = [...incoming]
  hasMoreHistory = true
  clearTrades()  // drop stale markers before the replaced data renders
  paint()
  chart?.timeScale().fitContent()
}

const applyLive = (incoming: any[]) => {
  // series.update() appends a newer bar or updates the last in place — closed
  // history is never repainted. In Heikin-Ashi mode a bar depends on the previous
  // HA bar, so we repaint the (transformed) series rather than update one bar.
  let changed = false
  const ha = props.candleStyle === 'heikin'
  for (const b of incoming) {
    const last = bars[bars.length - 1]
    if (!last || b.time > last.time) { bars.push(b); changed = true; if (!ha) series.update(b) }
    else if (b.time === last.time) { bars[bars.length - 1] = b; changed = true; if (!ha) series.update(b) }
  }
  if (changed && ha) paint()
}

const onCandleMsg = (msg: any) => {
  if (!series || !msg || !Array.isArray(msg.bars)) return
  if (msg.reset) { resetData(msg.bars); refreshTrades() }
  else applyLive(msg.bars)
}

const loadOlder = async () => {
  if (loadingOlder || !hasMoreHistory || bars.length === 0) return
  loadingOlder = true
  try {
    const before = bars[0].time
    const res = await getCandles(props.timeframe, HISTORY_PAGE, before)
    const older = (res.candles || []).filter((b: any) => b.time < before)
    if (older.length === 0) { hasMoreHistory = false; return }
    if (older.length < HISTORY_PAGE) hasMoreHistory = false
    const range = chart.timeScale().getVisibleLogicalRange()
    bars = [...older, ...bars]
    paint()
    if (range) {
      chart.timeScale().setVisibleLogicalRange({
        from: range.from + older.length, to: range.to + older.length,
      })
    }
  } catch (e) {
    console.error('loadOlder failed', e)
  } finally {
    loadingOlder = false
  }
}

// Page history backwards until the oldest loaded bar covers `target` (epoch s),
// so a (possibly old) taken trade's markers actually render. Bounded.
const loadBackTo = async (target: number) => {
  let guard = 0
  while (bars.length && bars[0].time > target && hasMoreHistory && guard < 60) {
    const before = bars[0].time
    const res = await getCandles(props.timeframe, HISTORY_PAGE, before)
    const older = (res.candles || []).filter((b: any) => b.time < before)
    if (older.length === 0) { hasMoreHistory = false; break }
    if (older.length < HISTORY_PAGE) hasMoreHistory = false
    bars = [...older, ...bars]
    guard++
  }
  series.setData(bars)
}

// -- trade overlay -------------------------------------------------------- //
const clearTrades = () => {
  overlay?.setTrades([])
  series?.setMarkers([])
}

const drawTrades = (trades: any[]) => {
  if (!series || bars.length === 0) { clearTrades(); return }
  // A candlestick marker MUST land on an existing data point — a time merely
  // "within range" (e.g. inside a weekend gap) makes Lightweight Charts throw
  // "Value is null" on every frame. Gate every marker on the real bar times.
  const barTimes = new Set<number>(bars.map((b) => b.time))
  const hi = bars[bars.length - 1].time
  const markers: any[] = []
  const overlayTrades: any[] = []
  for (const tr of trades) {
    if (!barTimes.has(tr.t_entry)) continue  // entry bar not loaded → skip trade
    const long = tr.side > 0
    // In baseline view, amber-mark the trades the LLM filters (T1/T2/T3/A2) would DROP,
    // so the cut is visible on the chart. In llm_filtered view only kept trades arrive.
    const dropped = props.variant === 'baseline' && tr.filter_reasons && tr.filter_reasons.length
    // Entry marker: arrow with calibrated confidence (gray = setup not taken; amber = filtered).
    markers.push({
      time: tr.t_entry,
      position: long ? 'belowBar' : 'aboveBar',
      color: dropped ? '#d97706' : (tr.taken ? (long ? '#26a69a' : '#ef5350') : '#6b7280'),
      shape: long ? 'arrowUp' : 'arrowDown',
      text: `${tr.confidence}%`,
    })
    // Exit marker: where the trade closed and how (TP win / SL loss / timeout).
    if (tr.t_exit && barTimes.has(tr.t_exit)) {
      const win = tr.outcome === 'tp'
      const loss = tr.outcome === 'sl'
      const be = tr.outcome === 'breakeven'
      markers.push({
        time: tr.t_exit,
        position: long ? 'aboveBar' : 'belowBar',
        color: win ? '#26a69a' : loss ? '#ef5350' : be ? '#eab308' : '#9ca3af',
        shape: 'circle',
        text: win ? 'TP✓' : loss ? 'SL✗' : be ? 'BE' : 'exit',
      })
    }
    // Entry-zone box + SL/TP1/TP2 lines are drawn by the overlay primitive.
    const exitT = tr.t_exit && tr.t_exit <= hi ? tr.t_exit : hi
    overlayTrades.push({
      t_entry: tr.t_entry,
      exitT: Math.max(exitT, tr.t_entry),
      side: tr.side,
      taken: tr.taken,
      showLevels: false,
      entry_zone: tr.entry_zone,
      sl: tr.sl,
      tp1: tr.tp1,
      tp2: tr.tp2,
      tp3: tr.tp3,
    })
  }
  // The LIVE signal (if actionable) draws its own bordered entry box + solid
  // SL/TP1/TP2/TP3 lines anchored at the decision bar — no repaint: it is keyed to
  // the immutable decision_bar time and only ever extends rightward to the last bar.
  const live = liveOverlay(barTimes, hi)
  if (live) {
    overlayTrades.push(live)
    markers.push({
      time: live.t_entry,
      position: live.side > 0 ? 'belowBar' : 'aboveBar',
      color: live.side > 0 ? '#26a69a' : '#ef5350',
      shape: live.side > 0 ? 'arrowUp' : 'arrowDown',
      text: `${props.signal.confidence}%`,
    })
  }
  // Draw full SL/TP lines + labels only for the live signal if present, else the
  // most recent historical trade (declutter).
  if (live) overlayTrades[overlayTrades.length - 1].showLevels = true
  else if (overlayTrades.length) overlayTrades[overlayTrades.length - 1].showLevels = true
  markers.sort((x, y) => x.time - y.time)
  series.setMarkers(markers)
  overlay?.setTrades(overlayTrades)
}

// Build the overlay for the current live signal (or null if not actionable / not on
// this timeframe). Anchored to the decision bar; falls back to the last bar.
const liveOverlay = (barTimes: Set<number>, hi: number): any | null => {
  const s = props.signal
  if (!s || s.direction === 'NO_TRADE' || !s.entry_zone || s.sl == null) return null
  if (s.timeframe && s.timeframe !== props.timeframe) return null
  const dec = s.decision_bar ? Math.floor(Date.parse(s.decision_bar) / 1000) : hi
  const t_entry = barTimes.has(dec) ? dec : hi
  return {
    t_entry,
    exitT: hi,
    side: s.direction === 'LONG' ? 1 : -1,
    taken: true,
    live: true,
    showLevels: true,
    entry_zone: s.entry_zone,
    sl: s.sl,
    tp1: s.tp1,
    tp2: s.tp2,
    tp3: s.tp3,
  }
}

const refreshTrades = async (opts: { adjustView?: boolean } = {}) => {
  if (!series || tradesLoading) return
  const gen = ++tradesGen
  tradesLoading = true
  try {
    const res = await getTrades(props.timeframe, 5000, props.tradesMode, props.variant || 'baseline')  // show ALL trades
    if (gen !== tradesGen) return  // tf/mode changed mid-flight
    const trades = res.trades || []
    // Taken trades can be old — make sure their bars are loaded so markers show.
    if (trades.length && props.tradesMode === 'taken') {
      await loadBackTo(trades[0].t_entry)
      if (gen !== tradesGen) return
    }
    drawTrades(trades)
    if (opts.adjustView) {
      if (props.tradesMode === 'taken' && trades.length) {
        const to = trades[trades.length - 1].t_exit || bars[bars.length - 1].time
        chart.timeScale().setVisibleRange({ from: trades[0].t_entry, to })
      } else {
        chart.timeScale().scrollToRealTime()
      }
    }
  } catch (e) {
    console.error('trades load failed', e)
  } finally {
    tradesLoading = false
  }
}

onMounted(async () => {
  // This client-only component renders inside <ClientOnly> + Suspense, so the
  // template ref is not attached synchronously on mount — wait one tick until
  // the container element exists before Lightweight Charts observes it.
  await nextTick()
  if (!el.value) return
  chart = createChart(el.value, {
    layout: { background: { type: ColorType.Solid, color: '#131722' }, textColor: '#d1d4dc' },
    grid: { vertLines: { color: '#1c2230' }, horzLines: { color: '#1c2230' } },
    timeScale: { timeVisible: true, borderColor: '#2a2f3a' },
    rightPriceScale: { borderColor: '#2a2f3a' },
    crosshair: { mode: 0 },
    autoSize: true,
  })
  series = chart.addCandlestickSeries({
    upColor: '#26a69a', downColor: '#ef5350', borderVisible: false,
    wickUpColor: '#26a69a', wickDownColor: '#ef5350',
  })
  overlay = new TradesOverlay()
  series.attachPrimitive(overlay)
  if (props.candleMsg) onCandleMsg(props.candleMsg)
  chart.timeScale().subscribeVisibleLogicalRangeChange((range: any) => {
    if (range && range.from < 10) loadOlder()
  })
})

onBeforeUnmount(() => { chart?.remove(); chart = null })

watch(() => props.candleMsg, (m) => onCandleMsg(m))
watch(() => props.signal, () => refreshTrades())        // a bar closed → maybe a new trade
watch(() => props.tradesMode, () => refreshTrades({ adjustView: true }))
watch(() => props.variant, () => refreshTrades({ adjustView: true }))
watch(() => props.candleStyle, () => paint())  // re-render candles in the chosen style
watch(() => props.timeframe, () => {
  // New stream connection will send a fresh reset snapshot; clear local state now.
  bars = []
  hasMoreHistory = true
  clearTrades()
})
</script>

<template>
  <div ref="el" class="chart-wrap" />
</template>
