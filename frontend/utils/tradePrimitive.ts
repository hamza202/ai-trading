// Lightweight Charts series primitive that draws the trade overlay that markers
// alone can't: a translucent entry-zone box (green for long, red for short) and
// dotted SL / TP1 / TP2 level lines from entry to exit, each labelled with its
// price. Entry/exit arrow markers are drawn separately via series.setMarkers.
//
// One instance is attached to the candlestick series; setTrades() swaps the data
// and requests a redraw. The renderer re-runs on every chart scroll/zoom, so the
// boxes and lines track the price/time axes automatically.

export interface OverlayTrade {
  t_entry: number
  exitT: number
  side: number
  taken: boolean
  showLevels: boolean   // draw SL/TP lines+labels (only the latest trade, to avoid clutter)
  entry_zone: { low: number; high: number }
  sl: number
  tp1: number
  tp2: number
  tp3?: number
  live?: boolean        // the current live signal: solid lines + a bordered box
}

const LONG_FILL = (taken: boolean) => `rgba(38,166,154,${taken ? 0.18 : 0.09})`
const SHORT_FILL = (taken: boolean) => `rgba(239,83,80,${taken ? 0.18 : 0.09})`
const SL_COLOR = 'rgba(239,83,80,0.95)'
const TP_COLOR = 'rgba(38,166,154,0.95)'

class BoxRenderer {
  constructor(private _o: TradesOverlay) {}
  draw(target: any) {
    const o = this._o
    if (!o.chart || !o.series || o.trades.length === 0) return
    const ts = o.chart.timeScale()
    target.useMediaCoordinateSpace((scope: any) => {
      const ctx: CanvasRenderingContext2D = scope.context
      for (const tr of o.trades) {
        const x1 = ts.timeToCoordinate(tr.t_entry)
        const x2 = ts.timeToCoordinate(tr.exitT)
        if (x1 === null || x2 === null) continue
        const yHi = o.series.priceToCoordinate(tr.entry_zone.high)
        const yLo = o.series.priceToCoordinate(tr.entry_zone.low)
        if (yHi === null || yLo === null) continue
        const left = Math.min(x1, x2)
        const w = Math.max(2, Math.abs(x2 - x1))
        ctx.fillStyle = tr.side > 0 ? LONG_FILL(tr.taken) : SHORT_FILL(tr.taken)
        ctx.fillRect(left, Math.min(yHi, yLo), w, Math.abs(yLo - yHi))
        if (tr.live) {  // emphasize the current live signal's entry zone
          ctx.strokeStyle = tr.side > 0 ? SL_COLOR.replace('239,83,80', '38,166,154') : SL_COLOR
          ctx.lineWidth = 1
          ctx.strokeRect(left, Math.min(yHi, yLo), w, Math.abs(yLo - yHi))
        }
      }
    })
  }
}

class LineRenderer {
  constructor(private _o: TradesOverlay) {}
  draw(target: any) {
    const o = this._o
    if (!o.chart || !o.series || o.trades.length === 0) return
    const ts = o.chart.timeScale()
    target.useMediaCoordinateSpace((scope: any) => {
      const ctx: CanvasRenderingContext2D = scope.context
      ctx.font = '10px system-ui, sans-serif'
      ctx.textBaseline = 'middle'
      for (const tr of o.trades) {
        if (!tr.showLevels) continue  // levels only for the latest trade (declutter)
        const x1 = ts.timeToCoordinate(tr.t_entry)
        const x2 = ts.timeToCoordinate(tr.exitT)
        if (x1 === null || x2 === null) continue
        const left = Math.min(x1, x2)
        const right = Math.max(x1, x2)
        const alpha = tr.taken ? 1 : 0.5
        const level = (price: number | undefined, color: string, label: string) => {
          if (price === undefined || price === null || !isFinite(price)) return
          const y = o.series.priceToCoordinate(price)
          if (y === null) return
          ctx.save()
          ctx.globalAlpha = alpha
          ctx.strokeStyle = color
          ctx.lineWidth = tr.live ? 1.5 : 1
          ctx.setLineDash(tr.live ? [] : [3, 2])  // live signal = solid lines
          ctx.beginPath()
          ctx.moveTo(left, y)
          ctx.lineTo(right, y)
          ctx.stroke()
          ctx.setLineDash([])
          ctx.fillStyle = color
          ctx.fillText(`${label} ${price.toFixed(2)}`, right + 5, y)
          ctx.restore()
        }
        level(tr.sl, SL_COLOR, 'SL')
        level(tr.tp1, TP_COLOR, 'TP1')
        level(tr.tp2, TP_COLOR, 'TP2')
        level(tr.tp3, TP_COLOR, 'TP3')
      }
    })
  }
}

class BoxPaneView {
  private _r: BoxRenderer
  constructor(o: TradesOverlay) { this._r = new BoxRenderer(o) }
  zOrder() { return 'bottom' as const }
  renderer() { return this._r }
}

class LinePaneView {
  private _r: LineRenderer
  constructor(o: TradesOverlay) { this._r = new LineRenderer(o) }
  zOrder() { return 'top' as const }
  renderer() { return this._r }
}

export class TradesOverlay {
  trades: OverlayTrade[] = []
  chart: any = null
  series: any = null
  private _requestUpdate: (() => void) | null = null
  private _views: any[]

  constructor() {
    this._views = [new BoxPaneView(this), new LinePaneView(this)]
  }

  attached(param: any) {
    this.chart = param.chart
    this.series = param.series
    this._requestUpdate = param.requestUpdate
  }

  detached() {
    this.chart = null
    this.series = null
    this._requestUpdate = null
  }

  paneViews() { return this._views }
  updateAllViews() { /* renderers read live state directly */ }

  setTrades(trades: OverlayTrade[]) {
    this.trades = trades
    this._requestUpdate?.()
  }
}
