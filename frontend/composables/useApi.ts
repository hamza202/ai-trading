// REST helpers against the FastAPI backend.
export function useApi() {
  const base = useRuntimeConfig().public.apiBase

  const getCandles = (timeframe = '1h', limit = 500, before?: number) =>
    $fetch<{ timeframe: string; candles: any[] }>(`${base}/api/candles`, {
      params: { timeframe, limit, ...(before ? { before } : {}) },
    })

  const getSignal = (timeframe = '1h') =>
    $fetch<any>(`${base}/api/signal`, { params: { timeframe } })

  const getTrades = (timeframe = '1h', limit = 10, mode: 'all' | 'taken' = 'all',
                     variant: 'baseline' | 'llm_filtered' = 'baseline') =>
    $fetch<{ timeframe: string; mode: string; variant: string; trades: any[] }>(`${base}/api/trades`, {
      params: { timeframe, limit, mode, variant },
    })

  const getPerformance = () => $fetch<any>(`${base}/api/performance`)

  const getBacktestSummary = (timeframe = '1h', mode: 'all' | 'taken' = 'taken',
                              variant: 'baseline' | 'llm_filtered' = 'baseline') =>
    $fetch<any>(`${base}/api/backtest/summary`, { params: { timeframe, mode, variant } })

  const getHealth = () => $fetch<any>(`${base}/api/health`)

  return { base, getCandles, getSignal, getTrades, getPerformance, getBacktestSummary, getHealth }
}
