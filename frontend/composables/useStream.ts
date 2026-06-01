// Live stream over WebSocket: candle + signal updates for one timeframe.
// Reconnects on drop (the server resends a full snapshot on each connect, so a
// reconnect self-heals any gap). Client-only.
export function useStream(timeframe: Ref<string>, onMessage: (msg: any) => void) {
  const wsBase = useRuntimeConfig().public.wsBase
  let ws: WebSocket | null = null
  let retry: any = null

  const connect = () => {
    if (!import.meta.client) return
    ws = new WebSocket(`${wsBase}/ws/stream?timeframe=${timeframe.value}`)
    ws.onmessage = (e) => {
      try { onMessage(JSON.parse(e.data)) } catch { /* ignore malformed frame */ }
    }
    ws.onclose = () => { retry = setTimeout(connect, 5000) }
    ws.onerror = () => { ws?.close() }
  }

  const close = () => {
    if (retry) { clearTimeout(retry); retry = null }
    if (ws) { ws.onclose = null; ws.close(); ws = null }
  }

  onMounted(connect)
  onBeforeUnmount(close)
  watch(timeframe, () => { close(); connect() })

  return { close }
}
