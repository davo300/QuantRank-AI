export type Metrics = Record<string, number | null>

export interface Ranking {
  scores: Record<string, number>
  return_forecasts: Record<string, number> | null
  artifact_sha256: string
  snapshot_sha256: string
  fit_cutoff: string
  horizon_sessions: number
}
export interface Day {
  session: string
  nav: number
  benchmark_nav: number
  return: number
  benchmark_return: number
}
export interface Replay {
  source: string
  currency: string
  days: Day[]
  strategy_metrics: Metrics
  benchmark_metrics: Metrics
  execution_summary: Metrics
  orders: { decision_at?: string; decision_session?: string; execution_session?: string; status: string; target_turnover?: number }[]
  snapshot_sha256: string
  ranking_report_sha256: string
}
export interface Explanation {
  instrument: string
  score: number
  units: string
  base_value: number
  summary: string
  features: { feature: string; contribution: number; value: number | null }[]
  feature_sha256: string
  artifact_sha256: string
}
export interface Allocation {
  snapshot_sha256: string
  allocation: {
    status: string
    weights: Record<string, number> | null
    variance: number | null
    turnover: number | null
    volatility: number | null
    expected_return: number | null
  }
}
export interface FeaturePanel {
  snapshot_sha256: string
  risk: { instruments: string[]; return_count: number; correlation: (number | null)[][] }
}
export interface AssistantReport {
  status: string
  termination: string
  error: string | null
  run_id: string
  tools: { call: number; tool: string; status: string; error: string | null; evidence: unknown }[]
}

export async function post<T>(resource: string, body: object, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/v1/' + resource, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const detail = payload?.detail
    if (Array.isArray(detail)) {
      throw new Error(detail.map(item => item.loc?.slice(1).join('.') + ' · ' + item.msg).join('; '))
    }
    throw new Error(typeof detail === 'string' ? detail : 'Research API returned HTTP ' + response.status)
  }
  return response.json() as Promise<T>
}

export const percent = (value: number | null | undefined) =>
  value == null ? '—' : new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 2, minimumFractionDigits: 2 }).format(value)

export const number = (value: number | null | undefined) =>
  value == null ? '—' : new Intl.NumberFormat('en', { maximumFractionDigits: 4 }).format(value)

export const money = (value: number, currency: string) =>
  new Intl.NumberFormat('en', { style: 'currency', currency, maximumFractionDigits: 0 }).format(value)

export const dateLabel = (value: string) =>
  new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', timeZone: 'UTC' }).format(new Date(value))

export const title = (value: string) => value.replaceAll('_', ' ')

export const orderedScores = (scores: Record<string, number>) =>
  Object.entries(scores).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
