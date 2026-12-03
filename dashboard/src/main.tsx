import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { EquityChart } from './EquityChart'
import {
  dateLabel, money, number, orderedScores, percent, post, title, type Allocation, type AssistantReport,
  type Explanation, type FeaturePanel, type Ranking, type Replay,
} from './research'
import './styles.css'

const navigation = [
  { name: 'Overview', icon: '▦' }, { name: 'Rankings', icon: '≡' },
  { name: 'Portfolio', icon: '◫' }, { name: 'Backtests', icon: '⌁' },
  { name: 'Assistant', icon: '✧' },
] as const
type View = typeof navigation[number]['name']
const methods = ['equal_weight', 'minimum_variance', 'mean_variance']
const models = ['ridge', 'momentum', 'linear', 'random_forest', 'gradient_boosting', 'pairwise_rank', 'xgboost']
const defaultContext = {
  snapshot_id: 'demo', ranking_id: 'demo', model: 'ridge', decision_at: '2024-02-07T22:00:00Z',
  start: '2024-02-07', end: '2024-02-14', venue: 'XNYS', benchmark: 'MARKET',
  instruments: 'ALPHA, BETA, DELTA, GAMMA', fee_bps: '2', slippage_bps: '5', top_k: '2',
  rebalance_every: '2', risk_window: '3', method: 'equal_weight', clock: 'source',
}
type Context = typeof defaultContext

function Panel({ title: heading, label, action, children, className = '' }: {
  title: string; label?: string; action?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={'panel ' + className}>
    <header className="panel-header">
      <div><h2>{heading}</h2>{label && <p>{label}</p>}</div>
      {action}
    </header>
    {children}
  </section>
}

function Status({ error, loading, empty }: { error?: string; loading?: boolean; empty: string }) {
  return <div className={'empty ' + (error ? 'error' : '')} role={error ? 'alert' : 'status'}>
    {loading ? 'Running research…' : error || empty}
  </div>
}

function RankingsTable({ ranking, select, selected }: {
  ranking: Ranking; select: (name: string) => void; selected?: string
}) {
  const ordered = orderedScores(ranking.scores)
  return <div className="table-scroll"><table>
    <thead><tr><th scope="col">Asset</th><th scope="col">Score</th><th scope="col">Forecast</th></tr></thead>
    <tbody>{ordered.map(([asset, score], index) => <tr key={asset} className={asset === selected ? 'selected' : ''}>
      <td><button className="asset-button" onClick={() => select(asset)}><span>{String(index + 1).padStart(2, '0')}</span>{asset}</button></td>
      <td>{number(score)}</td>
      <td className={(ranking.return_forecasts?.[asset] ?? 0) < 0 ? 'negative' : 'positive'}>{percent(ranking.return_forecasts?.[asset])}</td>
    </tr>)}</tbody>
  </table></div>
}

function MetricCards({ replay }: { replay?: Replay }) {
  const strategy = replay?.strategy_metrics
  const bench = replay?.benchmark_metrics
  const metrics = [
    ['Strategy return', percent(strategy?.cumulative_return), 'Net of fees and slippage'],
    ['Benchmark return', percent(bench?.cumulative_return), 'Buy and hold'],
    ['Sharpe ratio', number(strategy?.sharpe), 'Annualized'],
    ['Max. drawdown', percent(strategy?.max_drawdown), 'Peak-to-trough loss'],
  ]
  return <div className="metric-grid">{metrics.map(([label, value, caption], index) =>
    <div className="metric" key={label}>
      <span>{label}</span>
      <strong className={index === 0 && strategy?.cumulative_return != null
        ? strategy.cumulative_return < 0 ? 'negative' : 'positive' : ''}>{value}</strong>
      <small>{caption}</small>
    </div>)}</div>
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}</label>
}

function App() {
  const [view, setView] = useState<View>('Overview')
  const [context, setContext] = useState<Context>(defaultContext)
  const [draft, setDraft] = useState<Context>(defaultContext)
  const [expand, setExpand] = useState(false)
  const [connected, setConnected] = useState<boolean | null>(null)
  const [ranking, setRanking] = useState<Ranking>()
  const [replay, setReplay] = useState<Replay>()
  const [loading, setLoading] = useState(true)
  const [rankError, setRankError] = useState('')
  const [replayError, setReplayError] = useState('')
  const [comparisonModel, setComparisonModel] = useState('momentum')
  const [comparison, setComparison] = useState<{ model: string; ranking: Ranking }>()
  const [comparisonError, setComparisonError] = useState('')
  const [comparisonBusy, setComparisonBusy] = useState(false)
  const comparisonRequest = useRef<AbortController | null>(null)
  const portfolioRequest = useRef<AbortController | null>(null)
  const [selected, setSelected] = useState('')
  const [explanation, setExplanation] = useState<Explanation>()
  const [explainError, setExplainError] = useState('')
  const [explainBusy, setExplainBusy] = useState(false)
  const [allocation, setAllocation] = useState<Allocation>()
  const [panel, setPanel] = useState<FeaturePanel>()
  const [allocationMethod, setAllocationMethod] = useState('minimum_variance')
  const [cap, setCap] = useState('0.75')
  const [shrinkage, setShrinkage] = useState('0.2')
  const [allocationBusy, setAllocationBusy] = useState(false)
  const [portfolioError, setPortfolioError] = useState('')
  const [assistantEnabled, setAssistantEnabled] = useState<boolean | null>(null)
  const [question, setQuestion] = useState('')
  const [assistantBusy, setAssistantBusy] = useState(false)
  const [assistantError, setAssistantError] = useState('')
  const [assistantReport, setAssistantReport] = useState<AssistantReport>()

  const rankingInputs = (value: Context) => ({
    snapshot_id: value.snapshot_id, ranking_id: value.ranking_id,
    model: value.model, decision_at: value.decision_at,
  })

  useEffect(() => {
    const abort = new AbortController()
    const { signal } = abort
    setLoading(true)
    setRankError('')
    setReplayError('')
    setRanking(undefined)
    setReplay(undefined)
    setSelected('')
    setExplanation(undefined)
    setExplainError('')
    setAllocation(undefined)
    setPanel(undefined)
    setPortfolioError('')
    setComparison(undefined)
    setComparisonError('')
    setComparisonBusy(false)
    setAllocationBusy(false)
    comparisonRequest.current?.abort()
    portfolioRequest.current?.abort()
    fetch('/health', { signal }).then(response => setConnected(response.ok)).catch(() => {
      if (!signal.aborted) setConnected(false)
    })
    const rankPromise = post<Ranking>('rankings', rankingInputs(context), signal)
      .then(setRanking).catch(error => { if (!signal.aborted) setRankError(error.message) })
    const replayPromise = post<Replay>('backtests', {
      snapshot_id: context.snapshot_id, ranking_id: context.ranking_id, model: context.model,
      start: context.start, end: context.end, method: context.method, top_k: +context.top_k,
      fee_bps: +context.fee_bps, slippage_bps: +context.slippage_bps,
      risk_window: +context.risk_window, rebalance_every: +context.rebalance_every,
    }, signal).then(setReplay).catch(error => { if (!signal.aborted) setReplayError(error.message) })
    Promise.all([rankPromise, replayPromise]).then(() => { if (!signal.aborted) setLoading(false) })
    return () => abort.abort()
  }, [context])

  useEffect(() => {
    if (!selected || !ranking) return
    const abort = new AbortController()
    setExplainBusy(true)
    setExplanation(undefined)
    setExplainError('')
    post<Explanation>('explanations', { ...rankingInputs(context), instrument: selected }, abort.signal)
      .then(setExplanation)
      .catch(error => { if (!abort.signal.aborted) setExplainError(error.message) })
      .finally(() => { if (!abort.signal.aborted) setExplainBusy(false) })
    return () => abort.abort()
  }, [selected, ranking, context])

  useEffect(() => {
    if (view !== 'Assistant') return
    const abort = new AbortController()
    fetch('/v1/assistant', { signal: abort.signal })
      .then(response => response.ok ? response.json() : Promise.reject())
      .then(data => setAssistantEnabled(data.enabled))
      .catch(() => { if (!abort.signal.aborted) setAssistantEnabled(false) })
    return () => abort.abort()
  }, [view])

  function change(key: keyof Context, value: string) {
    setDraft(current => ({ ...current, [key]: value }))
  }

  function apply(event: FormEvent) {
    event.preventDefault()
    setContext({ ...draft })
    setExpand(false)
  }

  function inspect(asset: string) {
    setSelected(asset)
    setView('Rankings')
  }

  async function compareModels(event: FormEvent) {
    event.preventDefault()
    const abort = new AbortController()
    comparisonRequest.current?.abort()
    comparisonRequest.current = abort
    setComparisonBusy(true)
    setComparison(undefined)
    setComparisonError('')
    try {
      const result = await post<Ranking>('rankings', {
        ...rankingInputs(context), model: comparisonModel,
      }, abort.signal)
      if (!abort.signal.aborted) setComparison({ model: comparisonModel, ranking: result })
    } catch (error) {
      if (!abort.signal.aborted) setComparisonError(error instanceof Error ? error.message : 'Comparison unavailable')
    } finally {
      if (!abort.signal.aborted) setComparisonBusy(false)
    }
  }

  async function computeAllocation(event: FormEvent) {
    event.preventDefault()
    const abort = new AbortController()
    portfolioRequest.current?.abort()
    portfolioRequest.current = abort
    setAllocationBusy(true)
    setPortfolioError('')
    setAllocation(undefined)
    setPanel(undefined)
    const inputs = {
      snapshot_id: context.snapshot_id, decision_at: context.decision_at,
      session_date: context.decision_at.slice(0, 10), venue: context.venue,
      benchmark: context.benchmark, clock: context.clock, rolling_window: +context.risk_window,
      instruments: context.instruments.split(',').map(name => name.trim()).filter(Boolean),
    }
    try {
      const risk = await post<FeaturePanel>('features', inputs, abort.signal)
      if (!abort.signal.aborted) setPanel(risk)
      const result = await post<Allocation>('allocations', {
        ...inputs, method: allocationMethod, settings: { max_weight: +cap, shrinkage: +shrinkage },
        ...(allocationMethod === 'mean_variance' ? { forecast: { ranking_id: context.ranking_id, model: context.model } } : {}),
      }, abort.signal)
      if (!abort.signal.aborted) setAllocation(result)
    } catch (error) {
      if (!abort.signal.aborted) setPortfolioError(error instanceof Error ? error.message : 'Allocation unavailable')
    } finally {
      if (!abort.signal.aborted) setAllocationBusy(false)
    }
  }

  async function ask(event: FormEvent) {
    event.preventDefault()
    setAssistantBusy(true)
    setAssistantError('')
    setAssistantReport(undefined)
    try {
      setAssistantReport(await post<AssistantReport>('assistant', { question }))
    } catch (error) {
      setAssistantError(error instanceof Error ? error.message : 'Assistant unavailable')
    } finally {
      setAssistantBusy(false)
    }
  }

  const rankPositions = (scores: Record<string, number>) => new Map(
    orderedScores(scores)
      .map(([asset], index) => [asset, index + 1]),
  )
  const primaryPositions = rankPositions(ranking?.scores ?? {})
  const comparisonPositions = rankPositions(comparison?.ranking.scores ?? {})
  const artifactHash = ranking?.snapshot_sha256 ?? replay?.snapshot_sha256
  const latest = replay?.days.at(-1)
  const netActive = replay ? (replay.strategy_metrics.cumulative_return ?? 0) - (replay.benchmark_metrics.cumulative_return ?? 0) : null
  const headings: Record<View, [string, string]> = {
    Overview: ['Research overview', 'Track historical strategy performance and inspect the signals behind it.'],
    Rankings: ['Asset rankings', 'Compare dated model scores and inspect the features behind individual predictions.'],
    Portfolio: ['Portfolio construction', 'Construct hypothetical targets using point-in-time risk and constraints.'],
    Backtests: ['Historical backtests', 'Review held-out replay, benchmark performance, and execution.'],
    Assistant: ['Research assistant', 'Ask the local planner to retrieve verified evidence from research tools.'],
  }
  const replayPanel = <Panel title="Equity curve" label={replay
    ? dateLabel(replay.days[0].session) + ' – ' + dateLabel(replay.days.at(-1)!.session) + ' · ' + replay.currency
    : 'Strategy and benchmark NAV'} action={latest && <strong className="panel-value">{money(latest.nav, replay!.currency)}</strong>}>
    {replay ? <EquityChart days={replay.days} currency={replay.currency} /> :
      <Status error={replayError} loading={loading} empty="Load matching research artifacts to run a replay." />}
  </Panel>

  return <div className="workspace">
    <aside className="sidebar">
      <div className="brand"><span className="brand-symbol" aria-hidden="true"><i /><i /><i /></span><div><strong>QuantRank<span> AI</span></strong><small>RESEARCH WORKSPACE</small></div></div>
      <nav aria-label="Research views">
        {navigation.map(item => <button key={item.name} className={view === item.name ? 'active' : ''}
          aria-current={view === item.name ? 'page' : undefined} onClick={() => setView(item.name)}>
          <span className="nav-icon" aria-hidden="true">{item.icon}</span>{item.name}
        </button>)}
      </nav>
      <div className="sidebar-footer">
        <span className={connected ? 'connection healthy' : 'connection'}>
          <i />{connected === null ? 'Connecting' : connected ? 'Research API online' : 'Research API offline'}
        </span>
        <p>Historical simulation</p>
        <a href="/docs" target="_blank" rel="noreferrer">API documentation</a>
      </div>
    </aside>
    <main>
      <div className="topbar">
        <span>Workspace <b>/</b> {view}</span>
        <button className="secondary" aria-expanded={expand} onClick={() => setExpand(!expand)}>Run settings</button>
      </div>
      <div className="content">
        <header className="page-heading">
          <div><h1>{headings[view][0]}</h1><p>{headings[view][1]}</p></div>
          <div className="run-context">
            {replay?.source.startsWith('synthetic') && <span className="tag">Synthetic data</span>}
            <span className="tag context-name">{context.snapshot_id} / {title(context.model)}</span>
          </div>
        </header>

        {expand && <Panel title="Run settings" className="settings-panel">
          <form onSubmit={apply} className="settings-form">
            {([['snapshot_id', 'Snapshot ID'], ['ranking_id', 'Ranking artifact ID'], ['decision_at', 'Decision timestamp (ISO)'],
              ['start', 'Replay start'], ['end', 'Replay end'], ['venue', 'Venue'],
              ['benchmark', 'Benchmark'], ['instruments', 'Instruments (comma-separated)'],
              ['top_k', 'Top K'], ['rebalance_every', 'Rebalance interval'], ['risk_window', 'Risk window'],
              ['fee_bps', 'Fees (bps)'], ['slippage_bps', 'Slippage (bps)']] as [keyof Context, string][]).map(([key, label]) =>
              <Field key={key} label={label}><input required value={draft[key]}
                type={key === 'start' || key === 'end' ? 'date' : ['top_k', 'rebalance_every', 'risk_window', 'fee_bps', 'slippage_bps'].includes(key) ? 'number' : 'text'}
                onChange={event => change(key, event.target.value)} /></Field>)}
            <Field label="Model"><select value={draft.model} onChange={event => change('model', event.target.value)}>
              {models.map(model => <option key={model} value={model}>{title(model)}</option>)}</select></Field>
            <Field label="Replay allocation"><select value={draft.method} onChange={event => change('method', event.target.value)}>
              {methods.map(method => <option key={method} value={method}>{title(method)}</option>)}</select></Field>
            <Field label="Availability clock"><select value={draft.clock} onChange={event => change('clock', event.target.value)}>
              <option value="source">Source</option><option value="ingested">Ingested</option></select></Field>
            <button className="primary" type="submit">Apply and run</button>
          </form>
        </Panel>}

        {(view === 'Overview' || view === 'Backtests') && <>
          <MetricCards replay={replay} />
          <div className={view === 'Overview' ? 'chart-grid' : 'wide-stack'}>
            {replayPanel}
            {view === 'Overview' && <Panel title="Model rankings" label={title(context.model) + ' · ' + context.decision_at.slice(0, 10)}
              action={<button className="text-button" onClick={() => setView('Rankings')}>Inspect</button>}>
              {ranking ? <RankingsTable ranking={ranking} select={inspect} /> :
                <Status error={rankError} loading={loading} empty="No ranking loaded." />}
              {ranking && <div className="panel-foot">Forecast horizon <b>{ranking.horizon_sessions} session{ranking.horizon_sessions === 1 ? '' : 's'}</b></div>}
            </Panel>}
          </div>
          <div className="detail-grid">
            <Panel title="Execution" label={title(context.method)}>
              <dl><div><dt>Filled rebalances</dt><dd>{number(replay?.execution_summary.filled_rebalances)}</dd></div>
                <div><dt>Transaction fees</dt><dd>{replay ? money(replay.execution_summary.fees ?? 0, replay.currency) : '—'}</dd></div>
                <div><dt>Slippage</dt><dd>{replay ? money(replay.execution_summary.slippage ?? 0, replay.currency) : '—'}</dd></div></dl>
            </Panel>
            <Panel title="Benchmark comparison" label="Same entry-cost assumptions">
              <dl><div><dt>Return difference</dt><dd>{netActive == null ? '—' : (netActive * 100).toFixed(2) + ' pp'}</dd></div>
                <div><dt>Information ratio</dt><dd>{number(replay?.strategy_metrics.information_ratio)}</dd></div>
                <div><dt>Mean turnover</dt><dd>{percent(replay?.execution_summary.mean_turnover)}</dd></div></dl>
            </Panel>
          </div>
          {view === 'Backtests' && replay && <Panel title="Performance statistics" className="section-gap">
            <div className="table-scroll"><table>
              <thead><tr><th>Metric</th><th>Strategy</th><th>Benchmark</th></tr></thead>
              <tbody>{(['cumulative_return', 'annualized_return', 'annualized_volatility', 'sharpe',
                'sortino', 'max_drawdown', 'information_ratio']).map(metric => {
                const format = ['sharpe', 'sortino', 'information_ratio'].includes(metric) ? number : percent
                return <tr key={metric}><td>{title(metric)}</td><td>{format(replay.strategy_metrics[metric])}</td>
                  <td>{format(replay.benchmark_metrics[metric])}</td></tr>
              })}</tbody>
            </table></div>
          </Panel>}
          {view === 'Backtests' && replay && <Panel title="Order history"><div className="table-scroll"><table>
            <thead><tr><th>Decision</th><th>Execution</th><th>Status</th><th>Turnover</th></tr></thead>
            <tbody>{replay.orders.map((order, index) => <tr key={index}>
              <td>{order.decision_at?.slice(0, 10) ?? order.decision_session ?? '—'}</td><td>{order.execution_session ?? '—'}</td>
              <td>{title(order.status)}</td><td>{percent(order.target_turnover)}</td>
            </tr>)}</tbody>
          </table></div></Panel>}
        </>}

        {view === 'Rankings' && <div className="two-column">
          <Panel title="Cross-sectional ranking" label={ranking ? 'Fit cutoff · ' + ranking.fit_cutoff : title(context.model)}>
            {ranking ? <RankingsTable ranking={ranking} select={inspect} selected={selected} /> :
              <Status error={rankError} loading={loading} empty="No ranking loaded." />}
          </Panel>
          <Panel title={selected ? selected + ' · SHAP attribution' : 'SHAP attribution'} label="Contribution to the model score">
            {explanation ? <>
              <p className="panel-note">{explanation.summary}</p>
              <dl><div><dt>Score</dt><dd>{number(explanation.score)}</dd></div><div><dt>Background score</dt><dd>{number(explanation.base_value)}</dd></div>
                <div><dt>Unit</dt><dd>{title(explanation.units)}</dd></div></dl>
              <div className="table-scroll"><table><thead><tr><th>Feature</th><th>Value</th><th>Contribution</th></tr></thead>
                <tbody>{[...explanation.features].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).map(feature =>
                  <tr key={feature.feature}><td>{title(feature.feature)}</td><td>{number(feature.value)}</td>
                    <td className={feature.contribution < 0 ? 'negative' : 'positive'}>{number(feature.contribution)}</td></tr>)}</tbody></table></div>
              <div className="panel-foot" title={explanation.feature_sha256}>Feature hash <b>{explanation.feature_sha256.slice(0, 12)}</b></div>
            </> : <Status error={explainError} loading={explainBusy} empty="Select an asset to inspect its recorded explanation." />}
          </Panel>
        </div>}

        {view === 'Rankings' && <Panel title="Compare model rankings" label="Rank positions on the same decision">
          <form className="panel-form comparison-form" onSubmit={compareModels}>
            <Field label="Comparison model"><select value={comparisonModel} onChange={event => {
              setComparisonModel(event.target.value); setComparison(undefined); setComparisonError('')
              comparisonRequest.current?.abort(); setComparisonBusy(false)
            }}>
              {models.map(model => <option key={model} value={model}>{title(model)}</option>)}
            </select></Field>
            <button className="primary" type="submit" disabled={comparisonBusy || !ranking}>Compare ranks</button>
          </form>
          {comparison ? <div className="table-scroll"><table>
            <thead><tr><th>Asset</th><th>{title(context.model)}</th><th>{title(comparison.model)}</th></tr></thead>
            <tbody>{[...new Set([...primaryPositions.keys(), ...comparisonPositions.keys()])].map(asset =>
              <tr key={asset}><td>{asset}</td><td>{primaryPositions.get(asset) ?? '—'}</td><td>{comparisonPositions.get(asset) ?? '—'}</td></tr>
            )}</tbody>
          </table></div> : comparisonError && <Status error={comparisonError} empty="" />}
        </Panel>}

        {view === 'Portfolio' && <div className="two-column">
          <Panel title="Allocation settings" label={context.instruments}>
            <form className="panel-form" onSubmit={computeAllocation}>
              <Field label="Method"><select value={allocationMethod} onChange={event => setAllocationMethod(event.target.value)}>
                {methods.map(method => <option key={method} value={method}>{title(method)}</option>)}</select></Field>
              <Field label="Maximum asset weight"><input value={cap} onChange={event => setCap(event.target.value)} type="number" min="0.01" max="1" step="0.01" required /></Field>
              <Field label="Covariance shrinkage"><input value={shrinkage} onChange={event => setShrinkage(event.target.value)} type="number" min="0" max="1" step="0.01" required /></Field>
              <button type="submit" className="primary" disabled={allocationBusy || loading}>{allocationBusy ? 'Calculating…' : 'Calculate allocation'}</button>
            </form>
            {panel && <div className="panel-foot">Aligned risk window <b>{panel.risk.return_count} returns</b></div>}
          </Panel>
          <Panel title="Target weights" label="Hypothetical allocation">
            {allocation ? <><dl><div><dt>Status</dt><dd>{title(allocation.allocation.status)}</dd></div>
              <div><dt>Estimated volatility</dt><dd>{percent(allocation.allocation.volatility)}</dd></div>
              <div><dt>Expected return</dt><dd>{percent(allocation.allocation.expected_return)}</dd></div></dl>
              {allocation.allocation.weights && <div className="weights">{Object.entries(allocation.allocation.weights).map(([name, weight]) =>
                <div key={name}><span>{name}</span><progress max={1} value={weight} aria-label={name + ' weight'} /><strong>{percent(weight)}</strong></div>)}</div>}
            </> : <Status error={portfolioError} loading={allocationBusy} empty="Calculate a portfolio to see target weights and risk." />}
          </Panel>
        </div>}

        {view === 'Assistant' && <Panel title="Ask a research question" label="Local tool-calling model">
          {assistantEnabled === false && <p className="panel-note">A local Ollama model has not been configured or the research API is unavailable.</p>}
          <form className="panel-form assistant-form" onSubmit={ask}>
            <Field label="Question"><textarea value={question} onChange={event => setQuestion(event.target.value)} maxLength={4000} required
              placeholder={'Retrieve the ' + context.model + ' ranking from artifact ' + context.ranking_id + ' at ' + context.decision_at + ' for snapshot ' + context.snapshot_id + '.'} /></Field>
            <button className="primary" type="submit" disabled={assistantBusy || !assistantEnabled}>{assistantBusy ? 'Running tools…' : 'Run research'}</button>
          </form>
          {assistantError && <Status error={assistantError} empty="" />}
          {assistantReport && <div className="tools">
            <p>{title(assistantReport.status)} · {title(assistantReport.termination)}{assistantReport.error && ' · ' + title(assistantReport.error)}</p>
            {assistantReport.tools.map(tool => <details key={tool.call}>
              <summary>{title(tool.tool)} · {title(tool.error ?? tool.status)}</summary>
              <pre>{JSON.stringify(tool.evidence, null, 2)}</pre>
            </details>)}
          </div>}
        </Panel>}

        {artifactHash && <footer className="provenance">
          <span title={artifactHash}>Snapshot <b>{artifactHash.slice(0, 12)}</b></span>
          {ranking && <span title={ranking.artifact_sha256}>Ranking artifact <b>{ranking.artifact_sha256.slice(0, 12)}</b></span>}
          <span>{replay?.source ?? context.snapshot_id}</span>
        </footer>}
      </div>
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
