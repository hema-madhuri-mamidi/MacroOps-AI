import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Gauge,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { getSlaPredictions } from '../api'
import './SlaRiskPage.css'

const summaryCards = [
  { key: 'total_orders', label: 'Total orders', tone: 'blue', icon: Gauge },
  { key: 'evaluated_orders', label: 'Evaluated', tone: 'violet', icon: CheckCircle2 },
  { key: 'available', label: 'Available assessments', tone: 'teal', icon: CheckCircle2 },
  { key: 'unavailable', label: 'Unavailable', tone: 'amber', icon: AlertTriangle },
  { key: 'excluded', label: 'Excluded', tone: 'neutral', icon: XCircle },
]

function getArray(value) {
  return Array.isArray(value) ? value : []
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function getText(value) {
  if (value === null || value === undefined) return ''
  return String(value)
}

function getApiErrorMessage(error) {
  const detail = error?.response?.data?.detail
  if (typeof detail === 'string' && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => item?.msg).filter(Boolean)
    if (messages.length) return messages.join(' ')
  }
  return getText(error?.message).trim() || 'Unable to load SLA risk assessments.'
}

function isCancellationError(error) {
  return (
    error?.code === 'ERR_CANCELED'
    || error?.name === 'CanceledError'
    || getText(error?.message).toLowerCase() === 'canceled'
  )
}

function isNonNegativeInteger(value) {
  return Number.isInteger(value) && value >= 0
}

function isStringArray(value) {
  return (
    Array.isArray(value)
    && value.every((item) => typeof item === 'string')
  )
}

function isValidDataQuality(dataQuality, requireBenchmark = false) {
  if (
    !isObject(dataQuality)
    || !isStringArray(dataQuality.warnings)
    || !isStringArray(dataQuality.essential_fields_missing)
  ) {
    return false
  }

  if (!requireBenchmark) return true

  const benchmarkAvailable = dataQuality.historical_benchmark_available
  const benchmarkCount = dataQuality.historical_benchmark_record_count
  if (
    benchmarkAvailable === true
    && (
      !isNonNegativeInteger(benchmarkCount)
      || benchmarkCount < 10
    )
  ) {
    return false
  }

  return (
    typeof benchmarkAvailable === 'boolean'
    && isNonNegativeInteger(benchmarkCount)
    && (
      benchmarkAvailable
        ? benchmarkCount >= 10
        : benchmarkCount === 0
    )
  )
}

function isValidSummary(summary) {
  const requiredCounts = [
    'total_orders',
    'evaluated_orders',
    'available',
    'unavailable',
    'excluded',
  ]
  if (
    !requiredCounts.every((key) => isNonNegativeInteger(summary?.[key]))
    || !isObject(summary?.excluded_by_status)
  ) {
    return false
  }

  const excludedStatuses = Object.values(summary.excluded_by_status)
  if (
    !excludedStatuses.every(isNonNegativeInteger)
    || summary.available + summary.unavailable !== summary.evaluated_orders
    || summary.evaluated_orders + summary.excluded !== summary.total_orders
    || excludedStatuses.reduce((total, count) => total + count, 0)
      !== summary.excluded
  ) {
    return false
  }

  return true
}

function isValidPrediction(prediction) {
  if (
    !isObject(prediction)
    || typeof prediction.order_id !== 'string'
    || !prediction.order_id.trim()
    || typeof prediction.order_status !== 'string'
    || !prediction.order_status.trim()
    || !['available', 'unavailable', 'excluded'].includes(
      prediction.prediction_status,
    )
  ) {
    return false
  }

  if (prediction.prediction_status === 'available') {
    return (
      typeof prediction.score === 'number'
      && Number.isFinite(prediction.score)
      && prediction.score >= 0
      && prediction.score <= 100
      && typeof prediction.risk_score === 'number'
      && Number.isFinite(prediction.risk_score)
      && prediction.risk_score >= 0
      && prediction.risk_score <= 100
      && prediction.score === prediction.risk_score
      && typeof prediction.raw_score === 'number'
      && Number.isFinite(prediction.raw_score)
      && typeof prediction.score_clipped === 'boolean'
      && ['low', 'medium', 'high'].includes(prediction.risk)
      && typeof prediction.remaining_minutes === 'number'
      && Number.isFinite(prediction.remaining_minutes)
      && typeof prediction.current_stage === 'string'
      && Array.isArray(prediction.contributors)
      && isValidDataQuality(prediction.data_quality, true)
    )
  }

  if (prediction.prediction_status === 'unavailable') {
    return (
      typeof prediction.reason === 'string'
      && prediction.reason.trim().length > 0
      && prediction.score === null
      && prediction.raw_score === null
      && prediction.risk_score === null
      && prediction.score_clipped === false
      && isValidDataQuality(prediction.data_quality)
    )
  }

  return (
    prediction.score === null
    && prediction.raw_score === null
    && prediction.risk_score === null
    && prediction.score_clipped === false
    && isValidDataQuality(prediction.data_quality)
  )
}

function isSlaPredictionResponse(data) {
  return (
    isObject(data)
    && isObject(data.data_context)
    && typeof data.data_context.classification === 'string'
    && typeof data.data_context.live_operations === 'boolean'
    && isValidSummary(data.summary)
    && Array.isArray(data.predictions)
    && data.predictions.every(isValidPrediction)
    && data.predictions.length === data.summary.total_orders
    && isObject(data.scoring_definitions)
    && Array.isArray(data.warnings)
  )
}

function formatInteger(value) {
  return (
    typeof value === 'number'
    && Number.isFinite(value)
  )
    ? value.toLocaleString('en-IN')
    : 'Unavailable'
}

function formatScore(prediction) {
  const value = prediction?.risk_score
  return (
    typeof value === 'number'
    && Number.isFinite(value)
  )
    ? value
    : 'Unavailable'
}

function formatRemainingMinutes(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return 'Unavailable'
  }
  if (value < 0) {
    return `${Math.abs(value).toFixed(2)} min past promise`
  }
  return `${value.toFixed(2)} min remaining`
}

function formatTimestamp(value) {
  if (!value) return 'Unavailable'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return getText(value)
  return new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date)
}

function formatClassification(value) {
  const classification = getText(value).trim()
  return classification || 'Unavailable'
}

function formatLiveOperations(value) {
  if (value === true) return 'Live operations'
  if (value === false) return 'Not live operations'
  return 'Live-operation status unavailable'
}

function riskLabel(risk) {
  const value = getText(risk).trim()
  if (!value) return 'Unavailable'
  return value.charAt(0).toUpperCase() + value.slice(1)
}

function RiskBadge({ risk }) {
  const normalized = getText(risk).trim().toLowerCase()
  return (
    <span className={`sla-risk-badge sla-risk-badge--${normalized || 'unavailable'}`}>
      {riskLabel(risk)}
    </span>
  )
}

function SummaryCard({ item, value }) {
  const Icon = item.icon
  return (
    <article className={`sla-risk-summary-card sla-risk-summary-card--${item.tone}`}>
      <span className="sla-risk-summary-icon"><Icon size={18} /></span>
      <span>{item.label}</span>
      <strong>{formatInteger(value)}</strong>
    </article>
  )
}

function ContributorList({ contributors }) {
  const entries = getArray(contributors)
  if (!entries.length) {
    return <p className="sla-risk-muted">No contributors were returned.</p>
  }

  return (
    <div className="sla-risk-contributor-list">
      {entries.map((contributor, index) => {
        const contribution = contributor?.contribution
        const isPositive = typeof contribution === 'number' && contribution > 0
        const isNegative = typeof contribution === 'number' && contribution < 0
        return (
          <article key={`${contributor?.feature || 'contributor'}-${index}`}>
            <div>
              <strong>{getText(contributor?.feature) || 'Unknown feature'}</strong>
              <span className={
                isPositive
                  ? 'increases'
                  : isNegative
                    ? 'reduces'
                    : 'neutral'
              }>
                {getText(contributor?.direction) || 'Neutral'}
              </span>
            </div>
            <p>{getText(contributor?.observed_evidence) || 'No evidence returned.'}</p>
            <strong className="sla-risk-contribution">
              {typeof contribution === 'number'
                ? `${contribution > 0 ? '+' : ''}${contribution}`
                : 'Unavailable'}
            </strong>
          </article>
        )
      })}
    </div>
  )
}

function ScoringDefinitions({ definitions }) {
  const rules = getArray(definitions?.rules)
  const riskBands = isObject(definitions?.risk_bands)
    ? definitions.risk_bands
    : {}
  const benchmark = isObject(definitions?.historical_duration_benchmark)
    ? definitions.historical_duration_benchmark
    : {}

  return (
    <details className="sla-risk-definitions">
      <summary>
        <span>Scoring definitions</span>
        <small>Directly from the backend response</small>
      </summary>
      <div className="sla-risk-definition-grid">
        <article>
          <strong>Formula</strong>
          <code>{getText(definitions?.formula) || 'Unavailable'}</code>
          <span>{getText(definitions?.raw_score)}</span>
          <span>{getText(definitions?.risk_score)}</span>
        </article>
        <article>
          <strong>Timestamp policy</strong>
          <span>{getText(definitions?.timestamp_timezone)}</span>
          <p>{getText(definitions?.timestamp_rule)}</p>
        </article>
        <article>
          <strong>Risk bands</strong>
          {Object.entries(riskBands).map(([key, band]) => (
            <span key={key}>
              {riskLabel(key)}: {band?.minimum ?? '—'}–{band?.maximum ?? '—'}
              {band?.rationale ? ` — ${band.rationale}` : ''}
            </span>
          ))}
        </article>
        <article>
          <strong>Historical benchmark</strong>
          <span>Minimum records: {formatInteger(benchmark?.minimum_records)}</span>
          <span>Statistic: {getText(benchmark?.statistic) || 'Unavailable'}</span>
          <p>{getText(benchmark?.rationale)}</p>
        </article>
        <article className="sla-risk-definition-wide">
          <strong>Scoring rules</strong>
          {rules.length > 0 ? (
            <div className="sla-risk-rule-list">
              {rules.map((rule, index) => (
                <span key={`${rule?.feature || 'rule'}-${index}`}>
                  <b>{getText(rule?.feature)}</b>: {getText(rule?.rule)}
                  {' — '}
                  {typeof rule?.contribution === 'number'
                    ? `${rule.contribution > 0 ? '+' : ''}${rule.contribution}`
                    : getText(rule?.contribution)}
                  {rule?.rationale ? ` · ${rule.rationale}` : ''}
                </span>
              ))}
            </div>
          ) : (
            <span>Unavailable</span>
          )}
        </article>
      </div>
    </details>
  )
}

export default function SlaRiskPage() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [requestNonce, setRequestNonce] = useState(0)
  const [selectedOrderId, setSelectedOrderId] = useState('')
  const requestSequenceRef = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const requestSequence = requestSequenceRef.current + 1
    requestSequenceRef.current = requestSequence

    getSlaPredictions(undefined, { signal: controller.signal })
      .then((response) => {
        if (requestSequenceRef.current !== requestSequence) return
        const body = response?.data
        if (!isSlaPredictionResponse(body)) {
          throw new Error('The SLA risk API returned malformed response data.')
        }
        setData(body)
        setSelectedOrderId('')
      })
      .catch((requestError) => {
        if (
          requestSequenceRef.current !== requestSequence
          || controller.signal.aborted
          || isCancellationError(requestError)
        ) {
          return
        }
        setError(getApiErrorMessage(requestError))
      })
      .finally(() => {
        if (
          requestSequenceRef.current === requestSequence
          && !controller.signal.aborted
        ) {
          setLoading(false)
        }
      })

    return () => {
      controller.abort()
      if (requestSequenceRef.current === requestSequence) {
        requestSequenceRef.current += 1
      }
    }
  }, [requestNonce])

  const predictions = getArray(data?.predictions)
  const availablePredictions = useMemo(
    () => predictions.filter(
      (prediction) => prediction?.prediction_status === 'available',
    ),
    [predictions],
  )
  const unavailablePredictions = useMemo(
    () => predictions.filter(
      (prediction) => prediction?.prediction_status === 'unavailable',
    ),
    [predictions],
  )
  const excludedPredictions = useMemo(
    () => predictions.filter(
      (prediction) => prediction?.prediction_status === 'excluded',
    ),
    [predictions],
  )
  const selectedPrediction = availablePredictions.find(
    (prediction) => prediction?.order_id === selectedOrderId,
  ) || availablePredictions[0]

  const riskDistribution = useMemo(
    () => ['low', 'medium', 'high'].map((risk) => ({
      risk,
      label: riskLabel(risk),
      count: availablePredictions.filter(
        (prediction) => prediction?.risk === risk,
      ).length,
    })),
    [availablePredictions],
  )

  const summary = isObject(data?.summary) ? data.summary : {}
  const dataContext = isObject(data?.data_context) ? data.data_context : {}
  const warnings = getArray(data?.warnings)
  const excludedByStatus = isObject(summary.excluded_by_status)
    ? summary.excluded_by_status
    : {}
  const scoringDefinitions = isObject(data?.scoring_definitions)
    ? data.scoring_definitions
    : {}

  function refresh() {
    setLoading(true)
    setError('')
    setData(null)
    setSelectedOrderId('')
    setRequestNonce((current) => current + 1)
  }

  function retry() {
    refresh()
  }

  const allAssessmentsUnavailable = (
    summary.total_orders > 0
    && availablePredictions.length === 0
    && unavailablePredictions.length > 0
  )
  const allOrdersExcluded = (
    summary.total_orders > 0
    && availablePredictions.length === 0
    && unavailablePredictions.length === 0
    && excludedPredictions.length === summary.total_orders
  )

  return (
    <div className="sla-risk-page">
      <header className="sla-risk-hero">
        <div>
          <span className="sla-risk-eyebrow">SLA OPERATIONS INTELLIGENCE</span>
          <h2>SLA Risk Intelligence</h2>
          <p>
            Review explainable, rule-based risk indicators for active operational orders.
          </p>
        </div>
        <div className="sla-risk-hero-actions">
          <div className="sla-risk-hero-badges">
            <span><ShieldCheck size={15} /> {formatClassification(dataContext.classification)}</span>
            <span>{formatLiveOperations(dataContext.live_operations)}</span>
            <span><Clock3 size={15} /> As of {formatTimestamp(dataContext.as_of)}</span>
          </div>
          <button
            type="button"
            className="sla-risk-refresh-button"
            onClick={refresh}
            disabled={loading}
          >
            <RefreshCw className={loading ? 'sla-risk-spinner' : ''} size={15} />
            Refresh
          </button>
        </div>
      </header>

      <section className="sla-risk-disclaimer" role="note">
        <Gauge size={19} />
        <div>
          <strong>Rule-based risk indicator — not a breach probability</strong>
          <p>
            Scores reflect transparent operational rules and must not be treated as
            production predictive accuracy or a guaranteed outcome.
          </p>
        </div>
      </section>

      {loading && (
        <section className="sla-risk-state-panel" role="status">
          <RefreshCw className="sla-risk-spinner" size={20} />
          <div>
            <strong>Loading SLA risk assessments</strong>
            <span>Applying the current synthetic snapshot to the risk engine.</span>
          </div>
        </section>
      )}

      {!loading && error && (
        <section className="sla-risk-state-panel sla-risk-error-panel" role="alert">
          <AlertCircle size={20} />
          <div>
            <strong>SLA risk data could not be loaded</strong>
            <span>{error}</span>
            <button type="button" onClick={retry}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        </section>
      )}

      {!loading && !error && data && (
        <>
          {warnings.length > 0 && (
            <section className="sla-risk-warning-panel" role="status">
              <AlertTriangle size={18} />
              <div>
                <strong>Data-quality warnings</strong>
                <ul>
                  {warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              </div>
            </section>
          )}

          {summary.total_orders === 0 ? (
            <section className="sla-risk-empty-panel">
              <Gauge size={22} />
              <strong>No SLA risk assessments are available</strong>
              <span>The API returned no order records for this snapshot.</span>
            </section>
          ) : (
            <>
              <section className="sla-risk-summary-grid">
                {summaryCards.map((item) => (
                  <SummaryCard key={item.key} item={item} value={summary[item.key]} />
                ))}
              </section>

              {allAssessmentsUnavailable && (
                <section className="sla-risk-empty-panel sla-risk-empty-panel--warning">
                  <AlertTriangle size={22} />
                  <strong>No reliable risk score could be produced</strong>
                  <span>
                    Every evaluated order is unavailable because essential evidence is missing or invalid.
                    These orders are not classified as Low risk.
                  </span>
                </section>
              )}

              {allOrdersExcluded && (
                <section className="sla-risk-empty-panel">
                  <XCircle size={22} />
                  <strong>All orders were excluded from active risk scoring</strong>
                  <span>
                    Delivered, cancelled, delivery-failed, or other non-active orders are intentionally
                    excluded and are not classified as Low risk.
                  </span>
                </section>
              )}

              {availablePredictions.length > 0 && (
                <section className="sla-risk-chart-panel">
                  <div className="sla-risk-section-heading">
                    <div>
                      <span>AVAILABLE ASSESSMENTS</span>
                      <h3>Risk distribution</h3>
                      <p>Counts are calculated only from available assessments.</p>
                    </div>
                  </div>
                  <div className="sla-risk-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={riskDistribution}
                        margin={{ top: 8, right: 18, bottom: 8, left: 0 }}
                      >
                        <CartesianGrid stroke="#dce5ef" strokeDasharray="3 3" vertical={false} />
                        <XAxis dataKey="label" axisLine={false} tickLine={false} />
                        <YAxis allowDecimals={false} axisLine={false} tickLine={false} />
                        <Tooltip formatter={(value) => [formatInteger(value), 'Assessments']} />
                        <Bar dataKey="count" fill="#7771e8" radius={[7, 7, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </section>
              )}

              {availablePredictions.length > 0 && (
                <section className="sla-risk-table-panel">
                  <div className="sla-risk-section-heading">
                    <div>
                      <span>ACTIVE ORDER RISKS</span>
                      <h3>Available assessments</h3>
                      <p>Select an order to review its transparent contributors.</p>
                    </div>
                    <span className="sla-risk-count">{availablePredictions.length} available</span>
                  </div>
                  <div className="sla-risk-table-wrap">
                    <table className="sla-risk-table">
                      <thead>
                        <tr>
                          <th>Order ID</th>
                          <th>Risk score</th>
                          <th>Risk band</th>
                          <th>Time to promise</th>
                          <th>Current stage</th>
                          <th>Clipped</th>
                          <th>Details</th>
                        </tr>
                      </thead>
                      <tbody>
                        {availablePredictions.map((prediction) => (
                          <tr
                            key={prediction?.order_id}
                            className={
                              selectedPrediction?.order_id === prediction?.order_id
                                ? 'is-selected'
                                : ''
                            }
                          >
                            <td><strong>{getText(prediction?.order_id) || '—'}</strong></td>
                            <td>{formatScore(prediction)}</td>
                            <td><RiskBadge risk={prediction?.risk} /></td>
                            <td>{formatRemainingMinutes(prediction?.remaining_minutes)}</td>
                            <td>{getText(prediction?.current_stage) || 'Unavailable'}</td>
                            <td>{prediction?.score_clipped ? 'Yes' : 'No'}</td>
                            <td>
                              <button
                                type="button"
                                onClick={() => setSelectedOrderId(prediction?.order_id)}
                                aria-label={`View details for ${prediction?.order_id}`}
                              >
                                View <ChevronRight size={14} />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {selectedPrediction && (
                <section className="sla-risk-detail-panel">
                  <div className="sla-risk-section-heading">
                    <div>
                      <span>SELECTED ORDER</span>
                      <h3>{getText(selectedPrediction.order_id) || 'Order details'}</h3>
                      <p>Contributor values are returned directly by the scoring engine.</p>
                    </div>
                    <RiskBadge risk={selectedPrediction.risk} />
                  </div>
                  <div className="sla-risk-detail-summary">
                    <div>
                      <span>Order status</span>
                      <strong>{getText(selectedPrediction.order_status) || 'Unavailable'}</strong>
                    </div>
                    <div>
                      <span>Current stage</span>
                      <strong>{getText(selectedPrediction.current_stage) || 'Unavailable'}</strong>
                    </div>
                    <div>
                      <span>Risk score</span>
                      <strong>{formatScore(selectedPrediction)}</strong>
                    </div>
                    <div>
                      <span>Raw score</span>
                      <strong>
                        {typeof selectedPrediction.raw_score === 'number'
                          ? selectedPrediction.raw_score
                          : 'Unavailable'}
                      </strong>
                    </div>
                    <div>
                      <span>Time to promise</span>
                      <strong>{formatRemainingMinutes(selectedPrediction.remaining_minutes)}</strong>
                    </div>
                    <div>
                      <span>Benchmark</span>
                      <strong>
                        {selectedPrediction.data_quality?.historical_benchmark_available
                          ? `${selectedPrediction.data_quality.historical_benchmark_record_count ?? 0} valid`
                          : 'Unavailable'}
                      </strong>
                    </div>
                  </div>
                  <ContributorList contributors={selectedPrediction.contributors} />
                  {getArray(selectedPrediction.data_quality?.warnings).length > 0 && (
                    <div className="sla-risk-detail-warnings">
                      <strong>Data-quality warnings</strong>
                      <ul>
                        {getArray(selectedPrediction.data_quality.warnings).map((warning) => (
                          <li key={warning}>{warning}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </section>
              )}

              {unavailablePredictions.length > 0 && (
                <section className="sla-risk-unavailable-panel">
                  <div className="sla-risk-section-heading">
                    <div>
                      <span>UNAVAILABLE ASSESSMENTS</span>
                      <h3>Missing or invalid evidence</h3>
                      <p>These orders are not treated as low risk.</p>
                    </div>
                    <span className="sla-risk-count">{unavailablePredictions.length} unavailable</span>
                  </div>
                  <div className="sla-risk-unavailable-list">
                    {unavailablePredictions.map((prediction) => (
                      <article key={prediction?.order_id}>
                        <div>
                          <strong>{getText(prediction?.order_id) || 'Unknown order'}</strong>
                          <span>{getText(prediction?.order_status) || 'Unknown status'}</span>
                        </div>
                        <p>{getText(prediction?.reason) || 'Unavailable reason not returned.'}</p>
                        {getArray(prediction?.data_quality?.essential_fields_missing).length > 0 && (
                          <small>
                            Missing: {prediction.data_quality.essential_fields_missing.join(', ')}
                          </small>
                        )}
                        {getArray(prediction?.data_quality?.warnings).length > 0 && (
                          <ul>
                            {prediction.data_quality.warnings.map((warning) => (
                              <li key={warning}>{warning}</li>
                            ))}
                          </ul>
                        )}
                      </article>
                    ))}
                  </div>
                </section>
              )}

              {excludedPredictions.length > 0 && (
                <section className="sla-risk-excluded-panel">
                  <div className="sla-risk-section-heading">
                    <div>
                      <span>EXCLUDED ORDERS</span>
                      <h3>Not eligible for active risk scoring</h3>
                      <p>Excluded orders are not displayed as low risk.</p>
                    </div>
                  </div>
                  <div className="sla-risk-excluded-grid">
                    {Object.entries(excludedByStatus).map(([status, count]) => (
                      <article key={status}>
                        <span>{status}</span>
                        <strong>{formatInteger(count)}</strong>
                      </article>
                    ))}
                  </div>
                </section>
              )}

              <ScoringDefinitions definitions={scoringDefinitions} />
            </>
          )}
        </>
      )}
    </div>
  )
}
