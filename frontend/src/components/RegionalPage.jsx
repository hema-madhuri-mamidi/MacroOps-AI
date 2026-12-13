import { useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Clock3,
  Database,
  Filter,
  Package,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Store,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { getRegionalCrossStore } from '../api'
import './RegionalPage.css'

const regionalKpiCards = [
  { key: 'total_orders', icon: Package, tone: 'blue' },
  { key: 'delivered_orders', icon: CheckCircle2, tone: 'teal' },
  { key: 'failed_delivery_orders', icon: AlertTriangle, tone: 'coral' },
  { key: 'cancelled_orders', icon: AlertCircle, tone: 'neutral' },
  { key: 'in_progress_orders', icon: Clock3, tone: 'violet' },
  { key: 'sla_compliance', icon: CheckCircle2, tone: 'amber' },
  { key: 'historical_breached_orders', icon: AlertTriangle, tone: 'coral' },
  { key: 'active_at_risk_orders', icon: Clock3, tone: 'amber' },
  { key: 'active_breached_orders', icon: AlertCircle, tone: 'coral' },
]

const comparisonColumns = [
  { key: 'total_orders', label: 'Total orders' },
  { key: 'delivered_orders', label: 'Delivered' },
  { key: 'failed_delivery_orders', label: 'Failed-delivery orders' },
  { key: 'sla_compliance', label: 'SLA compliance' },
  { key: 'average_picking_time_minutes', label: 'Avg. picking' },
  { key: 'mis_pick_rate', label: 'Mis-pick rate' },
  { key: 'average_packing_time_minutes', label: 'Avg. packing' },
  { key: 'packing_issue_rate', label: 'Packing issue rate' },
  { key: 'inventory_mismatch_rate', label: 'Inventory mismatch' },
  { key: 'average_assignment_to_delivery_minutes', label: 'Avg. assignment to delivery' },
  { key: 'failed_delivery_attempt_count', label: 'Failed delivery attempts' },
  { key: 'unresolved_exceptions', label: 'Unresolved exceptions' },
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
  return getText(error?.message).trim() || 'Unable to load regional data.'
}

function isCancellationError(error) {
  return (
    error?.code === 'ERR_CANCELED'
    || error?.name === 'CanceledError'
    || getText(error?.message).toLowerCase() === 'canceled'
  )
}

function isRegionalResponse(data) {
  return (
    isObject(data)
    && isObject(data.regional)
    && isObject(data.regional.metrics)
    && isObject(data.metric_definitions)
    && Array.isArray(data.stores)
  )
}

function getMetric(metrics, key) {
  const metric = metrics?.[key]
  return isObject(metric)
    ? metric
    : {
      value: null,
      valid_record_count: 0,
      source_record_count: 0,
      available: false,
      reason: 'metric_unavailable',
    }
}

function metricValue(metric) {
  if (
    !metric
    || metric.available === false
    || metric.value === null
    || metric.value === undefined
  ) {
    return null
  }
  return typeof metric.value === 'number' ? metric.value : null
}

function formatMetricValue(metric, definition) {
  const value = metricValue(metric)
  if (value === null) return 'Unavailable'

  if (definition?.unit === 'percent') {
    return `${value.toFixed(2)}%`
  }
  if (definition?.unit === 'minutes') {
    return `${value.toFixed(2)} min`
  }
  return value.toLocaleString('en-IN')
}

function formatChartValue(value, name) {
  if (value === null || value === undefined) return 'Unavailable'
  if (name === 'SLA compliance') return `${Number(value).toFixed(2)}%`
  if (name.includes('time') || name.includes('delivery')) {
    return `${Number(value).toFixed(2)} min`
  }
  return Number(value).toLocaleString('en-IN')
}

function MetricCard({ metric, definition, icon: Icon, tone }) {
  const available = metric?.available !== false && metricValue(metric) !== null
  const validCount = metric?.valid_record_count
  const sourceCount = metric?.source_record_count

  return (
    <article className={`regional-kpi-card regional-kpi-card--${tone}`}>
      <span className="regional-kpi-icon"><Icon size={18} /></span>
      <span className="regional-kpi-label">{definition?.label || 'Metric'}</span>
      <strong>{formatMetricValue(metric, definition)}</strong>
      <small>
        {available
          ? `${getText(validCount)} valid / ${getText(sourceCount)} source`
          : metric?.reason || 'Unavailable'}
      </small>
    </article>
  )
}

function MetricCell({ metric, definition }) {
  const available = metric?.available !== false && metricValue(metric) !== null
  return (
    <div className="regional-table-metric">
      <strong>{formatMetricValue(metric, definition)}</strong>
      <small>
        {available
          ? `${getText(metric?.valid_record_count)} valid`
          : metric?.reason || 'Unavailable'}
      </small>
    </div>
  )
}

function SourceStatus({ name, status }) {
  const available = status?.available === true
  const missingColumns = getArray(status?.missing_columns)

  return (
    <article className={`regional-source-status${available ? '' : ' is-unavailable'}`}>
      <div>
        <Database size={15} />
        <strong>{name}</strong>
      </div>
      <span>{available ? 'Available' : 'Unavailable'}</span>
      <small>
        {getText(status?.record_count)} records
        {status?.reason ? ` · ${status.reason}` : ''}
      </small>
      {missingColumns.length > 0 && (
        <small>Missing columns: {missingColumns.join(', ')}</small>
      )}
    </article>
  )
}

export default function RegionalPage() {
  const [draftZone, setDraftZone] = useState('')
  const [draftStoreIds, setDraftStoreIds] = useState([])
  const [appliedFilters, setAppliedFilters] = useState({})
  const [catalogStores, setCatalogStores] = useState([])
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [requestNonce, setRequestNonce] = useState(0)

  useEffect(() => {
    const controller = new AbortController()

    getRegionalCrossStore(appliedFilters, { signal: controller.signal })
      .then((response) => {
        const body = response?.data
        if (!isRegionalResponse(body)) {
          throw new Error('The regional API returned an unsupported response.')
        }

        setData(body)
        if (Object.keys(appliedFilters).length === 0) {
          setCatalogStores(getArray(body.stores))
        }
      })
      .catch((requestError) => {
        if (
          controller.signal.aborted
          || isCancellationError(requestError)
        ) {
          return
        }
        setError(getApiErrorMessage(requestError))
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })

    return () => controller.abort()
  }, [appliedFilters, requestNonce])

  const catalogZones = useMemo(
    () => [
      ...new Set(
        catalogStores
          .map((store) => getText(store?.zone).trim())
          .filter(Boolean),
      ),
    ].sort(),
    [catalogStores],
  )

  const storeOptions = useMemo(
    () => catalogStores.filter((store) => (
      !draftZone
      || getText(store?.zone).trim().toLowerCase()
        === draftZone.toLowerCase()
    )),
    [catalogStores, draftZone],
  )

  const appliedStoreIds = getArray(appliedFilters.store_ids)
  const filtersDirty = (
    draftZone !== (appliedFilters.zone || '')
    || draftStoreIds.join('|') !== appliedStoreIds.join('|')
  )

  const stores = getArray(data?.stores)
  const regionalMetrics = isObject(data?.regional?.metrics)
    ? data.regional.metrics
    : {}
  const metricDefinitions = isObject(data?.metric_definitions)
    ? data.metric_definitions
    : {}
  const sources = isObject(data?.sources) ? data.sources : {}
  const warnings = getArray(data?.warnings)
  const selection = isObject(data?.selection) ? data.selection : {}

  const orderChartData = useMemo(
    () => stores.map((store) => {
      const metrics = isObject(store?.metrics) ? store.metrics : {}
      return {
        storeId: getText(store?.store_id) || 'Unknown',
        total_orders: metricValue(getMetric(metrics, 'total_orders')),
        delivered_orders: metricValue(getMetric(metrics, 'delivered_orders')),
        failed_delivery_orders: metricValue(
          getMetric(metrics, 'failed_delivery_orders'),
        ),
        cancelled_orders: metricValue(getMetric(metrics, 'cancelled_orders')),
        in_progress_orders: metricValue(
          getMetric(metrics, 'in_progress_orders'),
        ),
      }
    }),
    [stores],
  )

  const processChartData = useMemo(
    () => stores.map((store) => {
      const metrics = isObject(store?.metrics) ? store.metrics : {}
      return {
        storeId: getText(store?.store_id) || 'Unknown',
        average_picking_time_minutes: metricValue(
          getMetric(metrics, 'average_picking_time_minutes'),
        ),
        average_packing_time_minutes: metricValue(
          getMetric(metrics, 'average_packing_time_minutes'),
        ),
        average_assignment_to_delivery_minutes: metricValue(
          getMetric(metrics, 'average_assignment_to_delivery_minutes'),
        ),
      }
    }),
    [stores],
  )

  function toggleStore(storeId) {
    setDraftStoreIds((current) => (
      current.includes(storeId)
        ? current.filter((id) => id !== storeId)
        : [...current, storeId]
    ))
  }

  function applyFilters() {
    setLoading(true)
    setError('')
    setData(null)
    const nextFilters = {}
    if (draftZone) nextFilters.zone = draftZone
    if (draftStoreIds.length > 0) nextFilters.store_ids = draftStoreIds
    setAppliedFilters(nextFilters)
  }

  function clearFilters() {
    setLoading(true)
    setError('')
    setData(null)
    setDraftZone('')
    setDraftStoreIds([])
    setAppliedFilters({})
  }

  function retry() {
    setLoading(true)
    setError('')
    setData(null)
    setRequestNonce((current) => current + 1)
  }

  const appliedZoneLabel = selection.zone || 'All zones'
  const appliedStoreLabel = selection.store_id_filter_applied
    ? `${selection.selected_store_count ?? 0} selected`
    : 'All stores'

  return (
    <div className="regional-page">
      <header className="regional-hero">
        <div>
          <span className="regional-eyebrow">FULFILLMENT NETWORK</span>
          <h2>Regional Cross-Store Intelligence</h2>
          <p>
            Compare actual operational metrics across selected stores and zones.
          </p>
        </div>
        <span className="regional-synthetic-badge">
          <ShieldCheck size={15} />
          Synthetic Snapshot — Not Live Operations
        </span>
      </header>

      <section className="regional-filter-panel">
        <div className="regional-filter-heading">
          <span className="regional-filter-icon"><Filter size={17} /></span>
          <div>
            <h3>Regional filters</h3>
            <p>One applied filter set drives the summary, charts and comparison table.</p>
          </div>
        </div>

        <div className="regional-filter-grid">
          <label className="regional-zone-filter">
            <span>Zone</span>
            <select
              value={draftZone}
              onChange={(event) => {
                setDraftZone(event.target.value)
                setDraftStoreIds([])
              }}
            >
              <option value="">All zones</option>
              {catalogZones.map((zone) => (
                <option key={zone} value={zone}>{zone}</option>
              ))}
            </select>
          </label>

          <fieldset className="regional-store-filter">
            <legend>Stores</legend>
            <div className="regional-store-options">
              {storeOptions.length > 0 ? storeOptions.map((store) => {
                const storeId = getText(store?.store_id)
                return (
                  <label key={storeId}>
                    <input
                      type="checkbox"
                      checked={draftStoreIds.includes(storeId)}
                      onChange={() => toggleStore(storeId)}
                    />
                    <span>
                      <strong>{getText(store?.store_name) || storeId}</strong>
                      <small>{storeId}</small>
                    </span>
                  </label>
                )
              }) : (
                <span className="regional-store-empty">
                  Store options are unavailable.
                </span>
              )}
            </div>
          </fieldset>

          <div className="regional-filter-actions">
            <button
              type="button"
              className="regional-primary-button"
              onClick={applyFilters}
              disabled={loading || !filtersDirty}
            >
              <Filter size={15} /> Apply filters
            </button>
            <button
              type="button"
              className="regional-secondary-button"
              onClick={clearFilters}
              disabled={
                loading
                || (
                  !draftZone
                  && draftStoreIds.length === 0
                  && Object.keys(appliedFilters).length === 0
                )
              }
            >
              <RotateCcw size={15} /> Clear
            </button>
          </div>
        </div>

        <div className="regional-applied-filter">
          <span>Applied: {appliedZoneLabel} · {appliedStoreLabel}</span>
          {selection.empty_selection && <strong>No matching stores</strong>}
        </div>
      </section>

      {loading && (
        <section className="regional-state-panel" role="status">
          <RefreshCw className="regional-spinner" size={20} />
          <div>
            <strong>Loading regional data</strong>
            <span>Applying the selected filters to the project datasets.</span>
          </div>
        </section>
      )}

      {!loading && error && (
        <section className="regional-state-panel regional-error-panel" role="alert">
          <AlertCircle size={20} />
          <div>
            <strong>Regional data could not be loaded</strong>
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
            <section className="regional-warning-panel" role="status">
              <AlertTriangle size={18} />
              <div>
                <strong>Data quality warnings</strong>
                <ul>
                  {warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              </div>
            </section>
          )}

          {selection.empty_selection ? (
            <section className="regional-empty-panel">
              <Store size={22} />
              <strong>No stores matched the applied filters</strong>
              <span>Change the zone or store selection and apply the filters again.</span>
            </section>
          ) : (
            <>
              <section className="regional-summary-section">
                <div className="regional-section-heading">
                  <div>
                    <span>SELECTED REGION</span>
                    <h3>Regional KPI summary</h3>
                    <p>Metrics are aggregated across the currently selected stores.</p>
                  </div>
                  <span className="regional-store-count">
                    {selection.selected_store_count ?? stores.length} stores
                  </span>
                </div>
                <div className="regional-kpi-grid">
                  {regionalKpiCards.map(({ key, icon, tone }) => (
                    <MetricCard
                      key={key}
                      metric={getMetric(regionalMetrics, key)}
                      definition={metricDefinitions[key]}
                      icon={icon}
                      tone={tone}
                    />
                  ))}
                </div>
              </section>

              <section className="regional-chart-grid">
                <article className="regional-chart-panel">
                  <div className="regional-panel-heading">
                    <span><Package size={17} /></span>
                    <div>
                      <h3>Order outcomes by store</h3>
                      <p>Actual order-status counts for the applied selection.</p>
                    </div>
                  </div>
                  <div className="regional-chart-container">
                    {stores.length > 0 ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={orderChartData}
                          layout="vertical"
                          margin={{ top: 6, right: 18, bottom: 6, left: 4 }}
                        >
                          <CartesianGrid horizontal={false} stroke="#dce5ef" />
                          <XAxis type="number" allowDecimals={false} axisLine={false} tickLine={false} />
                          <YAxis type="category" dataKey="storeId" width={62} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(value, name) => [formatChartValue(value, name), name]} />
                          <Legend />
                          <Bar dataKey="total_orders" name="Total orders" fill="#5688c7" />
                          <Bar dataKey="delivered_orders" name="Delivered" fill="#20b8a6" />
                          <Bar dataKey="failed_delivery_orders" name="Failed-delivery orders" fill="#e76f79" />
                          <Bar dataKey="cancelled_orders" name="Cancelled" fill="#8795a8" />
                          <Bar dataKey="in_progress_orders" name="In progress" fill="#7771e8" />
                        </BarChart>
                      </ResponsiveContainer>
                    ) : (
                      <span className="regional-chart-empty">No store metrics are available.</span>
                    )}
                  </div>
                </article>

                <article className="regional-chart-panel">
                  <div className="regional-panel-heading">
                    <span><Clock3 size={17} /></span>
                    <div>
                      <h3>Process durations by store</h3>
                      <p>Average valid timestamp-pair durations in minutes.</p>
                    </div>
                  </div>
                  <div className="regional-chart-container">
                    {stores.length > 0 ? (
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={processChartData}
                          layout="vertical"
                          margin={{ top: 6, right: 18, bottom: 6, left: 4 }}
                        >
                          <CartesianGrid horizontal={false} stroke="#dce5ef" />
                          <XAxis type="number" axisLine={false} tickLine={false} />
                          <YAxis type="category" dataKey="storeId" width={62} axisLine={false} tickLine={false} />
                          <Tooltip formatter={(value, name) => [formatChartValue(value, name), name]} />
                          <Legend />
                          <Bar dataKey="average_picking_time_minutes" name="Picking time" fill="#20b8a6" />
                          <Bar dataKey="average_packing_time_minutes" name="Packing time" fill="#7771e8" />
                          <Bar dataKey="average_assignment_to_delivery_minutes" name="Assignment to delivery" fill="#5688c7" />
                        </BarChart>
                      </ResponsiveContainer>
                    ) : (
                      <span className="regional-chart-empty">No process durations are available.</span>
                    )}
                  </div>
                </article>
              </section>

              <section className="regional-comparison-panel">
                <div className="regional-section-heading">
                  <div>
                    <span>STORE COMPARISON</span>
                    <h3>Selected-store metrics</h3>
                    <p>Unavailable values remain unavailable; they are never treated as zero.</p>
                  </div>
                  <span className="regional-store-count">{stores.length} rows</span>
                </div>
                <div className="regional-table-wrap">
                  <table className="regional-table">
                    <thead>
                      <tr>
                        <th>Store name</th>
                        <th>Store ID</th>
                        {comparisonColumns.map((column) => (
                          <th key={column.key}>{column.label}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {stores.map((store) => {
                        const metrics = isObject(store?.metrics) ? store.metrics : {}
                        return (
                          <tr key={store?.store_id}>
                            <td><strong>{getText(store?.store_name) || '—'}</strong></td>
                            <td>{getText(store?.store_id) || '—'}</td>
                            {comparisonColumns.map((column) => (
                              <td key={column.key}>
                                <MetricCell
                                  metric={getMetric(metrics, column.key)}
                                  definition={metricDefinitions[column.key]}
                                />
                              </td>
                            ))}
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="regional-data-quality-panel">
                <div className="regional-section-heading">
                  <div>
                    <span>DATA QUALITY</span>
                    <h3>Source availability</h3>
                    <p>Source status and missing-data reasons returned by the API.</p>
                  </div>
                </div>
                <div className="regional-source-grid">
                  {Object.entries(sources).map(([name, status]) => (
                    <SourceStatus key={name} name={name} status={status} />
                  ))}
                </div>
              </section>

              <details className="regional-definitions-panel">
                <summary>
                  <span>Metric definitions and formulas</span>
                  <small>Uses the API response definitions</small>
                </summary>
                <div className="regional-definition-grid">
                  {Object.entries(metricDefinitions).map(([key, definition]) => (
                    <article key={key}>
                      <strong>{definition?.label || key}</strong>
                      <code>{definition?.formula || 'Formula unavailable'}</code>
                      <span>Denominator: {definition?.denominator || 'Unavailable'}</span>
                      <small>
                        Sources: {getArray(definition?.source_datasets).join(', ') || 'Unavailable'}
                      </small>
                    </article>
                  ))}
                </div>
              </details>
            </>
          )}
        </>
      )}
    </div>
  )
}
