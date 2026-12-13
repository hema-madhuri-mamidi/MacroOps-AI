
import { lazy, Suspense, useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Bot,
  Boxes,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Eye,
  FileText,
  Gauge,
  Handshake,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Package,
  RefreshCw,
  RotateCcw,
  Search,
  Send,
  Sparkles,
  ShieldCheck,
  Store,
  Truck,
  X,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  askSopAssistant,
  assignException,
  getExceptions,
  getExceptionDetails,
  getKpis,
  getSlaOrders,
  getSlaSummary,
  getStores,
  resolveException,
  submitExceptionApproval,
} from './api'
import CopilotPage from './components/CopilotPage'
import FrontlineAssistantPage from './components/FrontlineAssistantPage'
import RegionalPage from './components/RegionalPage'
import SlaRiskPage from './components/SlaRiskPage'
import './App.css'

const ReactMarkdown = lazy(() => import('react-markdown'))

const navigation = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'sla', label: 'SLA Monitoring', icon: Clock3 },
  { id: 'sla-risk', label: 'SLA Risk Intelligence', icon: Gauge },
  { id: 'exceptions', label: 'Exceptions', icon: AlertTriangle },
  { id: 'stores', label: 'Store Performance', icon: Store },
  { id: 'regional', label: 'Regional Intelligence', icon: Boxes },
  { id: 'copilot', label: 'Operational Copilot', icon: Sparkles },
  { id: 'frontline', label: 'Frontline Assistant', icon: Handshake },
  { id: 'assistant', label: 'SOP AI Assistant', icon: Bot },
]

const exceptionStatusConfig = [
  { value: 'Resolved/Closed', label: 'Resolved / Closed', color: '#20B8A6' },
  { value: 'Under Investigation', label: 'Under Investigation', color: '#7771E8' },
  { value: 'Open', label: 'Open', color: '#5688C7' },
  { value: 'Pending Approval', label: 'Pending Approval', color: '#F3A64A' },
]

const exceptionCategoryColors = [
  '#5688C7',
  '#20B8A6',
  '#7771E8',
  '#F3A64A',
  '#E76F79',
  '#4F9D55',
  '#409DAD',
  '#A577C7',
]

const allowedApprovalDecisions = ['Approved', 'Rejected', 'Edited']

const suggestedSopQuestions = [
  'What should operations staff do when an order is delayed?',
  'How should a picking delay be handled?',
  'What should staff do when a rider is unavailable?',
]

const number = (value) =>
  typeof value === 'number' ? value.toLocaleString('en-IN') : value ?? '—'

const percent = (value) =>
  typeof value === 'number' ? `${value.toFixed(2)}%` : '—'

function getApiErrorMessage(error, fallback) {
  const detail = error.response?.data?.detail
  if (typeof detail === 'string' && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => item.msg).filter(Boolean)
    if (messages.length) return messages.join(' ')
  }
  return error.message || fallback
}

function formatExceptionDateTime(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date)
}

const slaStatusConfig = [
  { name: 'On Time', color: '#20B8A6' },
  { name: 'Breached', color: '#E76F79' },
  { name: 'Not Applicable', color: '#9AA6B2' },
  { name: 'At Risk', color: '#F3A64A' },
]

const storeChartColors = ['#5688C7', '#20B8A6', '#7771E8', '#F3A64A', '#E76F79', '#4F9D55']
const storeExceptionStatusConfig = [
  { value: 'Resolved/Closed', key: 'resolvedClosed', label: 'Resolved / Closed', color: '#20B8A6' },
  { value: 'Under Investigation', key: 'underInvestigation', label: 'Under Investigation', color: '#7771E8' },
  { value: 'Open', key: 'open', label: 'Open', color: '#5688C7' },
  { value: 'Pending Approval', key: 'pendingApproval', label: 'Pending Approval', color: '#F3A64A' },
]

function getArray(data) {
  if (Array.isArray(data)) return data
  if (Array.isArray(data?.items)) return data.items
  if (Array.isArray(data?.data)) return data.data
  return []
}

function formatSlaDateTime(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date)
}

function buildSlaVisualData(orders) {
  const counts = new Map(slaStatusConfig.map(({ name }) => [name, 0]))
  const stageCounts = new Map()
  const statusNames = new Map(slaStatusConfig.map(({ name }) => [name.toLowerCase(), name]))

  orders.forEach((order) => {
    const status = statusNames.get(String(order.sla_status || '').trim().toLowerCase())
    if (!status) return

    counts.set(status, counts.get(status) + 1)
    const stage = String(order.current_stage || 'Unknown').trim() || 'Unknown'
    const stageStatusCounts = stageCounts.get(stage) || new Map()
    stageStatusCounts.set(status, (stageStatusCounts.get(status) || 0) + 1)
    stageCounts.set(stage, stageStatusCounts)
  })

  const distribution = slaStatusConfig.map(({ name, color }) => ({
    name,
    value: counts.get(name),
    color,
  }))
  const stages = [...stageCounts.entries()]
    .map(([stage, stageStatusCounts]) => {
      const row = { stage }
      slaStatusConfig.forEach(({ name }) => {
        row[name] = stageStatusCounts.get(name) || 0
      })
      return row
    })
    .sort((a, b) => a.stage.localeCompare(b.stage))

  return { distribution, stages, recognizedStatusCount: distribution.reduce((sum, item) => sum + item.value, 0) }
}

function MetricCard({ title, value, subtitle, icon: Icon, tone = 'blue' }) {
  return (
    <article className="metric-card">
      <div className="metric-top">
        <span className={`metric-icon ${tone}`}>
          <Icon size={19} />
        </span>
        <span className="metric-label">{title}</span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-subtitle">{subtitle}</div>
    </article>
  )
}

function SectionHeading({ eyebrow, title, description, action }) {
  return (
    <div className="section-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
      {action}
    </div>
  )
}

function StatusPill({ status }) {
  const value = String(status || 'Unknown')
  const normalized = value.toLowerCase()
  let className = 'neutral'

  if (normalized.includes('resolved') || normalized.includes('closed') || normalized.includes('delivered')) {
    className = 'success'
  } else if (normalized.includes('breach') || normalized.includes('critical') || normalized.includes('reject')) {
    className = 'danger'
  } else if (normalized.includes('risk') || normalized.includes('pending') || normalized.includes('open')) {
    className = 'warning'
  } else if (normalized.includes('assign') || normalized.includes('progress') || normalized.includes('approv')) {
    className = 'info'
  }

  return <span className={`status-pill ${className}`}>{value}</span>
}

function buildExceptionChartData(exceptions) {
  const categories = new Map()
  const statusSet = new Set()

  exceptions.forEach((item) => {
    const category = String(item.category || 'Uncategorized')
    const status = String(item.status || 'Not recorded')
    const counts = categories.get(category) || new Map()

    counts.set(status, (counts.get(status) || 0) + 1)
    categories.set(category, counts)
    statusSet.add(status)
  })

  const statuses = [...statusSet].sort((a, b) => a.localeCompare(b))
  const data = [...categories.entries()]
    .map(([category, counts]) => {
      const row = { category }
      statuses.forEach((status) => {
        row[status] = counts.get(status) || 0
      })
      return row
    })
    .sort((a, b) => {
      const count = (row) => statuses.reduce((sum, status) => sum + row[status], 0)
      return count(b) - count(a)
    })

  return { data, statuses }
}

function buildExceptionAnalytics(exceptions) {
  const statusCounts = new Map(exceptionStatusConfig.map(({ value }) => [value, 0]))
  const categoryCounts = new Map()
  const statusValues = new Map(
    exceptionStatusConfig.map(({ value }) => [value.toLowerCase(), value])
  )

  exceptions.forEach((item) => {
    const status = statusValues.get(String(item.status || '').trim().toLowerCase())
    if (status) {
      statusCounts.set(status, statusCounts.get(status) + 1)
    }

    const category = String(item.category || '').trim()
    if (category) {
      categoryCounts.set(category, (categoryCounts.get(category) || 0) + 1)
    }
  })

  const statusData = exceptionStatusConfig.map(({ value, label, color }) => ({
    value,
    name: label,
    count: statusCounts.get(value),
    color,
  }))
  const categoryData = [...categoryCounts.entries()]
    .map(([category, count]) => ({ category, count }))
    .sort((a, b) => b.count - a.count || a.category.localeCompare(b.category))
    .map((item, index) => ({
      ...item,
      color: exceptionCategoryColors[index % exceptionCategoryColors.length],
    }))

  return { statusData, categoryData }
}

function ExceptionStatusPill({ status }) {
  const value = String(status || 'Unknown')
  const normalized = value.toLowerCase()
  const tone = normalized === 'resolved/closed' ? 'resolved'
    : normalized === 'under investigation' ? 'investigating'
      : normalized === 'pending approval' ? 'pending'
        : normalized === 'open' ? 'open' : 'unknown'

  return <span className={`exception-status-pill ${tone}`}>{value}</span>
}

function buildOrderStatusData(orders, expectedTotal) {
  if (
    !Array.isArray(orders) ||
    !Number.isInteger(expectedTotal) ||
    expectedTotal < 0 ||
    orders.length !== expectedTotal
  ) {
    return null
  }

  const orderIds = new Set()
  const statusCounts = new Map()

  for (const order of orders) {
    const orderId = typeof order?.order_id === 'string' ? order.order_id.trim() : ''
    const status = typeof order?.order_status === 'string' ? order.order_status.trim() : ''

    if (!orderId || !status || orderIds.has(orderId)) return null

    orderIds.add(orderId)
    statusCounts.set(status, (statusCounts.get(status) || 0) + 1)
  }

  const colors = {
    delivered: '#20B8A6',
    'in progress': '#5688C7',
    cancelled: '#E76F79',
    'delivery failed': '#F3A64A',
  }

  return [...statusCounts.entries()]
    .map(([status, count], index) => ({
      status,
      count,
      color: colors[status.toLowerCase()] || ['#20B8A6', '#7771E8', '#F3A64A', '#E76F79', '#5688C7'][index % 5],
    }))
    .sort((a, b) => b.count - a.count)
}

function getExceptionStatusColor(status, index) {
  const normalized = status.toLowerCase()

  if (normalized.includes('resolved') || normalized.includes('closed')) return '#20B8A6'
  if (normalized.includes('pending') || normalized.includes('open')) return '#F3A64A'
  if (normalized.includes('investigation') || normalized.includes('approv')) return '#7771E8'
  if (normalized.includes('breach') || normalized.includes('reject') || normalized.includes('critical')) return '#E76F79'

  return ['#20B8A6', '#7771E8', '#F3A64A', '#E76F79', '#5688C7'][index % 5]
}

function Overview({ kpis, sla, exceptions, stores, slaOrders, slaOrdersError, onNavigate }) {
  const slaChartData = sla ? [
    { name: 'On time', label: 'Delivered on time', value: sla.on_time_delivered ?? 0, color: '#20B8A6' },
    { name: 'Late', label: 'Delivered late', value: sla.delivered_late ?? 0, color: '#E76F79' },
    { name: 'Active', label: 'Active orders', value: sla.active_orders ?? 0, color: '#7771E8' },
  ] : []
  const orderStatusData = buildOrderStatusData(slaOrders, kpis?.total_orders)
  const exceptionChart = buildExceptionChartData(exceptions)
  const exceptionChartHeight = Math.max(300, exceptionChart.data.length * 42 + 68)

  return (
    <div className="overview-page">
      <header className="overview-hero">
        <div className="overview-hero-copy">
          <span className="overview-eyebrow">LAST-MILE OPERATIONS</span>
          <h2>Operations command centre</h2>
          <p>Fulfillment, delivery SLA and exception intelligence from your operational dataset.</p>
        </div>
        <div className="overview-hero-actions">
          <span className="overview-dataset-badge"><Boxes size={15} /> Synthetic dataset</span>
          <button className="overview-refresh" onClick={() => window.location.reload()} aria-label="Refresh dashboard data">
            <RefreshCw size={15} /> Refresh data
          </button>
        </div>
      </header>

      <div className="metric-grid overview-metric-grid">
        <MetricCard title="Total Orders" value={number(kpis?.total_orders)} subtitle="Orders in dataset" icon={Package} />
        <MetricCard title="Delivered Orders" value={number(kpis?.delivered_orders)} subtitle="Successfully delivered" icon={CheckCircle2} tone="green" />
        <MetricCard title="SLA At Risk" value={number(kpis?.sla_at_risk_orders)} subtitle="Total orders flagged at risk" icon={AlertTriangle} tone="orange" />
        <MetricCard title="SLA Breached" value={number(kpis?.sla_breached_orders)} subtitle="Orders beyond SLA" icon={AlertCircle} tone="red" />
        <MetricCard title="On-time Delivery" value={percent(kpis?.on_time_delivery_rate)} subtitle="Delivery performance" icon={Truck} tone="purple" />
        <MetricCard title="Unresolved Exceptions" value={number(kpis?.unresolved_exceptions)} subtitle="Require operational attention" icon={Activity} tone="orange" />
      </div>

      <div className="overview-chart-grid">
        <section className="panel overview-panel overview-order-status-panel">
          <div className="panel-heading">
            <div>
              <h3>Order status mix</h3>
              <p>Distribution across returned order records</p>
            </div>
            <span className="panel-icon overview-panel-icon teal"><Package size={18} /></span>
          </div>
          {orderStatusData?.length ? (
            <div className="order-status-content">
              <div className="order-status-donut">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Tooltip
                      formatter={(value, name) => [`${number(value)} orders`, name]}
                      contentStyle={{ border: '1px solid #e6ecf2', borderRadius: 10, boxShadow: '0 8px 24px rgba(24, 38, 59, 0.12)' }}
                    />
                    <Pie
                      data={orderStatusData}
                      dataKey="count"
                      nameKey="status"
                      innerRadius="66%"
                      outerRadius="88%"
                      paddingAngle={3}
                      stroke="#fff"
                      strokeWidth={3}
                    >
                      {orderStatusData.map((item) => (
                        <Cell key={item.status} fill={item.color} />
                      ))}
                    </Pie>
                  </PieChart>
                </ResponsiveContainer>
                <div className="order-status-donut-label">
                  <strong>{number(slaOrders.length)}</strong>
                  <span>orders</span>
                </div>
              </div>
              <ul className="order-status-legend">
                {orderStatusData.map((item) => (
                  <li key={item.status}>
                    <i style={{ backgroundColor: item.color }} />
                    <span>{item.status}</span>
                    <strong>{number(item.count)}</strong>
                  </li>
                ))}
              </ul>
            </div>
          ) : (
            <div className="overview-chart-empty order-status-empty">
              {slaOrdersError ? (
                <>Order status data could not be loaded: {slaOrdersError}</>
              ) : slaOrders === null ? (
                'Loading order records…'
              ) : orderStatusData === null ? (
                'A complete order-status breakdown could not be verified from the returned records.'
              ) : (
                'No order records are available to chart.'
              )}
            </div>
          )}
        </section>

        <section className="panel overview-panel overview-sla-panel">
          <div className="panel-heading">
            <div>
              <h3>SLA Delivery Summary</h3>
              <p>Delivered on time, delivered late and currently active</p>
            </div>
            <span className="panel-icon overview-panel-icon teal"><Clock3 size={18} /></span>
          </div>
          {slaChartData.length > 0 ? (
            <>
              <div className="chart-area overview-sla-chart">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={slaChartData} margin={{ top: 12, right: 16, left: -12, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e9eef4" />
                    <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#77869a', fontSize: 11 }} />
                    <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#77869a', fontSize: 11 }} />
                    <Tooltip
                      cursor={{ fill: '#f2f6f9' }}
                      labelFormatter={(label) => slaChartData.find((entry) => entry.name === label)?.label || label}
                      formatter={(value) => [number(value), 'Orders']}
                      contentStyle={{ border: '1px solid #e6ecf2', borderRadius: 10, boxShadow: '0 8px 24px rgba(24, 38, 59, 0.12)' }}
                    />
                    <Bar dataKey="value" name="Orders" radius={[7, 7, 2, 2]} maxBarSize={58}>
                      {slaChartData.map((entry) => (
                        <Cell key={entry.name} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="overview-chart-legend" aria-label="SLA chart legend">
                {slaChartData.map((entry) => (
                  <span key={entry.name}><i style={{ backgroundColor: entry.color }} />{entry.label}</span>
                ))}
              </div>
            </>
          ) : (
            <div className="overview-chart-empty">SLA summary data is unavailable.</div>
          )}
          <div className="sla-summary-strip">
            <div><span>Compliance rate</span><strong>{percent(sla?.sla_compliance_rate)}</strong></div>
            <div><span>Active at risk</span><strong>{number(sla?.active_at_risk)}</strong></div>
            <div><span>Active breached</span><strong>{number(sla?.active_breached)}</strong></div>
          </div>
        </section>

        <section className="panel overview-panel overview-exceptions-chart-panel">
          <div className="panel-heading">
            <div>
              <h3>Exceptions by category</h3>
              <p>Records grouped by category and current status</p>
            </div>
            <span className="panel-icon overview-panel-icon violet"><AlertTriangle size={18} /></span>
          </div>
          {exceptionChart.data.length > 0 ? (
            <div className="overview-exception-chart" style={{ height: exceptionChartHeight }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={exceptionChart.data}
                  layout="vertical"
                  margin={{ top: 4, right: 18, left: 4, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e9eef4" />
                  <XAxis type="number" allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#77869a', fontSize: 11 }} />
                  <YAxis type="category" dataKey="category" width={166} interval={0} axisLine={false} tickLine={false} tick={{ fill: '#64748b', fontSize: 11 }} />
                  <Tooltip
                    cursor={{ fill: '#f2f6f9' }}
                    formatter={(value, name) => [number(value), name]}
                    contentStyle={{ border: '1px solid #e6ecf2', borderRadius: 10, boxShadow: '0 8px 24px rgba(24, 38, 59, 0.12)' }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11, color: '#64748b', paddingTop: 8 }} />
                  {exceptionChart.statuses.map((status, index) => (
                    <Bar
                      key={status}
                      dataKey={status}
                      name={status}
                      stackId="exceptions"
                      fill={getExceptionStatusColor(status, index)}
                      radius={index === exceptionChart.statuses.length - 1 ? [0, 5, 5, 0] : 0}
                      maxBarSize={25}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="overview-chart-empty">No exception records are available to chart.</div>
          )}
        </section>
      </div>

      <div className="overview-secondary-grid">
        <section className="panel overview-panel overview-snapshot-panel">
          <div className="panel-heading">
            <div>
              <h3>Operational snapshot</h3>
              <p>Processing and inventory indicators</p>
            </div>
            <span className="panel-icon overview-panel-icon blue"><Boxes size={18} /></span>
          </div>
          <div className="overview-snapshot-grid">
            <article className="overview-snapshot-item teal">
              <span className="overview-snapshot-icon"><Package size={17} /></span>
              <span className="overview-snapshot-label">Avg. picking time</span>
              <strong>{kpis?.average_picking_time_minutes ?? '—'}<small>min / order</small></strong>
            </article>
            <article className="overview-snapshot-item violet">
              <span className="overview-snapshot-icon"><Boxes size={17} /></span>
              <span className="overview-snapshot-label">Avg. packing time</span>
              <strong>{kpis?.average_packing_time_minutes ?? '—'}<small>min / order</small></strong>
            </article>
            <article className="overview-snapshot-item amber">
              <span className="overview-snapshot-icon"><AlertTriangle size={17} /></span>
              <span className="overview-snapshot-label">Inventory mismatches</span>
              <strong>{number(kpis?.inventory_mismatch_count)}<small>records</small></strong>
            </article>
            <article className="overview-snapshot-item blue">
              <span className="overview-snapshot-icon"><Activity size={17} /></span>
              <span className="overview-snapshot-label">Mismatch rate</span>
              <strong>{percent(kpis?.inventory_mismatch_rate)}<small>of inventory</small></strong>
            </article>
          </div>
        </section>

        <section className="panel overview-panel overview-recent-panel">
          <div className="panel-heading">
            <div>
              <h3>Recent exceptions</h3>
              <p>Latest records · {exceptions.length.toLocaleString('en-IN')} total</p>
            </div>
            <button className="text-button" onClick={() => onNavigate('exceptions')}>View all <ChevronRight size={15} /></button>
          </div>
          <div className="table-wrap">
            <table className="overview-recent-table">
              <thead><tr><th>Exception ID</th><th>Category</th><th>Order</th><th>Status</th></tr></thead>
              <tbody>
                {exceptions.slice(0, 5).map((item, index) => (
                  <tr key={item.exception_id || index}>
                    <td className="strong-cell" data-label="Exception">{item.exception_id || '—'}</td>
                    <td data-label="Category">{item.category || '—'}</td>
                    <td data-label="Order">{item.order_id || '—'}</td>
                    <td data-label="Status"><StatusPill status={item.status} /></td>
                  </tr>
                ))}
                {exceptions.length === 0 && <tr className="overview-empty-row"><td colSpan="4" className="empty-cell">No exception records available.</td></tr>}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel overview-panel overview-store-panel">
          <div className="panel-heading">
            <div>
              <h3>Store network</h3>
              <p>{stores.length.toLocaleString('en-IN')} stores in the backend response</p>
            </div>
            <button className="text-button" onClick={() => onNavigate('stores')}>View stores <ChevronRight size={15} /></button>
          </div>
          <div className="store-list">
            {stores.slice(0, 6).map((store, index) => (
              <div className="store-row" key={store.store_id || index}>
                <span className="store-avatar"><Store size={16} /></span>
                <div>
                  <strong>{store.store_name || store.name || store.store_id || `Store ${index + 1}`}</strong>
                  <small className="store-row-meta">
                    {store.store_id && <span className="store-meta-id">ID {store.store_id}</span>}
                    {store.zone && <span className="store-meta-zone">{store.zone}</span>}
                    {store.pincode && <span className="store-meta-pincode">PIN {store.pincode}</span>}
                    {!store.store_id && !store.zone && !store.pincode && 'Store location'}
                  </small>
                </div>
                <StatusPill status={store.status || 'Active'} />
              </div>
            ))}
            {stores.length === 0 && <p className="empty-cell">No store records available.</p>}
          </div>
        </section>
      </div>
    </div>
  )
}

function SlaPage({ sla, slaOrders, slaOrdersLoading, slaOrdersError }) {
  const [statusFilter, setStatusFilter] = useState('all')
  const [storeFilter, setStoreFilter] = useState('all')
  const [stageFilter, setStageFilter] = useState('all')
  const [activeOnly, setActiveOnly] = useState(false)
  const { distribution, stages, recognizedStatusCount } = buildSlaVisualData(slaOrders)
  const storeOptions = [...new Set(slaOrders.map((order) => order.store_id).filter(Boolean))]
    .map(String)
    .sort((a, b) => a.localeCompare(b))
  const stageOptions = [...new Set(slaOrders.map((order) => order.current_stage).filter(Boolean))]
    .map(String)
    .sort((a, b) => a.localeCompare(b))
  const statusOptions = [...new Set(slaOrders.map((order) => order.sla_status).filter(Boolean))]
    .map(String)
    .sort((a, b) => a.localeCompare(b))
  const filteredOrders = slaOrders.filter((order) => (
    (statusFilter === 'all' || String(order.sla_status || '') === statusFilter) &&
    (storeFilter === 'all' || String(order.store_id || '') === storeFilter) &&
    (stageFilter === 'all' || String(order.current_stage || '') === stageFilter) &&
    (!activeOnly || order.order_status === 'In Progress')
  ))
  const displayedOrders = filteredOrders.slice(0, 100)
  const chartHeight = Math.max(270, stages.length * 42 + 50)

  function resetFilters() {
    setStatusFilter('all')
    setStoreFilter('all')
    setStageFilter('all')
    setActiveOnly(false)
  }

  return (
    <div className="sla-page">
      <SectionHeading eyebrow="SERVICE LEVEL AGREEMENT" title="SLA Monitoring" description="Track delivery compliance, late orders and active SLA risks." />
      <div className="metric-grid three-grid sla-metric-grid">
        <MetricCard title="SLA Compliance" value={percent(sla?.sla_compliance_rate)} subtitle="Based on delivered orders" icon={ShieldCheck} tone="green" />
        <MetricCard title="Delivered Late" value={number(sla?.delivered_late)} subtitle="Late delivered orders" icon={Clock3} tone="orange" />
        <MetricCard title="Active At Risk" value={number(sla?.active_at_risk)} subtitle="Currently active at-risk orders" icon={AlertTriangle} tone="red" />
      </div>
      <section className="panel sla-summary-panel">
        <div className="sla-panel-heading">
          <div><h3>Operational summary</h3><p>Summary metrics from the SLA service.</p></div>
        </div>
        <div className="sla-summary-grid">
          <div><span>Total Orders</span><strong>{number(sla?.total_orders)}</strong></div>
          <div><span>Delivered Orders</span><strong>{number(sla?.delivered_orders)}</strong></div>
          <div><span>On-time Delivered</span><strong>{number(sla?.on_time_delivered)}</strong></div>
          <div><span>Total Breached</span><strong>{number(sla?.total_breached)}</strong></div>
          <div><span>Active Orders</span><strong>{number(sla?.active_orders)}</strong></div>
          <div><span>Active Breached</span><strong>{number(sla?.active_breached)}</strong></div>
        </div>
        <p className="sla-summary-note">Total breached includes all orders; active breached counts only orders currently In Progress.</p>
      </section>

      {slaOrdersError ? (
        <section className="panel sla-data-error" role="alert">
          <AlertCircle size={20} />
          <div><strong>Order analytics unavailable</strong><p>SLA status charts and the order table could not be loaded. {slaOrdersError}</p></div>
        </section>
      ) : slaOrdersLoading ? (
        <section className="panel sla-data-loading" role="status">
          <RefreshCw className="spin" size={19} /><span>Loading SLA order records...</span>
        </section>
      ) : (
        <>
          <div className="sla-analytics-grid">
            <section className="panel sla-chart-panel">
              <div className="sla-panel-heading">
                <div><h3>SLA Status Distribution</h3><p>Order counts by SLA status.</p></div>
                <span className="sla-chart-kicker">{number(recognizedStatusCount)} orders</span>
              </div>
              {recognizedStatusCount > 0 ? (
                <div className="sla-donut-layout">
                  <div className="sla-donut-chart">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie data={distribution} dataKey="value" nameKey="name" innerRadius="66%" outerRadius="88%" paddingAngle={3} stroke="none">
                          {distribution.map((item) => <Cell key={item.name} fill={item.color} />)}
                        </Pie>
                        <Tooltip formatter={(value) => [number(value), 'Orders']} />
                      </PieChart>
                    </ResponsiveContainer>
                    <div className="sla-donut-center"><strong>{number(recognizedStatusCount)}</strong><span>orders</span></div>
                  </div>
                  <div className="sla-chart-legend" aria-label="SLA status counts">
                    {distribution.map((item) => (
                      <div className="sla-legend-item" key={item.name}>
                        <span className="sla-legend-label"><i style={{ backgroundColor: item.color }} />{item.name}</span>
                        <strong>{number(item.value)}</strong>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="sla-chart-empty">No SLA status values are available in the returned orders.</div>
              )}
            </section>

            <section className="panel sla-chart-panel">
              <div className="sla-panel-heading">
                <div><h3>SLA Performance by Current Stage</h3><p>Status breakdown from each order's current stage.</p></div>
              </div>
              {stages.length > 0 ? (
                <>
                  <div className="sla-stage-chart" style={{ height: chartHeight }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={stages} layout="vertical" margin={{ top: 4, right: 12, left: 4, bottom: 4 }} barCategoryGap={10}>
                        <CartesianGrid stroke="#e8edf3" strokeDasharray="3 3" horizontal={false} />
                        <XAxis type="number" allowDecimals={false} tick={{ fill: '#758399', fontSize: 10 }} axisLine={false} tickLine={false} />
                        <YAxis type="category" dataKey="stage" width={112} tick={{ fill: '#526176', fontSize: 10 }} axisLine={false} tickLine={false} />
                        <Tooltip formatter={(value, name) => [number(value), name]} />
                        {slaStatusConfig.map(({ name, color }) => (
                          <Bar key={name} dataKey={name} stackId="sla-status" fill={color} stroke="#ffffff" strokeWidth={1} maxBarSize={24} />
                        ))}
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="sla-stage-legend">
                    {slaStatusConfig.map(({ name, color }) => <span key={name}><i style={{ backgroundColor: color }} />{name}</span>)}
                  </div>
                </>
              ) : (
                <div className="sla-chart-empty">No stage breakdown is available for the returned SLA statuses.</div>
              )}
            </section>
          </div>

          <section className="panel sla-orders-panel">
            <div className="sla-orders-heading">
              <div><h3>SLA Orders</h3><p>Filter and review the order records used in the charts.</p></div>
              <span className="sla-results-count">{number(filteredOrders.length)} matching</span>
            </div>
            <div className="sla-filter-row">
              <label>
                <span>SLA Status</span>
                <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
                  <option value="all">All statuses</option>
                  {statusOptions.map((status) => <option key={status} value={status}>{status}</option>)}
                </select>
              </label>
              <label>
                <span>Store</span>
                <select value={storeFilter} onChange={(event) => setStoreFilter(event.target.value)}>
                  <option value="all">All stores</option>
                  {storeOptions.map((store) => <option key={store} value={store}>{store}</option>)}
                </select>
              </label>
              <label>
                <span>Current Stage</span>
                <select value={stageFilter} onChange={(event) => setStageFilter(event.target.value)}>
                  <option value="all">All stages</option>
                  {stageOptions.map((stage) => <option key={stage} value={stage}>{stage}</option>)}
                </select>
              </label>
              <label className="sla-active-filter">
                <input type="checkbox" checked={activeOnly} onChange={(event) => setActiveOnly(event.target.checked)} />
                <span>Active only <small>(In Progress)</small></span>
              </label>
              <button className="sla-reset-button" type="button" onClick={resetFilters} disabled={statusFilter === 'all' && storeFilter === 'all' && stageFilter === 'all' && !activeOnly}>
                <RotateCcw size={14} /> Clear filters
              </button>
            </div>
            {slaOrders.length === 0 ? (
              <div className="sla-table-empty">No SLA order records were returned.</div>
            ) : filteredOrders.length === 0 ? (
              <div className="sla-table-empty">No orders match the selected filters. Clear filters to see all records.</div>
            ) : (
              <>
                <div className="table-wrap sla-table-wrap">
                  <table className="sla-orders-table">
                    <thead>
                      <tr><th>Order ID</th><th>Store ID</th><th>Current Stage</th><th>Order Status</th><th>SLA Status</th><th>Promised Delivery Time</th><th>Delivery Time</th></tr>
                    </thead>
                    <tbody>
                      {displayedOrders.map((order, index) => (
                        <tr key={order.order_id || `${order.store_id || 'order'}-${index}`}>
                          <td data-label="Order ID" className="strong-cell">{order.order_id || '—'}</td>
                          <td data-label="Store ID">{order.store_id || '—'}</td>
                          <td data-label="Current Stage">{order.current_stage || '—'}</td>
                          <td data-label="Order Status"><StatusPill status={order.order_status} /></td>
                          <td data-label="SLA Status"><SlaStatusBadge status={order.sla_status} /></td>
                          <td data-label="Promised Delivery Time">{formatSlaDateTime(order.promised_delivery_time)}</td>
                          <td data-label="Delivery Time">{formatSlaDateTime(order.delivery_time)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {filteredOrders.length > displayedOrders.length && (
                  <p className="sla-table-footnote">Showing the first {number(displayedOrders.length)} of {number(filteredOrders.length)} matching records.</p>
                )}
              </>
            )}
          </section>
        </>
      )}
    </div>
  )
}

function SlaStatusBadge({ status }) {
  const value = String(status || 'Unknown')
  const normalized = value.toLowerCase()
  const tone = normalized === 'on time' ? 'on-time'
    : normalized === 'breached' ? 'breached'
      : normalized === 'at risk' ? 'at-risk'
        : normalized === 'not applicable' ? 'not-applicable' : 'unknown'

  return <span className={`sla-status-badge ${tone}`}>{value}</span>
}

function ExceptionsPage({
  exceptions,
  exceptionsLoading,
  exceptionsError,
  onRefresh,
}) {
  const [search, setSearch] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [categoryFilter, setCategoryFilter] = useState('all')
  const [storeFilter, setStoreFilter] = useState('all')
  const [selectedExceptionId, setSelectedExceptionId] = useState('')
  const [listRefreshError, setListRefreshError] = useState('')
  const { statusData, categoryData } = buildExceptionAnalytics(exceptions)
  const query = search.trim().toLowerCase()
  const statusOptions = [...new Set(exceptions.map((item) => String(item.status || '').trim()).filter(Boolean))]
    .sort((a, b) => a.localeCompare(b))
  const categoryOptions = [...new Set(exceptions.map((item) => String(item.category || '').trim()).filter(Boolean))]
    .sort((a, b) => a.localeCompare(b))
  const storeOptions = [...new Set(exceptions.map((item) => String(item.store_id || '').trim()).filter(Boolean))]
    .sort((a, b) => a.localeCompare(b))
  const filtered = exceptions.filter((item) => {
    const matchesSearch = !query || [item.exception_id, item.order_id, item.store_id, item.category]
      .some((value) => String(value || '').toLowerCase().includes(query))
    const matchesStatus = statusFilter === 'all' || String(item.status || '').toLowerCase() === statusFilter
    const matchesCategory = categoryFilter === 'all' || String(item.category || '').toLowerCase() === categoryFilter
    const matchesStore = storeFilter === 'all' || String(item.store_id || '').toLowerCase() === storeFilter
    return matchesSearch && matchesStatus && matchesCategory && matchesStore
  })
  const displayedExceptions = filtered.slice(0, 100)
  const totalExceptions = exceptions.length
  const unresolvedExceptions = exceptions.filter((item) => (
    String(item.status || '').toLowerCase() !== 'resolved/closed'
  )).length
  const pendingApproval = exceptions.filter((item) => (
    String(item.status || '').toLowerCase() === 'pending approval'
  )).length
  const resolvedClosed = exceptions.filter((item) => (
    String(item.status || '').toLowerCase() === 'resolved/closed'
  )).length
  const statusTotal = statusData.reduce((sum, item) => sum + item.count, 0)
  const chartHeight = Math.max(300, categoryData.length * 38 + 60)
  const hasFilters = Boolean(search || statusFilter !== 'all' || categoryFilter !== 'all' || storeFilter !== 'all')

  function clearFilters() {
    setSearch('')
    setStatusFilter('all')
    setCategoryFilter('all')
    setStoreFilter('all')
  }

  async function retryListLoad() {
    setListRefreshError('')
    try {
      await onRefresh()
    } catch (error) {
      setListRefreshError(getApiErrorMessage(error, 'Could not refresh exception records.'))
    }
  }

  return (
    <div className="exceptions-page">
      <SectionHeading
        eyebrow="OPERATIONAL ISSUE MANAGEMENT"
        title="Exception Management"
        description="Review, assign, approve and resolve operational exceptions."
      />
      <div className="metric-grid exceptions-kpi-grid">
        <MetricCard title="Total Exceptions" value={number(totalExceptions)} subtitle="Records in the current response" icon={Activity} />
        <MetricCard title="Unresolved Exceptions" value={number(unresolvedExceptions)} subtitle="Not Resolved / Closed" icon={AlertTriangle} tone="red" />
        <MetricCard title="Pending Approval" value={number(pendingApproval)} subtitle="Awaiting an approval decision" icon={Clock3} tone="orange" />
        <MetricCard title="Resolved / Closed" value={number(resolvedClosed)} subtitle="Completed exception records" icon={CheckCircle2} tone="green" />
      </div>

      <div className="exceptions-analytics-grid">
        <section className="panel exceptions-chart-panel exceptions-status-panel">
          <div className="exceptions-panel-heading">
            <div><h3>Exception Status Distribution</h3><p>Current status across returned exception records.</p></div>
            <span className="exceptions-chart-total">{number(statusTotal)} records</span>
          </div>
          {statusTotal > 0 ? (
            <div className="exceptions-status-content">
              <div className="exceptions-status-donut">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={statusData} dataKey="count" nameKey="name" innerRadius="64%" outerRadius="88%" paddingAngle={3} stroke="none">
                      {statusData.map((item) => <Cell key={item.value} fill={item.color} />)}
                    </Pie>
                    <Tooltip formatter={(value) => [number(value), 'Exceptions']} />
                  </PieChart>
                </ResponsiveContainer>
                <div className="exceptions-donut-center"><strong>{number(statusTotal)}</strong><span>exceptions</span></div>
              </div>
              <div className="exceptions-status-legend" aria-label="Exception status counts">
                {statusData.map((item) => (
                  <div className="exceptions-legend-item" key={item.value}>
                    <span><i style={{ backgroundColor: item.color }} />{item.name}</span>
                    <strong>{number(item.count)}</strong>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="exceptions-chart-empty">No exception statuses are available to chart.</div>
          )}
        </section>

        <section className="panel exceptions-chart-panel exceptions-category-panel">
          <div className="exceptions-panel-heading">
            <div><h3>Exceptions by Category</h3><p>Counts grouped from the returned exception records.</p></div>
            <span className="exceptions-chart-total">{number(totalExceptions)} records</span>
          </div>
          {categoryData.length > 0 ? (
            <div className="exceptions-category-chart" style={{ height: chartHeight }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={categoryData} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 4 }} barCategoryGap={10}>
                  <CartesianGrid stroke="#e0e6ee" strokeDasharray="3 3" horizontal={false} />
                  <XAxis type="number" allowDecimals={false} tick={{ fill: '#526176', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis type="category" dataKey="category" width={156} tick={{ fill: '#354a63', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={(value) => [number(value), 'Exceptions']} />
                  <Bar dataKey="count" name="Exceptions" radius={[0, 6, 6, 0]} maxBarSize={23}>
                    {categoryData.map((item) => <Cell key={item.category} fill={item.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="exceptions-chart-empty">No exception categories are available to chart.</div>
          )}
        </section>
      </div>

      <section className="panel exceptions-management-panel">
        <div className="exceptions-management-heading">
          <div><h3>Exception Register</h3><p>Search, filter and open a record to view its workflow details.</p></div>
          <span className="exceptions-result-count">{number(filtered.length)} matching records</span>
        </div>
        <div className="exceptions-filter-row">
          <label className="exceptions-search-box">
            <Search size={16} />
            <span className="sr-only">Search exceptions</span>
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search exception, order, store or category..."
            />
          </label>
          <label>
            <span>Status</span>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="all">All statuses</option>
              {statusOptions.map((item) => <option key={item} value={item.toLowerCase()}>{item}</option>)}
            </select>
          </label>
          <label>
            <span>Category</span>
            <select value={categoryFilter} onChange={(event) => setCategoryFilter(event.target.value)}>
              <option value="all">All categories</option>
              {categoryOptions.map((item) => <option key={item} value={item.toLowerCase()}>{item}</option>)}
            </select>
          </label>
          <label>
            <span>Store</span>
            <select value={storeFilter} onChange={(event) => setStoreFilter(event.target.value)}>
              <option value="all">All stores</option>
              {storeOptions.map((item) => <option key={item} value={item.toLowerCase()}>{item}</option>)}
            </select>
          </label>
          <button className="exceptions-clear-button" type="button" onClick={clearFilters} disabled={!hasFilters}>
            <RotateCcw size={14} /> Clear filters
          </button>
        </div>
        {(exceptionsError || listRefreshError) && (
          <div className="exceptions-list-error" role="alert">
            {listRefreshError || exceptionsError}
          </div>
        )}
        {exceptionsLoading && exceptions.length === 0 ? (
          <div className="exceptions-table-state" role="status"><RefreshCw className="spin" size={18} /> Loading exception records...</div>
        ) : exceptionsError ? (
          <div className="exceptions-table-state exceptions-table-error" role="alert">
            <div><strong>Exception records unavailable</strong><span>{exceptionsError}</span></div>
            <button type="button" onClick={retryListLoad} disabled={exceptionsLoading}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        ) : exceptions.length === 0 ? (
          <div className="exceptions-table-state">No exception records were returned.</div>
        ) : filtered.length === 0 ? (
          <div className="exceptions-table-state">No exceptions match the selected search and filters.</div>
        ) : (
          <>
            <div className="table-wrap exceptions-table-wrap">
              <table className="exceptions-table">
                <thead>
                  <tr><th>Exception ID</th><th>Category</th><th>Order ID</th><th>Store ID</th><th>Detected At</th><th>Assigned To</th><th>Status</th><th>Details</th></tr>
                </thead>
                <tbody>
                  {displayedExceptions.map((item, index) => (
                    <tr key={item.exception_id || index}>
                      <td data-label="Exception ID" className="strong-cell">{item.exception_id || '—'}</td>
                      <td data-label="Category">{item.category || '—'}</td>
                      <td data-label="Order ID">{item.order_id || '—'}</td>
                      <td data-label="Store ID">{item.store_id || '—'}</td>
                      <td data-label="Detected At">{formatExceptionDateTime(item.detected_at)}</td>
                      <td data-label="Assigned To">{item.assigned_to || 'Unassigned'}</td>
                      <td data-label="Status"><ExceptionStatusPill status={item.status} /></td>
                      <td data-label="Details">
                        <button className="exception-view-button" type="button" onClick={() => setSelectedExceptionId(item.exception_id)}>
                          <Eye size={14} /> View details
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {filtered.length > displayedExceptions.length && (
              <p className="exceptions-table-footnote">Showing the first {number(displayedExceptions.length)} of {number(filtered.length)} matching records.</p>
            )}
          </>
        )}
      </section>
      {selectedExceptionId && (
        <ExceptionDetailsDrawer
          key={selectedExceptionId}
          exceptionId={selectedExceptionId}
          onClose={() => setSelectedExceptionId('')}
          onRefreshList={onRefresh}
        />
      )}
    </div>
  )
}

function ExceptionDetailsDrawer({ exceptionId, onClose, onRefreshList }) {
  const [detail, setDetail] = useState(null)
  const [detailLoading, setDetailLoading] = useState(true)
  const [detailError, setDetailError] = useState('')
  const [detailReloadToken, setDetailReloadToken] = useState(0)
  const [assignedTo, setAssignedTo] = useState('')
  const [approver, setApprover] = useState('')
  const [decision, setDecision] = useState('Approved')
  const [resolution, setResolution] = useState('')
  const [pendingAction, setPendingAction] = useState('')
  const [actionError, setActionError] = useState('')
  const [actionSuccess, setActionSuccess] = useState('')

  useEffect(() => {
    let isCurrent = true
    getExceptionDetails(exceptionId)
      .then((response) => {
        if (!isCurrent) return
        setDetail(response.data)
        setAssignedTo(response.data?.assigned_to || '')
        setDetailError('')
      })
      .catch((error) => {
        if (isCurrent) {
          setDetailError(getApiErrorMessage(error, 'Could not load exception details.'))
        }
      })
      .finally(() => {
        if (isCurrent) setDetailLoading(false)
      })

    return () => {
      isCurrent = false
    }
  }, [exceptionId, detailReloadToken])

  const isClosed = String(detail?.status || '').toLowerCase() === 'resolved/closed'
  const canApprove = Boolean(detail?.approval_applicable) && !isClosed
  const hasApprovalDecision = allowedApprovalDecisions.includes(detail?.approval_decision)
  const canResolve = Boolean(detail) && !isClosed && (
    !detail.approval_applicable || hasApprovalDecision
  )

  async function runWorkflow(action, request, successMessage) {
    if (pendingAction) return

    setPendingAction(action)
    setActionError('')
    setActionSuccess('')
    let actionConfirmed = false

    try {
      await request()
      actionConfirmed = true
      setActionSuccess(successMessage)
      setDetailLoading(true)
      setDetailError('')
      const [detailResponse] = await Promise.all([
        getExceptionDetails(exceptionId),
        onRefreshList(),
      ])
      setDetail(detailResponse.data)
      setAssignedTo(detailResponse.data?.assigned_to || '')
      if (action === 'resolve') setResolution('')
    } catch (error) {
      const message = getApiErrorMessage(error, 'The request could not be completed.')
      setActionError(actionConfirmed
        ? `The action was saved, but exception data could not be refreshed: ${message}`
        : message)
    } finally {
      setDetailLoading(false)
      setPendingAction('')
    }
  }

  function submitAssignment(event) {
    event.preventDefault()
    const value = assignedTo.trim()
    if (!value) return
    runWorkflow(
      'assign',
      () => assignException(exceptionId, value),
      'Assignee updated successfully.'
    )
  }

  function submitApproval(event) {
    event.preventDefault()
    const approverName = approver.trim()
    if (!canApprove || !approverName || pendingAction) return
    runWorkflow(
      'approval',
      () => submitExceptionApproval(exceptionId, decision, approverName),
      'Approval decision recorded successfully.'
    )
  }

  function submitResolution(event) {
    event.preventDefault()
    const notes = resolution.trim()
    if (!canResolve || !notes || pendingAction) return
    runWorkflow(
      'resolve',
      () => resolveException(exceptionId, notes),
      'Resolution saved successfully.'
    )
  }

  const detailFields = detail ? [
    { label: 'Exception ID', value: detail.exception_id },
    { label: 'Category', value: detail.category },
    { label: 'Order ID', value: detail.order_id },
    { label: 'Store ID', value: detail.store_id },
    { label: 'SKU ID', value: detail.sku_id },
    { label: 'Detected At', value: formatExceptionDateTime(detail.detected_at) },
    { label: 'Current Status', value: detail.status, status: true },
    { label: 'Assigned To', value: detail.assigned_to },
    { label: 'Approval Applicable', value: detail.approval_applicable === true ? 'Yes' : detail.approval_applicable === false ? 'No' : null },
    { label: 'Approver', value: detail.approver },
    { label: 'Approval Decision', value: detail.approval_decision },
    { label: 'Approved At', value: formatExceptionDateTime(detail.approved_at) },
    { label: 'Resolved At', value: formatExceptionDateTime(detail.resolved_at) },
    { label: 'Updated At', value: formatExceptionDateTime(detail.updated_at) },
  ] : []

  return (
    <div className="exception-drawer-backdrop" onClick={onClose}>
      <aside
        className="exception-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="exception-drawer-title"
        onClick={(event) => event.stopPropagation()}
      >
        <header className="exception-drawer-header">
          <div><span className="exceptions-drawer-eyebrow">EXCEPTION WORKFLOW</span><h2 id="exception-drawer-title">Exception details</h2><p>{exceptionId}</p></div>
          <button className="exception-drawer-close" type="button" onClick={onClose} aria-label="Close exception details"><X size={19} /></button>
        </header>
        <div className="exception-drawer-content">
          {detailLoading && !detail ? (
            <div className="exception-drawer-state" role="status"><RefreshCw className="spin" size={19} /> Loading exception details...</div>
          ) : detailError && !detail ? (
            <div className="exception-drawer-state exception-drawer-error" role="alert">
              <strong>Could not load this exception</strong><span>{detailError}</span>
              <button type="button" onClick={() => { setDetailLoading(true); setDetailError(''); setDetailReloadToken((token) => token + 1) }}>Retry</button>
            </div>
          ) : detail && (
            <>
              {detailLoading && <div className="exception-refresh-indicator" role="status"><RefreshCw className="spin" size={14} /> Refreshing exception data...</div>}
              <section className="exception-detail-section">
                <div className="exception-detail-grid">
                  {detailFields.map((field) => (
                    <div className={field.label === 'Exception ID' ? 'wide-detail-field' : ''} key={field.label}>
                      <span>{field.label}</span>
                      <strong>{field.status ? <ExceptionStatusPill status={field.value} /> : field.value || '—'}</strong>
                    </div>
                  ))}
                  <div className="wide-detail-field exception-resolution-field">
                    <span>Resolution</span><p>{detail.resolution || '—'}</p>
                  </div>
                </div>
              </section>

              {actionError && <div className="exception-action-feedback error" role="alert">{actionError}</div>}
              {actionSuccess && <div className="exception-action-feedback success" role="status">{actionSuccess}</div>}

              <section className="exception-workflows">
                <form className="exception-workflow-card assign-workflow" onSubmit={submitAssignment}>
                  <div className="exception-workflow-heading"><h3>Assignment</h3><p>Set the person responsible for this exception.</p></div>
                  <label>Assignee
                    <input value={assignedTo} onChange={(event) => setAssignedTo(event.target.value)} maxLength={100} placeholder="Enter assignee name or ID" />
                  </label>
                  <button className="exception-action-button teal-action" type="submit" disabled={Boolean(pendingAction) || !assignedTo.trim()}>
                    {pendingAction === 'assign' ? <><RefreshCw className="spin" size={14} /> Saving...</> : 'Save assignment'}
                  </button>
                </form>

                {canApprove && (
                  <form className="exception-workflow-card approval-workflow" onSubmit={submitApproval}>
                    <div className="exception-workflow-heading"><h3>Approval</h3><p>Record a supported decision for this exception.</p></div>
                    <label>Decision
                      <select value={decision} onChange={(event) => setDecision(event.target.value)}>
                        {allowedApprovalDecisions.map((item) => <option key={item} value={item}>{item}</option>)}
                      </select>
                    </label>
                    <label>Approver
                      <input value={approver} onChange={(event) => setApprover(event.target.value)} maxLength={100} placeholder="Enter approver name or ID" />
                    </label>
                    <button className="exception-action-button violet-action" type="submit" disabled={Boolean(pendingAction) || !approver.trim()}>
                      {pendingAction === 'approval' ? <><RefreshCw className="spin" size={14} /> Submitting...</> : 'Submit decision'}
                    </button>
                  </form>
                )}

                {!isClosed && detail.approval_applicable && !hasApprovalDecision && (
                  <div className="exception-workflow-note">A recorded approval decision is required before this exception can be resolved.</div>
                )}

                {canResolve && (
                  <form className="exception-workflow-card resolution-workflow" onSubmit={submitResolution}>
                    <div className="exception-workflow-heading"><h3>Resolution</h3><p>Record how this exception was resolved.</p></div>
                    <label>Resolution notes
                      <textarea value={resolution} onChange={(event) => setResolution(event.target.value)} rows={4} maxLength={2000} placeholder="Describe the resolution..." />
                    </label>
                    <button className="exception-action-button coral-action" type="submit" disabled={Boolean(pendingAction) || !resolution.trim()}>
                      {pendingAction === 'resolve' ? <><RefreshCw className="spin" size={14} /> Saving...</> : 'Resolve exception'}
                    </button>
                  </form>
                )}

                {isClosed && <div className="exception-workflow-note">This exception is closed. Assignment remains available.</div>}
              </section>
            </>
          )}
        </div>
      </aside>
    </div>
  )
}

function getDurationMinutes(start, end) {
  if (!start || !end) return null

  const startTime = Date.parse(start)
  const endTime = Date.parse(end)
  if (!Number.isFinite(startTime) || !Number.isFinite(endTime) || endTime < startTime) return null

  return (endTime - startTime) / 60000
}

function average(values) {
  return values.length ? values.reduce((total, value) => total + value, 0) / values.length : null
}

function buildStoreMetrics(stores, orders, exceptions) {
  const ordersByStore = new Map()
  const exceptionsByStore = new Map()

  orders.forEach((order) => {
    const storeId = String(order.store_id || '')
    if (!storeId) return
    const records = ordersByStore.get(storeId) || []
    records.push(order)
    ordersByStore.set(storeId, records)
  })

  exceptions.forEach((exception) => {
    const storeId = String(exception.store_id || '')
    if (!storeId) return
    const records = exceptionsByStore.get(storeId) || []
    records.push(exception)
    exceptionsByStore.set(storeId, records)
  })

  return stores.map((store) => {
    const storeId = String(store.store_id || '')
    const storeOrders = ordersByStore.get(storeId) || []
    const storeExceptions = exceptionsByStore.get(storeId) || []
    const deliveredOrders = storeOrders.filter((order) => order.order_status === 'Delivered')
    const onTimeDelivered = deliveredOrders.filter((order) => order.sla_status === 'On Time')
    const deliveredLate = deliveredOrders.filter((order) => order.sla_status === 'Breached')
    const activeOrders = storeOrders.filter((order) => order.order_status === 'In Progress')
    const breachedOrders = storeOrders.filter((order) => order.sla_status === 'Breached')
    const activeAtRisk = storeOrders.filter((order) => (
      order.order_status === 'In Progress' && order.sla_status === 'At Risk'
    ))
    const activeBreached = storeOrders.filter((order) => (
      order.order_status === 'In Progress' && order.sla_status === 'Breached'
    ))
    const pickingDurations = storeOrders
      .map((order) => getDurationMinutes(order.pick_start, order.pick_end))
      .filter((duration) => duration !== null)
    const packingDurations = storeOrders
      .map((order) => getDurationMinutes(order.pack_start, order.pack_end))
      .filter((duration) => duration !== null)
    const orderStatusCounts = {}
    const slaStatusCounts = {}
    const exceptionStatusCounts = {}
    const exceptionCategoryCounts = {}

    storeOrders.forEach((order) => {
      const orderStatus = String(order.order_status || 'Unknown')
      const slaStatus = String(order.sla_status || 'Unknown')
      orderStatusCounts[orderStatus] = (orderStatusCounts[orderStatus] || 0) + 1
      slaStatusCounts[slaStatus] = (slaStatusCounts[slaStatus] || 0) + 1
    })

    storeExceptions.forEach((exception) => {
      const status = String(exception.status || 'Unknown')
      const category = String(exception.category || 'Unknown')
      exceptionStatusCounts[status] = (exceptionStatusCounts[status] || 0) + 1
      exceptionCategoryCounts[category] = (exceptionCategoryCounts[category] || 0) + 1
    })

    return {
      store,
      storeId,
      storeOrders,
      storeExceptions,
      totalOrders: storeOrders.length,
      deliveredOrders: deliveredOrders.length,
      onTimeDelivered: onTimeDelivered.length,
      deliveredLate: deliveredLate.length,
      slaCompliance: deliveredOrders.length
        ? (onTimeDelivered.length / deliveredOrders.length) * 100
        : null,
      activeOrders: activeOrders.length,
      breachedOrders: breachedOrders.length,
      activeAtRisk: activeAtRisk.length,
      activeBreached: activeBreached.length,
      totalExceptions: storeExceptions.length,
      averagePickingTime: average(pickingDurations),
      pickingRecordCount: pickingDurations.length,
      averagePackingTime: average(packingDurations),
      packingRecordCount: packingDurations.length,
      orderStatusCounts,
      slaStatusCounts,
      exceptionStatusCounts,
      exceptionCategoryCounts,
    }
  })
}

function StoreChartState({ loading, error, empty, emptyMessage, children }) {
  if (loading) {
    return <div className="stores-chart-state" role="status"><RefreshCw className="spin" size={18} /> Loading analytics data...</div>
  }
  if (error) {
    return <div className="stores-chart-state error" role="alert"><AlertCircle size={18} /><span>{error}</span></div>
  }
  if (empty) {
    return <div className="stores-chart-state">{emptyMessage}</div>
  }
  return children
}

function StoreDetailsDrawer({ metric, ordersAvailable, exceptionsAvailable, onClose }) {
  const orderBreakdown = Object.entries(metric.orderStatusCounts).sort((a, b) => b[1] - a[1])
  const slaBreakdown = Object.entries(metric.slaStatusCounts).sort((a, b) => b[1] - a[1])
  const exceptionStatusBreakdown = Object.entries(metric.exceptionStatusCounts).sort((a, b) => b[1] - a[1])
  const exceptionCategoryBreakdown = Object.entries(metric.exceptionCategoryCounts).sort((a, b) => b[1] - a[1])
  const pincode = metric.store.pincode

  return (
    <div className="stores-detail-layer">
      <button className="stores-detail-backdrop" onClick={onClose} aria-label="Close store details" />
      <aside className="stores-detail-drawer" role="dialog" aria-modal="true" aria-labelledby="store-detail-title">
        <header className="stores-detail-header">
          <div>
            <span className="stores-detail-eyebrow">FULFILLMENT NETWORK</span>
            <h2 id="store-detail-title">{metric.store.store_name || metric.storeId || 'Store details'}</h2>
            <p>{metric.storeId || 'Store ID unavailable'}</p>
          </div>
          <button className="stores-detail-close" onClick={onClose} aria-label="Close store details"><X size={19} /></button>
        </header>
        <div className="stores-detail-content">
          <section className="stores-detail-metadata">
            <div><span>Store ID</span><strong>{metric.storeId || '—'}</strong></div>
            <div><span>Zone</span><strong>{metric.store.zone || '—'}</strong></div>
            <div><span>Pincode</span><strong>{pincode === null || pincode === undefined || pincode === '' ? '—' : pincode}</strong></div>
            <div><span>Status</span><StoreStatusPill status={metric.store.status} /></div>
          </section>

          <section className="stores-detail-section">
            <div className="stores-detail-section-heading"><Package size={17} /><h3>Order and SLA performance</h3></div>
            {ordersAvailable ? (
              <>
                <div className="stores-detail-stats">
                  <div><span>Total orders</span><strong>{number(metric.totalOrders)}</strong></div>
                  <div><span>Delivered</span><strong>{number(metric.deliveredOrders)}</strong></div>
                  <div><span>On-time delivered</span><strong>{number(metric.onTimeDelivered)}</strong></div>
                  <div><span>Delivered late</span><strong>{number(metric.deliveredLate)}</strong></div>
                  <div><span>Active orders</span><strong>{number(metric.activeOrders)}</strong></div>
                  <div><span>Total breached</span><strong>{number(metric.breachedOrders)}</strong></div>
                  <div><span>Active at risk</span><strong>{number(metric.activeAtRisk)}</strong></div>
                  <div><span>Active breached</span><strong>{number(metric.activeBreached)}</strong></div>
                </div>
                <p className="stores-detail-compliance">
                  SLA compliance: <strong>{percent(metric.slaCompliance)}</strong>
                  <span>{metric.onTimeDelivered} on time / {metric.deliveredOrders} delivered</span>
                </p>
                <StoreBreakdown title="Order status" rows={orderBreakdown} />
                <StoreBreakdown title="SLA status" rows={slaBreakdown} />
                <div className="stores-detail-stats duration-stats">
                  <div>
                    <span>Average picking time</span>
                    <strong>{metric.averagePickingTime === null ? '—' : `${metric.averagePickingTime.toFixed(2)} min`}</strong>
                    <small>{number(metric.pickingRecordCount)} valid records</small>
                  </div>
                  <div>
                    <span>Average packing time</span>
                    <strong>{metric.averagePackingTime === null ? '—' : `${metric.averagePackingTime.toFixed(2)} min`}</strong>
                    <small>{number(metric.packingRecordCount)} valid records</small>
                  </div>
                </div>
              </>
            ) : <p className="stores-detail-unavailable">Order and SLA analytics are unavailable because the order source did not load.</p>}
          </section>

          <section className="stores-detail-section">
            <div className="stores-detail-section-heading"><AlertTriangle size={17} /><h3>Exceptions</h3></div>
            {exceptionsAvailable ? (
              <>
                <div className="stores-detail-total"><span>Total exceptions</span><strong>{number(metric.totalExceptions)}</strong></div>
                <StoreBreakdown title="Exception status" rows={exceptionStatusBreakdown} />
                <StoreBreakdown title="Exception category" rows={exceptionCategoryBreakdown} />
              </>
            ) : <p className="stores-detail-unavailable">Exception analytics are unavailable because the exception source did not load.</p>}
          </section>
        </div>
      </aside>
    </div>
  )
}

function StoreBreakdown({ title, rows }) {
  if (!rows.length) return null
  return (
    <div className="stores-breakdown">
      <h4>{title}</h4>
      <ul>
        {rows.map(([label, count]) => <li key={label}><span>{label}</span><strong>{number(count)}</strong></li>)}
      </ul>
    </div>
  )
}

function StoreStatusPill({ status }) {
  const value = String(status || 'Unknown')
  const normalized = value.toLowerCase()
  const className = normalized === 'active' ? 'success' : 'neutral'
  return <span className={`status-pill stores-status-pill ${className}`}>{value}</span>
}

function StoresPage({
  stores,
  storesLoading,
  storesError,
  slaOrders,
  slaOrdersLoading,
  slaOrdersError,
  exceptions,
  exceptionsLoading,
  exceptionsError,
}) {
  const [search, setSearch] = useState('')
  const [zoneFilter, setZoneFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState('all')
  const [selectedStoreId, setSelectedStoreId] = useState('')
  const ordersAvailable = !slaOrdersLoading && !slaOrdersError && Array.isArray(slaOrders)
  const exceptionsAvailable = !exceptionsLoading && !exceptionsError
  const storesAvailable = !storesLoading && !storesError
  const orderRecords = ordersAvailable ? slaOrders : []
  const exceptionRecords = exceptionsAvailable ? exceptions : []
  const storeMetrics = buildStoreMetrics(stores, orderRecords, exceptionRecords)
  const deliveredOrders = orderRecords.filter((order) => order.order_status === 'Delivered')
  const onTimeDelivered = deliveredOrders.filter((order) => order.sla_status === 'On Time')
  const totalSlaCompliance = deliveredOrders.length
    ? (onTimeDelivered.length / deliveredOrders.length) * 100
    : 0
  const unresolvedExceptions = exceptionRecords.filter((exception) => (
    !['resolved', 'closed', 'resolved/closed'].includes(String(exception.status || '').trim().toLowerCase())
  )).length
  const zones = [...new Set(stores.map((store) => store.zone).filter(Boolean))].sort()
  const statuses = [...new Set(stores.map((store) => store.status).filter(Boolean))].sort()
  const query = search.trim().toLowerCase()
  const matchingMetrics = storeMetrics.filter(({ store }) => {
    const matchesSearch = !query || [
      store.store_name,
      store.name,
      store.store_id,
      store.zone,
      store.pincode,
    ].some((value) => String(value ?? '').toLowerCase().includes(query))
    const matchesZone = zoneFilter === 'all' || store.zone === zoneFilter
    const matchesStatus = statusFilter === 'all' || store.status === statusFilter
    return matchesSearch && matchesZone && matchesStatus
  })
  const selectedMetric = storeMetrics.find((metric) => metric.storeId === selectedStoreId)
  const unmatchedExceptionStatuses = [...new Set(exceptionRecords
    .map((exception) => String(exception.status || 'Unknown'))
    .filter((status) => !storeExceptionStatusConfig.some((item) => item.value === status)))].sort()
  const exceptionStatusSeries = [
    ...storeExceptionStatusConfig,
    ...unmatchedExceptionStatuses.map((value, index) => ({
      value,
      key: `additionalStatus${index}`,
      label: value,
      color: storeChartColors[index % storeChartColors.length],
    })),
  ]
  const orderChartData = storeMetrics.map((metric, index) => ({
    storeId: metric.storeId,
    totalOrders: metric.totalOrders,
    color: storeChartColors[index % storeChartColors.length],
  }))
  const complianceChartData = storeMetrics
    .filter((metric) => metric.deliveredOrders > 0)
    .map((metric) => ({
      storeId: metric.storeId,
      compliance: metric.slaCompliance,
      onTimeDelivered: metric.onTimeDelivered,
      deliveredOrders: metric.deliveredOrders,
    }))
  const exceptionChartData = storeMetrics.map((metric) => {
    const item = { storeId: metric.storeId }
    exceptionStatusSeries.forEach((series) => {
      item[series.key] = metric.exceptionStatusCounts[series.value] || 0
    })
    return item
  })
  const timingChartData = storeMetrics.map((metric) => ({
    storeId: metric.storeId,
    averagePickingTime: metric.averagePickingTime,
    pickingRecordCount: metric.pickingRecordCount,
    averagePackingTime: metric.averagePackingTime,
    packingRecordCount: metric.packingRecordCount,
  }))
  const hasTimingData = timingChartData.some((metric) => (
    metric.pickingRecordCount > 0 || metric.packingRecordCount > 0
  ))
  const hasActiveFilters = Boolean(search || zoneFilter !== 'all' || statusFilter !== 'all')
  const partialErrors = [
    storesError && `Store records: ${storesError}`,
    slaOrdersError && `Order and SLA analytics: ${slaOrdersError}`,
    exceptionsError && `Exception analytics: ${exceptionsError}`,
  ].filter(Boolean)

  return (
    <div className="stores-page">
      <SectionHeading
        eyebrow="FULFILLMENT NETWORK"
        title="Store Performance"
        description="Compare order flow, SLA outcomes and exception activity across your stores."
      />

      {partialErrors.length > 0 && (
        <div className="stores-partial-warning" role="status">
          <AlertCircle size={18} />
          <div>
            <strong>Some store analytics are unavailable</strong>
            <span>Valid store metadata and metrics from other sources remain visible. Missing metrics are not estimated.</span>
          </div>
        </div>
      )}

      <div className="metric-grid stores-kpi-grid">
        <MetricCard
          title="Total Stores"
          value={storesAvailable ? number(stores.length) : '—'}
          subtitle={storesLoading ? 'Loading store records...' : storesError ? 'Store records unavailable' : 'Stores in the network'}
          icon={Store}
          tone="blue"
        />
        <MetricCard
          title="Total Orders"
          value={ordersAvailable ? number(orderRecords.length) : '—'}
          subtitle={ordersAvailable ? 'Orders across all stores' : slaOrdersLoading ? 'Loading order records...' : 'Order records unavailable'}
          icon={Package}
          tone="teal"
        />
        <MetricCard
          title="SLA Compliance"
          value={ordersAvailable ? percent(totalSlaCompliance) : '—'}
          subtitle={ordersAvailable ? `${number(onTimeDelivered.length)} on time / ${number(deliveredOrders.length)} delivered` : 'Order records unavailable'}
          icon={CheckCircle2}
          tone="amber"
        />
        <MetricCard
          title="Unresolved Exceptions"
          value={exceptionsAvailable ? number(unresolvedExceptions) : '—'}
          subtitle={exceptionsAvailable ? 'Not Resolved or Closed' : exceptionsLoading ? 'Loading exception records...' : 'Exception records unavailable'}
          icon={AlertTriangle}
          tone="coral"
        />
      </div>

      <div className="stores-analytics-grid">
        <section className="panel stores-chart-panel">
          <div className="stores-panel-heading">
            <span className="stores-panel-icon blue"><Package size={17} /></span>
            <div><h3>Order Volume by Store</h3><p>Order records grouped by store ID.</p></div>
          </div>
          <div className="stores-chart-body">
            <StoreChartState
              loading={storesLoading || slaOrdersLoading}
              error={storesError ? `Store metadata unavailable: ${storesError}` : slaOrdersError ? `Order data unavailable: ${slaOrdersError}` : ''}
              empty={!storesLoading && !storesError && !slaOrdersLoading && !slaOrdersError && orderRecords.length === 0}
              emptyMessage="No order records are available for comparison."
            >
              <div className="stores-chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={orderChartData} layout="vertical" margin={{ top: 5, right: 20, bottom: 5, left: 3 }}>
                    <CartesianGrid horizontal={false} stroke="#e5ebf2" strokeDasharray="3 3" />
                    <XAxis type="number" tickLine={false} axisLine={false} tick={{ fill: '#78879a', fontSize: 11 }} />
                    <YAxis type="category" dataKey="storeId" width={55} tickLine={false} axisLine={false} tick={{ fill: '#42556e', fontSize: 11, fontWeight: 700 }} />
                    <Tooltip formatter={(value) => [number(value), 'Orders']} contentStyle={{ borderRadius: 10, borderColor: '#dce4ee' }} />
                    <Bar dataKey="totalOrders" name="Orders" radius={[0, 6, 6, 0]} maxBarSize={24}>
                      {orderChartData.map((item) => <Cell key={item.storeId} fill={item.color} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </StoreChartState>
          </div>
        </section>

        <section className="panel stores-chart-panel">
          <div className="stores-panel-heading">
            <span className="stores-panel-icon amber"><CheckCircle2 size={17} /></span>
            <div><h3>SLA Compliance by Store</h3><p>On-time delivered orders divided by delivered orders.</p></div>
          </div>
          <div className="stores-chart-body">
            <StoreChartState
              loading={storesLoading || slaOrdersLoading}
              error={storesError ? `Store metadata unavailable: ${storesError}` : slaOrdersError ? `Order/SLA data unavailable: ${slaOrdersError}` : ''}
              empty={!storesLoading && !storesError && !slaOrdersLoading && !slaOrdersError && complianceChartData.length === 0}
              emptyMessage="No delivered orders are available to calculate compliance."
            >
              <div className="stores-chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={complianceChartData} layout="vertical" margin={{ top: 5, right: 30, bottom: 5, left: 3 }}>
                    <CartesianGrid horizontal={false} stroke="#e5ebf2" strokeDasharray="3 3" />
                    <XAxis type="number" domain={[0, 100]} tickFormatter={(value) => `${value}%`} tickLine={false} axisLine={false} tick={{ fill: '#78879a', fontSize: 11 }} />
                    <YAxis type="category" dataKey="storeId" width={55} tickLine={false} axisLine={false} tick={{ fill: '#42556e', fontSize: 11, fontWeight: 700 }} />
                    <Tooltip
                      formatter={(value, _name, item) => [
                        `${Number(value).toFixed(2)}% (${item?.payload?.onTimeDelivered ?? 0}/${item?.payload?.deliveredOrders ?? 0} delivered)`,
                        'On-time / delivered',
                      ]}
                      contentStyle={{ borderRadius: 10, borderColor: '#dce4ee' }}
                    />
                    <Bar dataKey="compliance" name="SLA compliance" fill="#F3A64A" radius={[0, 6, 6, 0]} maxBarSize={24} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </StoreChartState>
          </div>
          <p className="stores-chart-footnote">Stores with zero delivered orders show no percentage.</p>
        </section>

        <section className="panel stores-chart-panel">
          <div className="stores-panel-heading">
            <span className="stores-panel-icon coral"><AlertTriangle size={17} /></span>
            <div><h3>Exceptions by Store</h3><p>Actual exception counts split by current status.</p></div>
          </div>
          <div className="stores-chart-body">
            <StoreChartState
              loading={storesLoading || exceptionsLoading}
              error={storesError ? `Store metadata unavailable: ${storesError}` : exceptionsError ? `Exception data unavailable: ${exceptionsError}` : ''}
              empty={!storesLoading && !storesError && !exceptionsLoading && !exceptionsError && exceptionRecords.length === 0}
              emptyMessage="No exception records are available for comparison."
            >
              <div className="stores-chart-container stores-chart-container-tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={exceptionChartData} layout="vertical" margin={{ top: 3, right: 20, bottom: 5, left: 3 }}>
                    <CartesianGrid horizontal={false} stroke="#e5ebf2" strokeDasharray="3 3" />
                    <XAxis type="number" tickLine={false} axisLine={false} tick={{ fill: '#78879a', fontSize: 11 }} />
                    <YAxis type="category" dataKey="storeId" width={55} tickLine={false} axisLine={false} tick={{ fill: '#42556e', fontSize: 11, fontWeight: 700 }} />
                    <Tooltip formatter={(value, name) => [number(value), name]} contentStyle={{ borderRadius: 10, borderColor: '#dce4ee' }} />
                    <Legend wrapperStyle={{ fontSize: 10, color: '#596b80' }} />
                    {exceptionStatusSeries.map((series) => (
                      <Bar key={series.key} dataKey={series.key} name={series.label} stackId="exceptions" fill={series.color} />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </StoreChartState>
          </div>
        </section>

        <section className="panel stores-chart-panel">
          <div className="stores-panel-heading">
            <span className="stores-panel-icon violet"><Clock3 size={17} /></span>
            <div><h3>Picking and Packing Time</h3><p>Average valid timestamp durations, in minutes.</p></div>
          </div>
          <div className="stores-chart-body">
            <StoreChartState
              loading={storesLoading || slaOrdersLoading}
              error={storesError ? `Store metadata unavailable: ${storesError}` : slaOrdersError ? `Order data unavailable: ${slaOrdersError}` : ''}
              empty={!storesLoading && !storesError && !slaOrdersLoading && !slaOrdersError && !hasTimingData}
              emptyMessage="No valid picking or packing timestamp pairs are available."
            >
              <div className="stores-chart-container stores-chart-container-tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={timingChartData} layout="vertical" margin={{ top: 3, right: 24, bottom: 5, left: 3 }}>
                    <CartesianGrid horizontal={false} stroke="#e5ebf2" strokeDasharray="3 3" />
                    <XAxis type="number" unit=" min" tickLine={false} axisLine={false} tick={{ fill: '#78879a', fontSize: 11 }} />
                    <YAxis type="category" dataKey="storeId" width={55} tickLine={false} axisLine={false} tick={{ fill: '#42556e', fontSize: 11, fontWeight: 700 }} />
                    <Tooltip
                      formatter={(value, name, item) => {
                        const validCount = name === 'Picking'
                          ? item?.payload?.pickingRecordCount
                          : item?.payload?.packingRecordCount
                        return [
                          value === null || value === undefined
                            ? 'Unavailable'
                            : `${Number(value).toFixed(2)} min (${number(validCount)} valid)`,
                          name,
                        ]
                      }}
                      contentStyle={{ borderRadius: 10, borderColor: '#dce4ee' }}
                    />
                    <Legend wrapperStyle={{ fontSize: 10, color: '#596b80' }} />
                    <Bar dataKey="averagePickingTime" name="Picking" fill="#20B8A6" radius={[0, 5, 5, 0]} maxBarSize={18} />
                    <Bar dataKey="averagePackingTime" name="Packing" fill="#7771E8" radius={[0, 5, 5, 0]} maxBarSize={18} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </StoreChartState>
          </div>
          <p className="stores-chart-footnote">Tooltips include the valid timestamp-pair count for each store and activity.</p>
        </section>
      </div>

      <section className="panel stores-management-panel">
        <div className="stores-management-heading">
          <div><h3>Store Performance Register</h3><p>Search and compare store-level operating metrics.</p></div>
          <span className="stores-match-count">{storesAvailable ? `${matchingMetrics.length} matching stores` : 'Store count unavailable'}</span>
        </div>

        <div className="stores-filter-row">
          <label className="stores-search-box">
            <Search size={16} />
            <span>Search stores</span>
            <input
              type="search"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search name, store ID, zone or pincode..."
              aria-label="Search stores"
            />
          </label>
          <label>
            <span>Zone</span>
            <select value={zoneFilter} onChange={(event) => setZoneFilter(event.target.value)} aria-label="Filter by zone">
              <option value="all">All zones</option>
              {zones.map((zone) => <option key={zone} value={zone}>{zone}</option>)}
            </select>
          </label>
          <label>
            <span>Status</span>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)} aria-label="Filter by store status">
              <option value="all">All statuses</option>
              {statuses.map((status) => <option key={status} value={status}>{status}</option>)}
            </select>
          </label>
          <button
            className="stores-clear-filters"
            type="button"
            onClick={() => {
              setSearch('')
              setZoneFilter('all')
              setStatusFilter('all')
            }}
            disabled={!hasActiveFilters}
          >
            <RotateCcw size={14} /> Clear filters
          </button>
        </div>

        {storesLoading ? (
          <div className="stores-table-state" role="status"><RefreshCw className="spin" size={18} /> Loading store records...</div>
        ) : storesError ? (
          <div className="stores-table-state error" role="alert"><AlertCircle size={18} /> Store metadata unavailable: {storesError}</div>
        ) : stores.length === 0 ? (
          <div className="stores-table-state">No store data returned by the API.</div>
        ) : matchingMetrics.length === 0 ? (
          <div className="stores-table-state">No stores match the current search and filters.</div>
        ) : (
          <div className="stores-table-wrap">
            <table className="stores-table">
              <thead>
                <tr>
                  <th>Store Name</th>
                  <th>Store ID</th>
                  <th>Zone</th>
                  <th>Store Status</th>
                  <th>Total Orders</th>
                  <th>Delivered Orders</th>
                  <th>SLA Compliance</th>
                  <th>Active Orders</th>
                  <th>Breached Orders</th>
                  <th>Total Exceptions</th>
                  <th>Average Picking Time</th>
                  <th>Average Packing Time</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {matchingMetrics.map((metric) => (
                  <tr key={metric.storeId}>
                    <td data-label="Store Name"><strong>{metric.store.store_name || metric.store.name || '—'}</strong></td>
                    <td data-label="Store ID">{metric.storeId || '—'}</td>
                    <td data-label="Zone">{metric.store.zone || '—'}</td>
                    <td data-label="Store Status"><StoreStatusPill status={metric.store.status} /></td>
                    <td data-label="Total Orders">{ordersAvailable ? number(metric.totalOrders) : '—'}</td>
                    <td data-label="Delivered Orders">{ordersAvailable ? number(metric.deliveredOrders) : '—'}</td>
                    <td data-label="SLA Compliance">{ordersAvailable ? percent(metric.slaCompliance) : '—'}</td>
                    <td data-label="Active Orders">{ordersAvailable ? number(metric.activeOrders) : '—'}</td>
                    <td data-label="Breached Orders">{ordersAvailable ? number(metric.breachedOrders) : '—'}</td>
                    <td data-label="Total Exceptions">{exceptionsAvailable ? number(metric.totalExceptions) : '—'}</td>
                    <td data-label="Average Picking Time">
                      {ordersAvailable ? (
                        <><strong>{metric.averagePickingTime === null ? '—' : `${metric.averagePickingTime.toFixed(2)} min`}</strong><small className="stores-valid-count">{number(metric.pickingRecordCount)} valid</small></>
                      ) : '—'}
                    </td>
                    <td data-label="Average Packing Time">
                      {ordersAvailable ? (
                        <><strong>{metric.averagePackingTime === null ? '—' : `${metric.averagePackingTime.toFixed(2)} min`}</strong><small className="stores-valid-count">{number(metric.packingRecordCount)} valid</small></>
                      ) : '—'}
                    </td>
                    <td data-label="Details">
                      <button className="stores-detail-button" type="button" onClick={() => setSelectedStoreId(metric.storeId)} aria-label={`View ${metric.storeId} details`}>
                        <Eye size={14} /> View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {selectedMetric && (
        <StoreDetailsDrawer
          metric={selectedMetric}
          ordersAvailable={ordersAvailable}
          exceptionsAvailable={exceptionsAvailable}
          onClose={() => setSelectedStoreId('')}
        />
      )}
    </div>
  )
}

function AssistantPage() {
  const [query, setQuery] = useState('')
  const [answer, setAnswer] = useState('')
  const [sources, setSources] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [hasAsked, setHasAsked] = useState(false)

  async function askQuestion() {
    const trimmedQuery = query.trim()
    if (trimmedQuery.length < 3 || loading) {
      if (trimmedQuery.length < 3) setError('Enter at least 3 characters to ask a question.')
      return
    }

    setLoading(true)
    setHasAsked(true)
    setError('')
    setAnswer('')
    setSources([])

    try {
      const response = await askSopAssistant(trimmedQuery)
      setAnswer(typeof response.data?.answer === 'string' ? response.data.answer : '')
      setSources(Array.isArray(response.data?.sources) ? response.data.sources : [])
    } catch (requestError) {
      setError(getApiErrorMessage(requestError, 'Unable to contact the SOP assistant.'))
    } finally {
      setLoading(false)
    }
  }

  function handleAsk(event) {
    event.preventDefault()
    void askQuestion()
  }

  const hasAnswer = answer.trim().length > 0
  const canAsk = query.trim().length >= 3

  return (
    <div className="assistant-page">
      <SectionHeading
        eyebrow="KNOWLEDGE & DECISION SUPPORT"
        title="SOP AI Assistant"
        description="Find operational guidance grounded in approved SOP sections."
      />

      <section className="assistant-hero">
        <div className="assistant-hero-copy">
          <span className="assistant-hero-kicker"><Sparkles size={14} /> OPERATIONS KNOWLEDGE WORKSPACE</span>
          <h3>Ask with confidence. Verify with the source.</h3>
          <p>Explore approved operational procedures and review the SOP sections retrieved for each answer.</p>
        </div>
        <div className="assistant-hero-icon" aria-hidden="true"><Bot size={30} /></div>
        <div className="assistant-prototype-note">
          <ShieldCheck size={17} />
          <span>Prototype guidance uses synthetic SOP content. Confirm procedures with your authorized operations team.</span>
        </div>
      </section>

      <section className="assistant-workspace-grid">
        <div className="panel assistant-composer">
          <div className="assistant-panel-heading">
            <span className="assistant-panel-icon teal"><MessageSquareText size={17} /></span>
            <div>
              <h3>Ask an operations question</h3>
              <p>Your question is matched against approved SOP sections.</p>
            </div>
          </div>
          <form onSubmit={handleAsk} className="assistant-question-form">
            <label htmlFor="assistant-question">Your question</label>
            <textarea
              id="assistant-question"
              value={query}
              onChange={(event) => {
                setQuery(event.target.value)
                if (error) setError('')
              }}
              placeholder="For example: What should staff do when an order is delayed?"
              rows={4}
              minLength={3}
              maxLength={1000}
              aria-describedby="assistant-question-help"
            />
            <div className="assistant-composer-footer">
              <span id="assistant-question-help">
                {query.trim().length < 3
                  ? 'Enter at least 3 characters.'
                  : 'Ask about a procedure, exception, or fulfillment stage.'}
                <small>{query.length}/1000</small>
              </span>
              <button className="assistant-submit-button" type="submit" disabled={loading || !canAsk}>
                {loading
                  ? <><RefreshCw className="assistant-spinner" size={16} /> Searching SOPs</>
                  : <><Send size={16} /> Ask assistant</>}
              </button>
            </div>
          </form>
        </div>

        <aside className="panel assistant-suggestions">
          <div className="assistant-panel-heading">
            <span className="assistant-panel-icon violet"><BookOpen size={17} /></span>
            <div>
              <h3>Suggested questions</h3>
              <p>Select one to fill the composer.</p>
            </div>
          </div>
          <div className="assistant-suggestion-list">
            {suggestedSopQuestions.map((item, index) => (
              <button
                className="assistant-suggestion-card"
                key={item}
                type="button"
                onClick={() => {
                  setQuery(item)
                  setError('')
                }}
              >
                <span className="assistant-suggestion-number">0{index + 1}</span>
                <span>{item}</span>
                <ChevronRight size={16} />
              </button>
            ))}
          </div>
        </aside>

        <section className="panel assistant-response" aria-live="polite">
          <div className="assistant-panel-heading assistant-response-heading">
            <span className="assistant-panel-icon blue"><Bot size={17} /></span>
            <div>
              <h3>Assistant response</h3>
              <p>Answer content is returned by the SOP assistant.</p>
            </div>
            <span className={`assistant-response-status${loading ? ' is-loading' : ''}${hasAnswer ? ' is-ready' : ''}`}>
              {loading ? 'Working' : hasAnswer ? 'Response ready' : error ? 'Request issue' : 'Ready'}
            </span>
          </div>

          {loading ? (
            <div className="assistant-state assistant-loading-state">
              <RefreshCw className="assistant-large-spinner" size={25} />
              <strong>Searching approved SOP sections</strong>
              <span>Retrieving relevant guidance and preparing the response.</span>
            </div>
          ) : error ? (
            <div className="assistant-error-state" role="alert">
              <span className="assistant-error-icon"><AlertCircle size={18} /></span>
              <div>
                <strong>We couldn’t complete that request</strong>
                <p>{error}</p>
                <button type="button" onClick={() => void askQuestion()} disabled={!canAsk}>
                  <RotateCcw size={14} /> Try again
                </button>
              </div>
            </div>
          ) : hasAnswer ? (
            <div className="assistant-markdown">
              <Suspense fallback={<div className="assistant-markdown-loading" role="status">Formatting response...</div>}>
                <ReactMarkdown skipHtml>{answer}</ReactMarkdown>
              </Suspense>
            </div>
          ) : hasAsked ? (
            <div className="assistant-state assistant-empty-answer">
              <AlertCircle size={21} />
              <strong>No answer text was returned.</strong>
              <span>No content has been added beyond the backend response.</span>
            </div>
          ) : (
            <div className="assistant-state assistant-welcome-state">
              <span className="assistant-welcome-icon"><Sparkles size={19} /></span>
              <strong>Your SOP guidance will appear here</strong>
              <span>Enter a question or choose a suggested prompt to get started.</span>
            </div>
          )}
        </section>

        {hasAsked && !loading && !error && (
          <section className="assistant-sources">
            <div className="assistant-panel-heading">
              <span className="assistant-panel-icon green"><FileText size={17} /></span>
              <div>
                <h3>Retrieved SOP sources</h3>
                <p>Source numbers match the response citations by order.</p>
              </div>
            </div>
            {sources.length > 0 ? (
              <div className="assistant-source-grid">
                {sources.map((source, index) => (
                  <article
                    className="assistant-source-card"
                    key={`${source.document_id || 'source'}-${source.section || 'section'}-${index}`}
                  >
                    <div className="assistant-source-card-top">
                      <span>Source {index + 1}</span>
                      {source.document_id && <code>{source.document_id}</code>}
                    </div>
                    {source.title && <h4>{source.title}</h4>}
                    <div className="assistant-source-details">
                      {source.section && <span><small>Section</small><strong>{source.section}</strong></span>}
                      {typeof source.distance === 'number' && Number.isFinite(source.distance) && (
                        <span><small>Retrieval distance</small><strong>{source.distance.toFixed(4)}</strong></span>
                      )}
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              <div className="assistant-no-sources">
                <ShieldCheck size={17} />
                <span>No SOP source references were returned for this answer.</span>
              </div>
            )}
          </section>
        )}
      </section>
    </div>
  )
}

function App() {
  const [activePage, setActivePage] = useState('overview')
  const [kpis, setKpis] = useState(null)
  const [sla, setSla] = useState(null)
  const [exceptions, setExceptions] = useState([])
  const [exceptionsLoading, setExceptionsLoading] = useState(true)
  const [exceptionsError, setExceptionsError] = useState('')
  const [stores, setStores] = useState([])
  const [storesLoading, setStoresLoading] = useState(true)
  const [storesError, setStoresError] = useState('')
  const [slaOrders, setSlaOrders] = useState(null)
  const [slaOrdersLoading, setSlaOrdersLoading] = useState(true)
  const [slaOrdersError, setSlaOrdersError] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  
  

  useEffect(() => {
    let isMounted = true

    getSlaOrders()
      .then((response) => {
        if (isMounted) {
          setSlaOrders(getArray(response.data))
        }
      })
      .catch((err) => {
        if (!isMounted) return

        const detail = err.response?.data?.detail
        setSlaOrdersError(
          (typeof detail === 'string' && detail) ||
          err.message ||
          'Could not load order records.'
        )
      })
      .finally(() => {
        if (isMounted) {
          setSlaOrdersLoading(false)
        }
      })

    const exceptionsRequest = getExceptions()
      .then((response) => {
        if (isMounted) {
          setExceptions(getArray(response.data))
          setExceptionsError('')
        }
        return response
      })
      .catch((err) => {
        if (isMounted) {
          setExceptionsError(getApiErrorMessage(err, 'Could not load exception records.'))
        }
        throw err
      })
      .finally(() => {
        if (isMounted) {
          setExceptionsLoading(false)
        }
      })

    const storesRequest = getStores()
      .then((response) => {
        if (isMounted) {
          setStores(getArray(response.data))
          setStoresError('')
        }
        return response
      })
      .catch((err) => {
        if (!isMounted) throw err

        const message = getApiErrorMessage(err, 'Could not load store records.')
        setStoresError(message)
        setError(message)
        throw err
      })
      .finally(() => {
        if (isMounted) {
          setStoresLoading(false)
        }
      })

    Promise.all([
      getKpis(),
      getSlaSummary(),
      exceptionsRequest,
      storesRequest,
    ])
      .then((results) => {
        if (!isMounted) return

        setKpis(results[0].data)
        setSla(results[1].data)
      })
      .catch((err) => {
        if (!isMounted) return

        setError(
          err.response?.data?.detail ||
          err.message ||
          'Could not load dashboard data.'
        )
      })
      .finally(() => {
        if (isMounted) {
          setLoading(false)
        }
      })

    return () => {
      isMounted = false
    }
  }, [])

  async function refreshExceptions() {
    setExceptionsLoading(true)
    setExceptionsError('')
    try {
      const response = await getExceptions()
      const records = getArray(response.data)
      setExceptions(records)
      return records
    } catch (err) {
      setExceptionsError(getApiErrorMessage(err, 'Could not refresh exception records.'))
      throw err
    } finally {
      setExceptionsLoading(false)
    }
  }

  function navigate(page) {
    setActivePage(page)
    setMobileMenuOpen(false)
  }

  const pageTitle = navigation.find((item) => item.id === activePage)?.label || 'Overview'

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenuOpen ? 'sidebar-open' : ''}`}>
        <div className="brand">
          <div className="brand-mark"><Activity size={23} /></div>
          <div><strong>MacroOps<span>AI</span></strong><small>OPERATIONS INTELLIGENCE</small></div>
          <button className="mobile-close" onClick={() => setMobileMenuOpen(false)} aria-label="Close menu"><X size={19} /></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="side-nav">
          {navigation.map(({ id, label, icon: Icon }) => (
            <button key={id} className={`nav-item ${activePage === id ? 'active' : ''}`} onClick={() => navigate(id)}>
              <Icon size={18} /><span>{label}</span>{activePage === id && <span className="active-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="environment-card">
            <span className="online-dot" />
            <div><strong>Prototype environment</strong><small>Synthetic operational data</small></div>
          </div>
          <div className="sidebar-footer">MacroOps AI · Development build</div>
        </div>
      </aside>

      {mobileMenuOpen && <button className="mobile-overlay" onClick={() => setMobileMenuOpen(false)} aria-label="Close navigation" />}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu" onClick={() => setMobileMenuOpen(true)} aria-label="Open menu"><Menu size={20} /></button>
            <div><span className="breadcrumb">Workspace /</span><strong>{pageTitle}</strong></div>
          </div>
          <div className="topbar-right">
            <span className="environment-tag prototype-tag"><span className="online-dot" /> Prototype dataset</span>
            <div className="user-avatar">OT</div>
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="error-banner">
              <AlertCircle size={18} />
              <div><strong>Backend connection issue</strong><span>{error} Make sure FastAPI is running on port 8000.</span></div>
              <button onClick={() => window.location.reload()}>
              <RefreshCw size={15} /> Retry
              </button>
            </div>
          )}

          {loading && !kpis ? (
            <div className="loading-screen"><RefreshCw className="spin" size={25} /><strong>Loading operations data...</strong><span>Connecting to MacroOps AI backend</span></div>
          ) : (
            <>
              {activePage === 'overview' && <Overview kpis={kpis} sla={sla} exceptions={exceptions} stores={stores} slaOrders={slaOrders} slaOrdersError={slaOrdersError} onNavigate={navigate} />}
              {activePage === 'sla' && (
                <SlaPage
                  sla={sla}
                  slaOrders={slaOrders || []}
                  slaOrdersLoading={slaOrdersLoading}
                  slaOrdersError={slaOrdersError}
                />
              )}
              {activePage === 'sla-risk' && <SlaRiskPage />}
              {activePage === 'exceptions' && (
                <ExceptionsPage
                  exceptions={exceptions}
                  exceptionsLoading={exceptionsLoading}
                  exceptionsError={exceptionsError}
                  onRefresh={refreshExceptions}
                />
              )}
              {activePage === 'stores' && (
                <StoresPage
                  stores={stores}
                  storesLoading={storesLoading}
                  storesError={storesError}
                  slaOrders={slaOrders}
                  slaOrdersLoading={slaOrdersLoading}
                  slaOrdersError={slaOrdersError}
                  exceptions={exceptions}
                  exceptionsLoading={exceptionsLoading}
                  exceptionsError={exceptionsError}
                />
              )}
              {activePage === 'regional' && <RegionalPage />}
              {activePage === 'copilot' && (
                <CopilotPage
                  stores={stores}
                  storesLoading={storesLoading}
                  storesError={storesError}
                  slaOrders={slaOrders}
                  slaOrdersLoading={slaOrdersLoading}
                  slaOrdersError={slaOrdersError}
                  exceptions={exceptions}
                  exceptionsLoading={exceptionsLoading}
                  exceptionsError={exceptionsError}
                />
              )}
              {activePage === 'frontline' && <FrontlineAssistantPage />}
              {activePage === 'assistant' && <AssistantPage />}
            </>
          )}

          <footer className="page-footer">
            <span>MacroOps AI · Fulfillment & Last-Mile Operations Intelligence</span>
            <span><span className="online-dot" /> Synthetic data · Human-in-the-loop prototype</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
