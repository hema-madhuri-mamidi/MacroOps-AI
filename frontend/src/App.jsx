
import { useEffect,  useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  Bot,
  Boxes,
  CheckCircle2,
  ChevronRight,
  Clock3,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Package,
  RefreshCw,
  Search,
  Send,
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
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  askSopAssistant,
  getExceptions,
  getKpis,
  getSlaSummary,
  getStores,
} from './api'
import './App.css'

const navigation = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'sla', label: 'SLA Monitoring', icon: Clock3 },
  { id: 'exceptions', label: 'Exceptions', icon: AlertTriangle },
  { id: 'stores', label: 'Store Performance', icon: Store },
  { id: 'assistant', label: 'SOP AI Assistant', icon: Bot },
]

const number = (value) =>
  typeof value === 'number' ? value.toLocaleString('en-IN') : value ?? '—'

const percent = (value) =>
  typeof value === 'number' ? `${value.toFixed(2)}%` : '—'

function getArray(data) {
  if (Array.isArray(data)) return data
  if (Array.isArray(data?.items)) return data.items
  if (Array.isArray(data?.data)) return data.data
  return []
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

function Overview({ kpis, sla, exceptions, stores, onNavigate }) {
  const slaChartData = [
    { name: 'On time', value: sla?.on_time_delivered ?? 0 },
    { name: 'Late', value: sla?.delivered_late ?? 0 },
    { name: 'Active', value: sla?.active_orders ?? 0 },
  ]

  

  return (
    <>
      <SectionHeading
        eyebrow="OPERATIONS OVERVIEW"
        title="Good day, Operations Team"
        description="Monitor fulfillment activity, delivery performance and operational exceptions."
        action={
          <button className="outline-button" onClick={() => window.location.reload()}>
            <RefreshCw size={15} /> Refresh
          </button>
        }
      />

      <div className="metric-grid">
        <MetricCard title="Total Orders" value={number(kpis?.total_orders)} subtitle="Orders in dataset" icon={Package} />
        <MetricCard title="Delivered Orders" value={number(kpis?.delivered_orders)} subtitle="Successfully delivered" icon={CheckCircle2} tone="green" />
        <MetricCard title="SLA At Risk" value={number(kpis?.sla_at_risk_orders)} subtitle="Orders flagged at risk" icon={AlertTriangle} tone="orange" />
        <MetricCard title="SLA Breached" value={number(kpis?.sla_breached_orders)} subtitle="Orders beyond SLA" icon={AlertCircle} tone="red" />
        <MetricCard title="On-time Delivery" value={percent(kpis?.on_time_delivery_rate)} subtitle="Delivery performance" icon={Truck} tone="green" />
        <MetricCard title="Unresolved Exceptions" value={number(kpis?.unresolved_exceptions)} subtitle="Require operational attention" icon={Activity} tone="orange" />
      </div>

      <div className="dashboard-grid">
        <section className="panel chart-panel">
          <div className="panel-heading">
            <div>
              <h3>SLA Delivery Summary</h3>
              <p>Delivery counts from the SLA summary endpoint</p>
            </div>
            <span className="panel-icon"><Clock3 size={18} /></span>
          </div>
          <div className="chart-area">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={slaChartData} margin={{ top: 12, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#edf0f4" />
                <XAxis dataKey="name" axisLine={false} tickLine={false} tick={{ fill: '#778196', fontSize: 12 }} />
                <YAxis axisLine={false} tickLine={false} tick={{ fill: '#778196', fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="value" name="Orders" radius={[6, 6, 0, 0]}>
                  {slaChartData.map((entry, index) => (
                    <Cell key={entry.name} fill={['#27866b', '#e49b43', '#6478d3'][index]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="sla-summary-strip">
            <div><span>Compliance rate</span><strong>{percent(sla?.sla_compliance_rate)}</strong></div>
            <div><span>Active at risk</span><strong>{number(sla?.active_at_risk)}</strong></div>
            <div><span>Active breached</span><strong>{number(sla?.active_breached)}</strong></div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h3>Operational Snapshot</h3>
              <p>Processing and inventory indicators</p>
            </div>
            <span className="panel-icon"><Boxes size={18} /></span>
          </div>
          <div className="snapshot-list">
            <div className="snapshot-item">
              <span className="snapshot-symbol purple"><Package size={17} /></span>
              <div><span>Avg. picking time</span><small>Minutes per order</small></div>
              <strong>{kpis?.average_picking_time_minutes ?? '—'}</strong>
            </div>
            <div className="snapshot-item">
              <span className="snapshot-symbol blue"><Boxes size={17} /></span>
              <div><span>Avg. packing time</span><small>Minutes per order</small></div>
              <strong>{kpis?.average_packing_time_minutes ?? '—'}</strong>
            </div>
            <div className="snapshot-item">
              <span className="snapshot-symbol orange"><AlertTriangle size={17} /></span>
              <div><span>Inventory mismatches</span><small>Recorded mismatches</small></div>
              <strong>{number(kpis?.inventory_mismatch_count)}</strong>
            </div>
            <div className="snapshot-item">
              <span className="snapshot-symbol green"><Activity size={17} /></span>
              <div><span>Mismatch rate</span><small>Of inventory records</small></div>
              <strong>{percent(kpis?.inventory_mismatch_rate)}</strong>
            </div>
          </div>
        </section>
      </div>

      <div className="dashboard-grid lower-grid">
        <section className="panel">
          <div className="panel-heading">
            <div><h3>Recent Exceptions</h3><p>Latest records returned by the backend</p></div>
            <button className="text-button" onClick={() => onNavigate('exceptions')}>View all <ChevronRight size={15} /></button>
          </div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Exception ID</th><th>Category</th><th>Order</th><th>Status</th></tr></thead>
              <tbody>
                {exceptions.slice(0, 5).map((item, index) => (
                  <tr key={item.exception_id || index}>
                    <td className="strong-cell">{item.exception_id || '—'}</td>
                    <td>{item.category || '—'}</td>
                    <td>{item.order_id || '—'}</td>
                    <td><StatusPill status={item.status} /></td>
                  </tr>
                ))}
                {exceptions.length === 0 && <tr><td colSpan="4" className="empty-cell">No exception records available.</td></tr>}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div><h3>Store Network</h3><p>{stores.length} stores returned by the backend</p></div>
            <button className="text-button" onClick={() => onNavigate('stores')}>View stores <ChevronRight size={15} /></button>
          </div>
          <div className="store-list">
            {stores.slice(0, 6).map((store, index) => (
              <div className="store-row" key={store.store_id || index}>
                <span className="store-avatar"><Store size={16} /></span>
                <div><strong>{store.store_name || store.name || store.store_id || `Store ${index + 1}`}</strong><small>{store.zone || store.pincode || 'Store location'}</small></div>
                <StatusPill status={store.status || 'Active'} />
              </div>
            ))}
            {stores.length === 0 && <p className="empty-cell">No store records available.</p>}
          </div>
        </section>
      </div>
    </>
  )
}

function SlaPage({ sla, kpis }) {
  return (
    <>
      <SectionHeading eyebrow="SERVICE LEVEL AGREEMENT" title="SLA Monitoring" description="Track delivery compliance, late orders and active SLA risks." />
      <div className="metric-grid three-grid">
        <MetricCard title="SLA Compliance" value={percent(sla?.sla_compliance_rate)} subtitle="Based on delivered orders" icon={ShieldCheck} tone="green" />
        <MetricCard title="Delivered Late" value={number(sla?.delivered_late)} subtitle="Late delivered orders" icon={Clock3} tone="orange" />
        <MetricCard title="Active At Risk" value={number(sla?.active_at_risk)} subtitle="Currently active at-risk orders" icon={AlertTriangle} tone="red" />
      </div>
      <section className="panel detail-panel">
        <h3>SLA counts</h3>
        <div className="detail-grid">
          <div><span>Total orders</span><strong>{number(sla?.total_orders)}</strong></div>
          <div><span>Delivered orders</span><strong>{number(sla?.delivered_orders)}</strong></div>
          <div><span>On-time delivered</span><strong>{number(sla?.on_time_delivered)}</strong></div>
          <div><span>Total breached</span><strong>{number(sla?.total_breached ?? kpis?.sla_breached_orders)}</strong></div>
          <div><span>Active orders</span><strong>{number(sla?.active_orders)}</strong></div>
          <div><span>Active breached</span><strong>{number(sla?.active_breached)}</strong></div>
        </div>
        <p className="info-note">Note: “SLA At Risk” on the overview uses the KPI endpoint's total flagged count. “Active At Risk” here is the currently active count from the SLA summary.</p>
      </section>
    </>
  )
}

function ExceptionsPage({ exceptions }) {
  const [search, setSearch] = useState('')
  const [status, setStatus] = useState('all')

  const filtered = exceptions.filter((item) => {
    const query = search.toLowerCase()
    const matchesSearch = [item.exception_id, item.order_id, item.store_id, item.category]
      .some((value) => String(value || '').toLowerCase().includes(query))
    const matchesStatus = status === 'all' || String(item.status || '').toLowerCase() === status
    return matchesSearch && matchesStatus
  })

  const statuses = [...new Set(exceptions.map((item) => String(item.status || '').toLowerCase()).filter(Boolean))]

  return (
    <>
      <SectionHeading eyebrow="OPERATIONAL ISSUE MANAGEMENT" title="Exceptions" description="Review exception records and identify issues requiring attention." />
      <section className="panel">
        <div className="filter-row">
          <div className="search-box"><Search size={16} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search exception, order or store..." /></div>
          <select value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="all">All statuses</option>
            {statuses.map((item) => <option key={item} value={item}>{item}</option>)}
          </select>
          <span className="result-count">{filtered.length} records</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Exception ID</th><th>Category</th><th>Order ID</th><th>Store ID</th><th>Assigned To</th><th>Status</th></tr></thead>
            <tbody>
              {filtered.slice(0, 100).map((item, index) => (
                <tr key={item.exception_id || index}>
                  <td className="strong-cell">{item.exception_id || '—'}</td>
                  <td>{item.category || '—'}</td>
                  <td>{item.order_id || '—'}</td>
                  <td>{item.store_id || '—'}</td>
                  <td>{item.assigned_to || 'Unassigned'}</td>
                  <td><StatusPill status={item.status} /></td>
                </tr>
              ))}
              {filtered.length === 0 && <tr><td colSpan="6" className="empty-cell">No matching exceptions found.</td></tr>}
            </tbody>
          </table>
        </div>
        {filtered.length > 100 && <p className="table-footnote">Showing the first 100 matching records.</p>}
      </section>
    </>
  )
}

function StoresPage({ stores }) {
  return (
    <>
      <SectionHeading eyebrow="FULFILLMENT NETWORK" title="Store Performance" description="View the store records currently available from the backend." />
      <div className="store-card-grid">
        {stores.map((store, index) => (
          <article className="panel store-card" key={store.store_id || index}>
            <span className="store-avatar large"><Store size={20} /></span>
            <div className="store-card-title">{store.store_name || store.name || store.store_id || `Store ${index + 1}`}</div>
            <div className="store-card-meta">{store.store_id || 'Store ID unavailable'}</div>
            <div className="store-card-meta">{store.zone || 'Zone not provided'} {store.pincode ? `· ${store.pincode}` : ''}</div>
            <StatusPill status={store.status || 'Active'} />
          </article>
        ))}
      </div>
      {stores.length === 0 && <section className="panel empty-cell">No store data returned by the API.</section>}
    </>
  )
}

function AssistantPage() {
  const [query, setQuery] = useState('')
  const [answer, setAnswer] = useState('')
  const [sources, setSources] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function handleAsk(event) {
    event.preventDefault()
    if (!query.trim() || loading) return

    setLoading(true)
    setError('')
    setAnswer('')
    setSources([])

    try {
      const response = await askSopAssistant(query.trim())
      setAnswer(response.data?.answer || 'The assistant returned no answer.')
      setSources(response.data?.sources || [])
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Unable to contact the SOP assistant.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <SectionHeading eyebrow="KNOWLEDGE & DECISION SUPPORT" title="SOP AI Assistant" description="Ask operational questions and retrieve answers grounded in approved SOP sections." />
      <section className="assistant-layout">
        <div className="panel assistant-intro">
          <span className="assistant-large-icon"><Bot size={28} /></span>
          <h3>Operations Knowledge Assistant</h3>
          <p>Ask a question about fulfillment, picking, packing, delivery delays or operational procedures. The backend retrieves relevant approved SOP sections and uses Gemini to generate an answer.</p>
          <div className="assistant-note"><ShieldCheck size={17} /><span>Answers include retrieved source references. Verify recommendations with your authorized operations team before taking action.</span></div>
          <div className="suggestion-list">
            <span>Try asking:</span>
            {[
              'What should operations staff do when an order is delayed?',
              'How should a picking delay be handled?',
              'What should staff do when a rider is unavailable?',
            ].map((item) => (
              <button key={item} onClick={() => setQuery(item)}>{item}<ChevronRight size={15} /></button>
            ))}
          </div>
        </div>

        <div className="panel assistant-chat">
          <div className="chat-title"><MessageSquareText size={18} /><div><strong>Ask the SOP Assistant</strong><small>Powered by your backend RAG pipeline</small></div></div>
          <form onSubmit={handleAsk} className="question-form">
            <textarea value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Type your operations question here..." rows="4" />
            <button className="primary-button" type="submit" disabled={loading || !query.trim()}>
              {loading ? <><RefreshCw className="spin" size={16} /> Searching SOPs...</> : <><Send size={16} /> Ask question</>}
            </button>
          </form>
          {error && <div className="error-message"><AlertCircle size={17} />{error}</div>}
          {answer && (
            <div className="answer-area">
              <div className="answer-heading"><Bot size={18} /><strong>Assistant response</strong></div>
              <p className="answer-text">{answer}</p>
              {sources.length > 0 && (
                <div className="sources-area">
                  <strong>Retrieved SOP sources</strong>
                  {sources.map((source, index) => (
                    <div className="source-item" key={source.section_id || source.id || index}>
                      <ShieldCheck size={15} />
                      <span>{source.section_id || source.sop_id || source.source || `Source ${index + 1}`}</span>
                      {source.title && <small>{source.title}</small>}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </section>
    </>
  )
}

function App() {
  const [activePage, setActivePage] = useState('overview')
  const [kpis, setKpis] = useState(null)
  const [sla, setSla] = useState(null)
  const [exceptions, setExceptions] = useState([])
  const [stores, setStores] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  
  

  useEffect(() => {
    let isMounted = true

    Promise.all([
      getKpis(),
      getSlaSummary(),
      getExceptions(),
      getStores(),
    ])
      .then((results) => {
        if (!isMounted) return

        setKpis(results[0].data)
        setSla(results[1].data)
        setExceptions(getArray(results[2].data))
        setStores(getArray(results[3].data))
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
            <span className="environment-tag"><span className="online-dot" /> System connected</span>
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
              {activePage === 'overview' && <Overview kpis={kpis} sla={sla} exceptions={exceptions} stores={stores} onNavigate={navigate} />}
              {activePage === 'sla' && <SlaPage sla={sla} kpis={kpis} />}
              {activePage === 'exceptions' && <ExceptionsPage exceptions={exceptions} />}
              {activePage === 'stores' && <StoresPage stores={stores} />}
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
