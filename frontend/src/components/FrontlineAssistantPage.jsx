import { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileText,
  Handshake,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { askFrontlineAssistant } from '../api'
import './FrontlineAssistantPage.css'

const roleOptions = [
  { value: 'picker', label: 'Picker' },
  { value: 'packer', label: 'Packer' },
  { value: 'delivery_rider', label: 'Delivery Rider' },
  { value: 'store_manager', label: 'Store Manager' },
  { value: 'fulfillment_manager', label: 'Fulfillment Manager' },
]

const scopeOptions = [
  { value: 'order', label: 'Order' },
  { value: 'exception', label: 'Exception' },
  { value: 'store', label: 'Store' },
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
  const status = error?.response?.status
  const detail = error?.response?.data?.detail

  if (status === 422) {
    return 'Check the selected role, scope, scope ID, and question.'
  }
  if (status === 404) {
    return 'No matching operational record was found.'
  }
  if (status === 503) {
    return 'Current operational context is unavailable.'
  }
  if (typeof detail === 'string' && detail.trim()) return detail
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => item?.msg).filter(Boolean)
    if (messages.length) return messages.join(' ')
  }
  return getText(error?.message).trim() || 'Unable to contact the Frontline Assistant.'
}

function isCancellationError(error) {
  return (
    error?.code === 'ERR_CANCELED'
    || error?.name === 'CanceledError'
    || getText(error?.message).toLowerCase() === 'canceled'
  )
}

function isFrontlineResponse(data) {
  return (
    isObject(data)
    && isObject(data.request_context)
    && typeof data.request_context.role === 'string'
    && data.request_context.role.trim().length > 0
    && typeof data.request_context.question === 'string'
    && data.request_context.question.trim().length > 0
    && isObject(data.data_context)
    && Array.isArray(data.predictions) === false
    && ['available', 'unavailable'].includes(data.explanation_status)
    && typeof data.human_review_required === 'boolean'
    && Array.isArray(data.insufficient_context)
  )
}

function EvidenceReferences({ items }) {
  const references = getArray(items)
  if (!references.length) {
    return <span className="frontline-muted">No source references returned.</span>
  }

  return (
    <ul className="frontline-reference-list">
      {references.map((reference, index) => (
        <li key={`${reference?.dataset || 'dataset'}-${reference?.record_id || index}`}>
          <div>
            <span>Dataset</span>
            <code>{getText(reference?.dataset) || 'Unavailable'}</code>
          </div>
          <div>
            <span>Record ID</span>
            <strong>{getText(reference?.record_id) || 'Unavailable'}</strong>
          </div>
          {isObject(reference?.fields) && (
            <dl>
              {Object.entries(reference.fields).map(([field, value]) => (
                <div key={field}>
                  <dt>{field}</dt>
                  <dd>{getText(value) || 'Unavailable'}</dd>
                </div>
              ))}
            </dl>
          )}
        </li>
      ))}
    </ul>
  )
}

function FindingList({ items, emptyMessage, variant = 'finding' }) {
  const entries = getArray(items)
  if (!entries.length) {
    return <p className="frontline-muted">{emptyMessage}</p>
  }

  return (
    <ul className={`frontline-item-list frontline-item-list--${variant}`}>
      {entries.map((item, index) => (
        <li key={`${item?.code || 'item'}-${index}`}>
          <div className="frontline-item-heading">
            <strong>
              {getText(item?.description) || getText(item?.message) || 'Item returned without details.'}
            </strong>
            {item?.certainty && <span>{getText(item.certainty)}</span>}
          </div>
          {item?.code && <code>{getText(item.code)}</code>}
          <EvidenceReferences items={item?.evidence} />
        </li>
      ))}
    </ul>
  )
}

function RecommendationList({ items }) {
  const recommendations = getArray(items)
  if (!recommendations.length) {
    return <p className="frontline-muted">No approved SOP recommendations were returned.</p>
  }

  return (
    <ol className="frontline-recommendation-list">
      {recommendations.map((recommendation, index) => (
        <li key={`${recommendation?.step || 'step'}-${index}`}>
          <span>Advisory step {index + 1}</span>
          <p>{getText(recommendation?.step) || 'Recommendation returned without details.'}</p>
          <CitationList items={recommendation?.sop_citations} />
        </li>
      ))}
    </ol>
  )
}

function CitationList({ items }) {
  const citations = getArray(items)
  if (!citations.length) {
    return <span className="frontline-muted">No SOP citations returned.</span>
  }

  return (
    <ul className="frontline-citation-list">
      {citations.map((citation, index) => (
        <li key={`${citation?.document_id || 'citation'}-${citation?.section || index}`}>
          <div>
            <strong>{getText(citation?.title) || 'SOP section'}</strong>
            <code>{getText(citation?.document_id) || 'Unknown document'}</code>
          </div>
          <dl>
            <div><dt>Section</dt><dd>{getText(citation?.section) || '—'}</dd></div>
            <div><dt>Version</dt><dd>{getText(citation?.version) || '—'}</dd></div>
            <div><dt>Approval</dt><dd>{getText(citation?.approval_status) || '—'}</dd></div>
            <div><dt>Origin</dt><dd>{getText(citation?.content_origin) || '—'}</dd></div>
          </dl>
        </li>
      ))}
    </ul>
  )
}

function InsufficiencyList({ items }) {
  const entries = getArray(items)
  if (!entries.length) {
    return <p className="frontline-muted">No additional insufficiency warnings were returned.</p>
  }

  return (
    <ul className="frontline-insufficiency-list">
      {entries.map((item, index) => (
        <li key={`${item?.code || 'insufficiency'}-${index}`}>
          <strong>{getText(item?.code) || 'Insufficient context'}</strong>
          <p>{getText(item?.message) || 'Additional context is required.'}</p>
          <EvidenceReferences items={item?.evidence} />
        </li>
      ))}
    </ul>
  )
}

function UncertaintyList({ items }) {
  const entries = getArray(items)
  if (!entries.length) {
    return <p className="frontline-muted">No uncertainties were returned.</p>
  }

  return (
    <ul className="frontline-insufficiency-list">
      {entries.map((item, index) => (
        <li key={`${item?.code || 'uncertainty'}-${index}`}>
          <strong>{getText(item?.code) || 'Uncertainty'}</strong>
          <p>{getText(item?.message) || 'Additional uncertainty was returned.'}</p>
          <EvidenceReferences items={item?.evidence} />
        </li>
      ))}
    </ul>
  )
}

function ExceptionState({ state, records }) {
  const exceptionRecords = getArray(records)
  if (!isObject(state) && !exceptionRecords.length) {
    return <p className="frontline-muted">No current exception state was returned.</p>
  }

  return (
    <div className="frontline-exception-content">
      {isObject(state) && (
        <dl className="frontline-exception-summary">
          <div><dt>Exception ID</dt><dd>{getText(state.exception_id) || '—'}</dd></div>
          <div><dt>Category</dt><dd>{getText(state.category) || '—'}</dd></div>
          <div><dt>Status</dt><dd>{getText(state.status) || '—'}</dd></div>
          <div><dt>Assigned to</dt><dd>{getText(state.assigned_to) || 'Unassigned'}</dd></div>
          <div><dt>Approval decision</dt><dd>{getText(state.approval_decision) || '—'}</dd></div>
          <div><dt>Resolution</dt><dd>{getText(state.resolution) || '—'}</dd></div>
        </dl>
      )}
      {exceptionRecords.length > 1 && (
        <p className="frontline-record-count">
          {exceptionRecords.length} current exception records returned.
        </p>
      )}
    </div>
  )
}

function DeterministicEvidence({ evidence }) {
  if (!isObject(evidence)) {
    return <p className="frontline-muted">No deterministic evidence was returned.</p>
  }

  return (
    <details className="frontline-evidence-details">
      <summary>View deterministic evidence</summary>
      <div>
        <pre>{JSON.stringify(evidence, null, 2)}</pre>
      </div>
    </details>
  )
}

export default function FrontlineAssistantPage() {
  const [role, setRole] = useState('picker')
  const [scope, setScope] = useState('order')
  const [scopeId, setScopeId] = useState('')
  const [question, setQuestion] = useState('')
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState('')
  const [response, setResponse] = useState(null)
  const requestSequenceRef = useRef(0)
  const controllerRef = useRef(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestSequenceRef.current += 1
      controllerRef.current?.abort()
      controllerRef.current = null
    }
  }, [])

  const canSubmit = (
    role
    && scope
    && scopeId.trim().length > 0
    && question.trim().length >= 3
    && question.trim().length <= 1000
    && status !== 'loading'
  )

  function abortActiveRequest() {
    requestSequenceRef.current += 1
    controllerRef.current?.abort()
    controllerRef.current = null
  }

  function resetRequest() {
    abortActiveRequest()
    setResponse(null)
    setError('')
    setStatus('idle')
  }

  async function submit(event) {
    event.preventDefault()
    if (!canSubmit) {
      setError('Select a role and scope, enter a scope ID, and provide a 3–1000 character question.')
      return
    }

    const requestId = requestSequenceRef.current + 1
    requestSequenceRef.current = requestId
    const controller = new AbortController()
    controllerRef.current = controller

    setStatus('loading')
    setError('')
    setResponse(null)

    try {
      const result = await askFrontlineAssistant({
        role,
        scope,
        scope_id: scopeId.trim(),
        question: question.trim(),
      }, { signal: controller.signal })

      if (
        !mountedRef.current
        || requestSequenceRef.current !== requestId
      ) {
        return
      }

      const data = result?.data
      if (!isFrontlineResponse(data)) {
        throw new Error('The Frontline Assistant returned an unsupported response.')
      }
      setResponse(data)
      setStatus('complete')
    } catch (requestError) {
      if (
        !mountedRef.current
        || requestSequenceRef.current !== requestId
        || isCancellationError(requestError)
      ) {
        return
      }
      setStatus('error')
      setError(getApiErrorMessage(requestError))
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null
      }
    }
  }

  function retry() {
    if (canSubmit) {
      void submit({ preventDefault() {} })
    }
  }

  const requestContext = isObject(response?.request_context)
    ? response.request_context
    : {}
  const evidence = isObject(response?.evidence)
    ? response.evidence
    : {}
  const contextScope = isObject(evidence.scope)
    ? evidence.scope
    : {}
  const dataContext = isObject(response?.data_context)
    ? response.data_context
    : {}
  const explanationUnavailable = response?.explanation_status === 'unavailable'

  return (
    <div className="frontline-page">
      <header className="frontline-hero">
        <div>
          <span className="frontline-eyebrow">FRONTLINE OPERATIONS SUPPORT</span>
          <h2>Frontline Contextual Assistant</h2>
          <p>
            Ask about an operational order, exception or store using approved SOP grounding and
            traceable deterministic evidence.
          </p>
        </div>
        <span className="frontline-synthetic-badge">
          <ShieldCheck size={15} />
          Synthetic Snapshot — Not Live Operations
        </span>
      </header>

      <section className="frontline-disclaimer" role="note">
        <Handshake size={19} />
        <div>
          <strong>Advisory guidance only</strong>
          <p>
            Role selection provides contextual framing only. It does not authenticate a user,
            grant authorization, or execute operational actions.
          </p>
        </div>
      </section>

      <section className="frontline-composer-panel">
        <div className="frontline-section-heading">
          <div>
            <span>CONTEXT & QUESTION</span>
            <h3>Ask a frontline question</h3>
            <p>Choose a real operational record and describe the situation.</p>
          </div>
        </div>
        <form onSubmit={submit} className="frontline-form">
          <label>
            <span>Role</span>
            <select value={role} onChange={(event) => setRole(event.target.value)}>
              {roleOptions.map((option) => (
                <option key={option.value} value={option.value}>{option.label}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Scope</span>
            <select
              value={scope}
              onChange={(event) => {
                setScope(event.target.value)
                setScopeId('')
              }}
            >
              {scopeOptions.map((option) => (
                <option key={option.value} value={option.value}>{option.label}</option>
              ))}
            </select>
          </label>
          <label>
            <span>Scope ID</span>
            <input
              value={scopeId}
              onChange={(event) => setScopeId(event.target.value)}
              placeholder={
                scope === 'order'
                  ? 'For example: ORD_001181'
                  : scope === 'exception'
                    ? 'For example: EXC_000001'
                    : 'For example: ST001'
              }
            />
          </label>
          <label className="frontline-question-field">
            <span>Question</span>
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              rows={4}
              maxLength={1000}
              placeholder="Describe what you need to understand or decide."
            />
            <small>{question.trim().length}/1000 characters</small>
          </label>
          <div className="frontline-form-actions">
            <button type="submit" disabled={!canSubmit}>
              {status === 'loading'
                ? <><RefreshCw className="frontline-spinner" size={16} /> Asking assistant</>
                : <><Sparkles size={16} /> Ask assistant</>}
            </button>
            {status !== 'idle' && (
              <button type="button" className="frontline-reset" onClick={resetRequest}>
                Clear
              </button>
            )}
          </div>
        </form>
      </section>

      {status === 'loading' && (
        <section className="frontline-state-panel" role="status">
          <RefreshCw className="frontline-spinner" size={20} />
          <div>
            <strong>Building grounded frontline guidance</strong>
            <span>Retrieving operational evidence and approved SOP context.</span>
          </div>
        </section>
      )}

      {status === 'error' && (
        <section className="frontline-state-panel frontline-error-panel" role="alert">
          <AlertCircle size={20} />
          <div>
            <strong>Request could not be completed</strong>
            <span>{error}</span>
            <button type="button" onClick={retry} disabled={!canSubmit}>
              <RefreshCw size={14} /> Retry
            </button>
          </div>
        </section>
      )}

      {status === 'complete' && response && (
        <>
          <section className="frontline-context-panel">
            <div className="frontline-section-heading">
              <div>
                <span>REQUEST CONTEXT</span>
                <h3>Role and operational scope</h3>
              </div>
              <span className={`frontline-status frontline-status--${response.explanation_status}`}>
                {response.explanation_status === 'available' ? 'Explanation ready' : 'Explanation unavailable'}
              </span>
            </div>
            <dl className="frontline-context-grid">
              <div><dt>Role</dt><dd>{getText(requestContext.role) || 'Unavailable'}</dd></div>
              <div><dt>Scope</dt><dd>{getText(contextScope.type) || 'Unavailable'}</dd></div>
              <div><dt>Scope ID</dt><dd>{getText(contextScope.id) || 'Unavailable'}</dd></div>
              <div><dt>Classification</dt><dd>{getText(dataContext.classification) || 'Unavailable'}</dd></div>
              <div><dt>Live operations</dt><dd>{dataContext.live_operations === false ? 'No' : 'Unavailable'}</dd></div>
              <div><dt>Human review</dt><dd>{response.human_review_required ? 'Required' : 'Not stated'}</dd></div>
            </dl>
            <p className="frontline-question-text">
              <strong>Question:</strong> {getText(requestContext.question) || 'Unavailable'}
            </p>
          </section>

          {explanationUnavailable && (
            <section className="frontline-state-panel frontline-error-panel" role="alert">
              <XCircle size={20} />
              <div>
                <strong>AI explanation unavailable</strong>
                <span>
                  {getText(response.error_code) || 'The backend did not provide an explanation.'}
                  Deterministic evidence remains available below.
                </span>
              </div>
            </section>
          )}

          {getArray(response.insufficient_context).length > 0 && (
            <section className="frontline-warning-panel" role="status">
              <AlertTriangle size={18} />
              <div>
                <strong>Context and evidence warnings</strong>
                <InsufficiencyList items={response.insufficient_context} />
              </div>
            </section>
          )}

          {getArray(response.uncertainties).length > 0 && (
            <section className="frontline-warning-panel" role="status">
              <AlertTriangle size={18} />
              <div>
                <strong>Uncertainties</strong>
                <UncertaintyList items={response.uncertainties} />
              </div>
            </section>
          )}

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>SITUATION</span>
                <h3>Situation summary</h3>
              </div>
            </div>
            <p className="frontline-summary">
              {getText(response.situation_summary) || 'No situation summary was returned.'}
            </p>
          </section>

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>OBSERVED FACTS</span>
                <h3>Key findings</h3>
              </div>
            </div>
            <FindingList items={response.key_findings} emptyMessage="No key findings were returned." />
          </section>

          <section className="frontline-panel frontline-causes-panel">
            <div className="frontline-section-heading">
              <div>
                <span>HYPOTHESIS ONLY</span>
                <h3>Possible causes</h3>
              </div>
            </div>
            <FindingList
              items={response.possible_causes}
              emptyMessage="No possible causes were returned."
              variant="hypothesis"
            />
          </section>

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>ADVISORY ACTIONS</span>
                <h3>Recommended next steps</h3>
              </div>
              <span className="frontline-review-note"><CheckCircle2 size={14} /> Human review required</span>
            </div>
            <RecommendationList items={response.recommended_next_steps} />
          </section>

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>APPROVED SOURCES</span>
                <h3>SOP citations</h3>
              </div>
              <FileText size={18} />
            </div>
            <CitationList items={response.sop_citations} />
          </section>

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>EXCEPTION STATE</span>
                <h3>Current exception context</h3>
              </div>
            </div>
            <ExceptionState
              state={response.current_exception_state}
              records={response.current_exception_records}
            />
          </section>

          <section className="frontline-panel">
            <div className="frontline-section-heading">
              <div>
                <span>DETERMINISTIC EVIDENCE</span>
                <h3>Evidence and source references</h3>
              </div>
            </div>
            <DeterministicEvidence evidence={evidence} />
          </section>
        </>
      )}
    </div>
  )
}
