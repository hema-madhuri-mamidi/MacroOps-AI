import { useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'
import {
  analyzeCopilot,
  explainCopilot,
} from '../api'
import './CopilotPage.css'

const scopeLabels = {
  network: 'Network',
  store: 'Store',
  order: 'Order',
  exception: 'Exception',
}

function getArray(value) {
  return Array.isArray(value) ? value : []
}

function getText(value) {
  if (value === null || value === undefined) return ''
  return String(value)
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

function buildScopeOptions(scope, stores, slaOrders, exceptions) {
  if (scope === 'store') {
    return getArray(stores)
      .map((store) => {
        const id = getText(store?.store_id).trim()
        if (!id) return null

        const name = getText(store?.store_name).trim()
        return {
          id,
          label: name ? `${name} · ${id}` : id,
        }
      })
      .filter(Boolean)
  }

  if (scope === 'order') {
    return getArray(slaOrders)
      .map((order) => {
        const id = getText(order?.order_id).trim()
        if (!id) return null

        const details = [
          getText(order?.store_id).trim(),
          getText(order?.sla_status).trim(),
          getText(order?.current_stage).trim(),
        ].filter(Boolean)

        return {
          id,
          label: details.length ? `${id} · ${details.join(' · ')}` : id,
        }
      })
      .filter(Boolean)
  }

  if (scope === 'exception') {
    return getArray(exceptions)
      .map((exception) => {
        const id = getText(exception?.exception_id).trim()
        if (!id) return null

        const details = [
          getText(exception?.category).trim(),
          getText(exception?.order_id).trim(),
          getText(exception?.store_id).trim(),
        ].filter(Boolean)

        return {
          id,
          label: details.length ? `${id} · ${details.join(' · ')}` : id,
        }
      })
      .filter(Boolean)
  }

  return []
}

function deduplicateOptions(options) {
  const seen = new Set()
  return options.filter((option) => {
    const key = option.id.toLowerCase()
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function getSourceState(scope, stores, storesLoading, storesError, slaOrders, slaOrdersLoading, slaOrdersError, exceptions, exceptionsLoading, exceptionsError) {
  if (scope === 'store') {
    return {
      loading: Boolean(storesLoading),
      error: getText(storesError).trim(),
      records: getArray(stores),
    }
  }

  if (scope === 'order') {
    return {
      loading: Boolean(slaOrdersLoading),
      error: getText(slaOrdersError).trim(),
      records: getArray(slaOrders),
    }
  }

  if (scope === 'exception') {
    return {
      loading: Boolean(exceptionsLoading),
      error: getText(exceptionsError).trim(),
      records: getArray(exceptions),
    }
  }

  return {
    loading: false,
    error: '',
    records: [],
  }
}

function getApiErrorMessage(error) {
  const status = error?.response?.status
  const detail = error?.response?.data?.detail

  if (status === 422) {
    return 'The selected scope or scope ID was invalid.'
  }
  if (status === 404) {
    return 'No matching operational record was found.'
  }
  if (status === 500) {
    const detailText = typeof detail === 'string' ? detail : ''
    const datasetValidationPattern =
      /\b(?:dataset|identifier column|required dataset)\b/i

    if (datasetValidationPattern.test(detailText)) {
      return 'The backend could not validate the operational dataset.'
    }
    return 'The backend encountered an unexpected failure.'
  }

  if (typeof detail === 'string' && detail.trim()) {
    return detail.trim()
  }
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => item?.msg).filter(Boolean)
    if (messages.length) return messages.join(' ')
  }

  return getText(error?.message).trim() || 'Unable to contact the Copilot backend.'
}

function isCancellationError(error) {
  return (
    error?.code === 'ERR_CANCELED'
    || error?.name === 'CanceledError'
    || getText(error?.message).toLowerCase() === 'canceled'
  )
}

function isTimeoutError(error) {
  return (
    error?.code === 'ECONNABORTED'
    || getText(error?.message).toLowerCase().includes('timeout')
  )
}

function isValidAnalyzeResponse(data) {
  return (
    isObject(data)
    && isObject(data.scope)
    && isObject(data.data_context)
  )
}

function isValidExplainResponse(data) {
  return (
    isObject(data)
    && ['available', 'unavailable'].includes(data.explanation_status)
  )
}

function getEvidence(response, mode) {
  if (mode === 'analyze') return isObject(response) ? response : null
  if (mode === 'explain' && isObject(response?.evidence)) {
    return response.evidence
  }
  return null
}

function getEvidenceReferences(item) {
  return getArray(item?.evidence)
}

function isCoralEvidenceCode(code) {
  const normalized = getText(code).trim().toLowerCase()
  return (
    normalized.includes('breach')
    || normalized.includes('exception')
    || normalized.includes('short_pick')
  )
}

function formatEvidenceValue(value) {
  if (value === null || value === undefined || value === '') {
    return 'Unavailable'
  }
  if (typeof value === 'boolean') {
    return value ? 'Yes' : 'No'
  }
  if (typeof value === 'object') {
    return JSON.stringify(value)
  }
  return getText(value)
}

function EmptyState({ message }) {
  return <div className="copilot-page-empty">{message}</div>
}

function EvidenceReferenceList({
  items,
  tone = 'teal',
  emptyMessage = 'No record references returned.',
}) {
  const references = getArray(items)
  if (!references.length) {
    return emptyMessage
      ? <span className="copilot-page-muted">{emptyMessage}</span>
      : null
  }

  return (
    <ul className={`copilot-page-reference-list copilot-page-reference-list--${tone}`}>
      {references.map((reference, index) => (
        <li key={`${reference?.dataset || 'dataset'}-${reference?.record_id || index}`}>
          <div className="copilot-page-reference-heading">
            <div>
              <span>Dataset</span>
              <code>{getText(reference?.dataset) || 'Unavailable'}</code>
            </div>
            <div>
              <span>Record ID</span>
              <strong>{getText(reference?.record_id) || 'Unavailable'}</strong>
            </div>
          </div>
          <EvidenceFieldList fields={reference?.fields} />
        </li>
      ))}
    </ul>
  )
}

function EvidenceFieldList({ fields }) {
  const fieldEntries = isObject(fields) ? Object.entries(fields) : []
  if (!fieldEntries.length) {
    return <span className="copilot-page-muted">No evidence fields returned.</span>
  }

  return (
    <dl className="copilot-page-evidence-fields">
      {fieldEntries.map(([field, value]) => (
        <div key={field}>
          <dt>{field}</dt>
          <dd>{formatEvidenceValue(value)}</dd>
        </div>
      ))}
    </dl>
  )
}

function FindingList({ items, emptyMessage, variant = 'default' }) {
  const findings = getArray(items)
  if (!findings.length) return <EmptyState message={emptyMessage} />

  return (
    <ul className="copilot-page-item-list">
      {findings.map((item, index) => (
        <li
          className={
            variant === 'fact'
              ? 'copilot-page-fact-card'
              : ''
          }
          key={`${item?.code || 'finding'}-${index}`}
        >
          <div className="copilot-page-item-heading">
            <strong>{getText(item?.description) || getText(item?.message) || 'Finding returned without a description.'}</strong>
            {item?.certainty && <span>{getText(item.certainty)}</span>}
          </div>
          {item?.code && (
            <code
              className={
                variant === 'fact'
                  ? `copilot-page-fact-code${
                    isCoralEvidenceCode(item.code)
                      ? ' copilot-page-fact-code--coral'
                      : ''
                  }`
                  : ''
              }
            >
              {getText(item.code)}
            </code>
          )}
          <EvidenceReferenceList
            items={getEvidenceReferences(item)}
            tone={variant === 'fact' ? 'green' : 'teal'}
          />
        </li>
      ))}
    </ul>
  )
}

function formatMetricValue(value, suffix = '') {
  if (
    value === null
    || value === undefined
    || (typeof value === 'number' && !Number.isFinite(value))
  ) {
    return 'Unavailable'
  }
  if (typeof value === 'boolean') {
    return value ? 'Yes' : 'No'
  }
  const text = getText(value).trim()
  return text ? `${text}${suffix}` : 'Unavailable'
}

function MetricCards({ title, metrics, values }) {
  if (!isObject(values)) {
    return <EmptyState message={`No ${title.toLowerCase()} summary was returned.`} />
  }

  return (
    <div className="copilot-page-metric-section">
      <h4>{title}</h4>
      <div className="copilot-page-metric-grid">
        {metrics.map(({ key, label, suffix = '' }) => (
          <article className="copilot-page-metric-card" key={key}>
            <span>{label}</span>
            <strong>{formatMetricValue(values[key], suffix)}</strong>
          </article>
        ))}
      </div>
    </div>
  )
}

function SummaryView({ scope, dataContext, summary }) {
  const scopeType = getText(scope?.type).trim()
  const scopeId = scope?.id
  const scopeIdText = (
    scopeId === null || scopeId === undefined || getText(scopeId).trim() === ''
      ? scopeType === 'network' ? 'Network' : 'Unavailable'
      : getText(scopeId).trim()
  )
  const classification = getText(dataContext?.classification).trim()
  const liveOperations = dataContext?.live_operations
  const sources = summary?.sources

  return (
    <div className="copilot-page-summary-view">
      <div className="copilot-page-context-grid">
        <article className="copilot-page-context-card copilot-page-context-card--blue">
          <span>Scope</span>
          <strong>{scopeType || 'Unavailable'}</strong>
          <small>{scopeIdText}</small>
        </article>
        <article className="copilot-page-context-card copilot-page-context-card--blue">
          <span>Data context</span>
          <strong>
            {classification === 'synthetic_snapshot'
              ? 'Synthetic snapshot'
              : classification || 'Unavailable'}
          </strong>
          <small>
            Live operations: {formatMetricValue(liveOperations)}
          </small>
        </article>
      </div>

      {isObject(summary) ? (
        <>
          <MetricCards
            title="KPI summary"
            values={summary.kpis}
            metrics={[
              { key: 'total_orders', label: 'Total orders' },
              { key: 'delivered_orders', label: 'Delivered orders' },
              { key: 'cancelled_orders', label: 'Cancelled orders' },
              { key: 'sla_breached_orders', label: 'SLA breached' },
              { key: 'sla_at_risk_orders', label: 'SLA at risk' },
              { key: 'on_time_delivery_rate', label: 'On-time delivery rate', suffix: '%' },
              { key: 'average_picking_time_minutes', label: 'Average picking', suffix: ' min' },
              { key: 'average_packing_time_minutes', label: 'Average packing', suffix: ' min' },
              { key: 'inventory_mismatch_count', label: 'Inventory mismatches' },
              { key: 'inventory_mismatch_rate', label: 'Inventory mismatch rate', suffix: '%' },
              { key: 'total_exceptions', label: 'Total exceptions' },
              { key: 'unresolved_exceptions', label: 'Unresolved exceptions' },
            ]}
          />
          <MetricCards
            title="SLA summary"
            values={summary.sla}
            metrics={[
              { key: 'total_orders', label: 'Total orders' },
              { key: 'delivered_orders', label: 'Delivered orders' },
              { key: 'on_time_delivered', label: 'On-time delivered' },
              { key: 'delivered_late', label: 'Delivered late' },
              { key: 'total_breached', label: 'Total breached' },
              { key: 'active_orders', label: 'Active orders' },
              { key: 'active_at_risk', label: 'Active at risk' },
              { key: 'active_breached', label: 'Active breached' },
              { key: 'sla_compliance_rate', label: 'SLA compliance', suffix: '%' },
            ]}
          />
        </>
      ) : (
        <EmptyState message="No summary was returned." />
      )}

      <details className="copilot-page-source-details copilot-page-collapsible">
        <summary>Source traceability</summary>
        <div className="copilot-page-source-scroll">
          <SourceTraceabilityList sources={sources} />
        </div>
      </details>
    </div>
  )
}

function SourceTraceabilityList({ sources }) {
  if (!isObject(sources) || Object.keys(sources).length === 0) {
    return <EmptyState message="No source traceability was returned." />
  }

  return (
    <div className="copilot-page-source-list">
      {Object.entries(sources).map(([sourceType, sourceEntries]) => {
        const entries = getArray(sourceEntries)
        const sourceTypeLabel = (
          sourceType === 'kpis'
            ? 'KPI source'
            : sourceType === 'sla'
              ? 'SLA source'
              : sourceType
        )

        if (!entries.length) {
          return (
            <article
              className="copilot-page-source-card copilot-page-source-card--teal"
              key={`${sourceType}-empty`}
            >
              <div className="copilot-page-source-card-heading">
                <span>{sourceTypeLabel}</span>
                <strong>No source records returned</strong>
              </div>
            </article>
          )
        }

        return entries.map((source, index) => {
          const recordIds = getArray(source?.record_ids)
          const fields = getArray(source?.fields)
          const recordCount = Array.isArray(source?.record_ids)
            ? recordIds.length
            : 'Unavailable'

          return (
            <article
              className="copilot-page-source-card"
              key={`${sourceType}-${source?.dataset || 'source'}-${index}`}
            >
              <div className="copilot-page-source-card-heading">
                <span>{sourceTypeLabel}</span>
                <strong>{getText(source?.dataset) || 'Unavailable'}</strong>
              </div>
              <dl className="copilot-page-source-details-grid">
                <div>
                  <dt>Source records</dt>
                  <dd>{recordCount}</dd>
                </div>
                <div>
                  <dt>Record IDs</dt>
                  <dd>
                    {recordIds.length > 0 ? (
                      <div className="copilot-page-source-record-list">
                        {recordIds.map((recordId, recordIndex) => (
                          <code key={`${recordId}-${recordIndex}`}>
                            {formatEvidenceValue(recordId)}
                          </code>
                        ))}
                      </div>
                    ) : (
                      <span className="copilot-page-muted">Unavailable</span>
                    )}
                  </dd>
                </div>
                <div>
                  <dt>Relevant fields</dt>
                  <dd>
                    {fields.length > 0 ? (
                      <div className="copilot-page-source-field-list">
                        {fields.map((field, fieldIndex) => (
                          <code key={`${field}-${fieldIndex}`}>
                            {formatEvidenceValue(field)}
                          </code>
                        ))}
                      </div>
                    ) : (
                      <span className="copilot-page-muted">Unavailable</span>
                    )}
                  </dd>
                </div>
              </dl>
            </article>
          )
        })
      })}
    </div>
  )
}

function UncertaintyList({ items, emptyMessage = 'No uncertainties were returned.' }) {
  const uncertainties = getArray(items)
  if (!uncertainties.length) {
    return <EmptyState message={emptyMessage} />
  }

  return (
    <ul className="copilot-page-item-list">
      {uncertainties.map((item, index) => (
        <li key={`${item?.code || 'uncertainty'}-${index}`}>
          {item?.code && <code>{getText(item.code)}</code>}
          <p>{getText(item?.message) || 'An uncertainty was returned without a message.'}</p>
          <EvidenceReferenceList
            items={getEvidenceReferences(item)}
            emptyMessage={null}
          />
        </li>
      ))}
    </ul>
  )
}

function StageDurationTable({ items }) {
  const durations = getArray(items)
  if (!durations.length) {
    return <EmptyState message="No stage durations were returned." />
  }

  return (
    <div className="copilot-page-stage-table-wrap">
      <table className="copilot-page-stage-table">
        <thead>
          <tr>
            <th>Order ID</th>
            <th>Stage</th>
            <th>Status</th>
            <th>Duration</th>
            <th>Reason</th>
          </tr>
        </thead>
        <tbody>
          {durations.map((duration, index) => {
            const available = duration?.status === 'available'
            const durationValue = (
              available
              && typeof duration?.duration_minutes === 'number'
              && Number.isFinite(duration.duration_minutes)
            )
              ? duration.duration_minutes
              : null

            return (
              <tr key={`${duration?.order_id || 'order'}-${duration?.stage || index}`}>
                <td data-label="Order ID">{getText(duration?.order_id) || '—'}</td>
                <td data-label="Stage">{getText(duration?.stage) || '—'}</td>
                <td data-label="Status">{getText(duration?.status) || '—'}</td>
                <td data-label="Duration">
                  {durationValue === null ? '—' : `${durationValue} min`}
                </td>
                <td data-label="Reason">{getText(duration?.reason) || '—'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function PossibleExplanationList({ items }) {
  const explanations = getArray(items)
  if (!explanations.length) {
    return <EmptyState message="No possible explanations were returned." />
  }

  return (
    <ul className="copilot-page-item-list">
      {explanations.map((item, index) => (
        <li
          className="copilot-page-explanation-card"
          key={`${item?.code || 'explanation'}-${index}`}
        >
          <span className="copilot-page-explanation-label">
            Possible explanations — not established causes
          </span>
          <p>{getText(item?.description) || 'Explanation returned without a description.'}</p>
          <dl className="copilot-page-explanation-details">
            {item?.code && <div><dt>Code</dt><dd>{getText(item.code)}</dd></div>}
            {item?.order_id && <div><dt>Order ID</dt><dd>{getText(item.order_id)}</dd></div>}
            {item?.certainty && <div><dt>Certainty</dt><dd>{getText(item.certainty)}</dd></div>}
          </dl>
          <EvidenceReferenceList
            items={getEvidenceReferences(item)}
            tone="violet"
          />
        </li>
      ))}
    </ul>
  )
}

function MissingDataDetails({ item }) {
  const detailFields = [
    ['missing_records', 'Missing records'],
    ['missing_values', 'Missing values'],
    ['missing_datasets', 'Missing datasets'],
    ['missing_columns', 'Missing columns'],
    ['unidentified_datasets', 'Unidentified datasets'],
    ['schema_gaps', 'Schema gaps'],
    ['unidentified_records', 'Unidentified records'],
  ]
  const availableDetails = detailFields.filter(([key]) => (
    Array.isArray(item?.[key]) && item[key].length > 0
  ))

  if (!availableDetails.length) return null

  return (
    <div className="copilot-page-missing-details">
      {availableDetails.map(([key, label]) => (
        <details key={key}>
          <summary>{label}</summary>
          <pre>{JSON.stringify(item[key], null, 2)}</pre>
        </details>
      ))}
    </div>
  )
}

function InsufficientEvidenceList({ items }) {
  const entries = getArray(items)
  if (!entries.length) {
    return <EmptyState message="No insufficient evidence returned." />
  }

  return (
    <ul className="copilot-page-item-list">
      {entries.map((item, index) => (
        <li key={`${item?.code || 'insufficient'}-${index}`}>
          {item?.code && <code>{getText(item.code)}</code>}
          <p>{getText(item?.message) || 'Insufficient evidence was returned without a message.'}</p>
          <EvidenceReferenceList items={getEvidenceReferences(item)} />
          <MissingDataDetails item={item} />
        </li>
      ))}
    </ul>
  )
}

function CitationList({ items }) {
  const citations = getArray(items)
  if (!citations.length) {
    return <EmptyState message="No SOP citations were returned." />
  }

  return (
    <ul className="copilot-page-citation-list">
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

function RecommendationList({ items, mode }) {
  const recommendations = getArray(items)
  if (!recommendations.length) {
    return (
      <EmptyState
        message={
          mode === 'ai'
            ? 'No AI-generated SOP-grounded recommendation was returned.'
            : 'No deterministic recommendation was returned.'
        }
      />
    )
  }

  return (
    <ul className="copilot-page-recommendation-list">
      {recommendations.map((recommendation, index) => (
        <li key={`${recommendation?.step || 'recommendation'}-${index}`}>
          <span>{mode === 'ai' ? 'AI-grounded step' : 'Deterministic step'}</span>
          <p>{getText(recommendation?.step) || 'Recommendation returned without text.'}</p>
          {mode === 'ai' && (
            <CitationList items={recommendation?.sop_citations} />
          )}
        </li>
      ))}
    </ul>
  )
}

function DeterministicEvidence({ evidence }) {
  if (!isObject(evidence)) {
    return <EmptyState message="No deterministic evidence was returned." />
  }

  return (
    <div className="copilot-page-evidence">
      <section className="copilot-page-evidence-section copilot-page-summary-section">
        <h4>Summary</h4>
        <SummaryView
          scope={evidence.scope}
          dataContext={evidence.data_context}
          summary={evidence.summary}
        />
      </section>
      <details className="copilot-page-evidence-section copilot-page-collapsible copilot-page-stage-section">
        <summary>Stage durations</summary>
        <div className="copilot-page-stage-scroll">
          <StageDurationTable items={evidence.stage_durations} />
        </div>
      </details>
      <details
        className="copilot-page-evidence-section copilot-page-collapsible copilot-page-facts-section"
        open
      >
        <summary>Observed facts</summary>
        <div className="copilot-page-list-scroll">
          <FindingList
            items={evidence.observed_facts}
            emptyMessage="No observed facts were returned."
            variant="fact"
          />
        </div>
      </details>
      <details
        className="copilot-page-evidence-section copilot-page-collapsible copilot-page-explanations-section"
        open
      >
        <summary>Possible explanations</summary>
        <div className="copilot-page-list-scroll">
          <PossibleExplanationList items={evidence.possible_explanations} />
        </div>
      </details>
      <details
        className="copilot-page-evidence-section copilot-page-collapsible copilot-page-insufficient-section"
        open
      >
        <summary>Insufficient evidence</summary>
        <div className="copilot-page-list-scroll">
          <InsufficientEvidenceList items={evidence.insufficient_evidence} />
        </div>
      </details>
      <details className="copilot-page-collapsible copilot-page-json-section">
        <summary>Complete deterministic evidence JSON</summary>
        <div className="copilot-page-json-scroll">
          <pre>{JSON.stringify(evidence, null, 2)}</pre>
        </div>
      </details>
    </div>
  )
}

function ExplanationUnavailable({ response, evidence }) {
  return (
    <>
      <section className="copilot-page-status-panel copilot-page-error-panel" role="alert">
        <AlertCircle size={20} />
        <div>
          <strong>AI explanation unavailable</strong>
          <p>{getText(response?.error_code) || 'The backend did not provide an explanation.'}</p>
          <span>The deterministic evidence remains available below.</span>
        </div>
      </section>
      <section className="copilot-page-panel copilot-page-ai-uncertainties">
        <h3>Uncertainties</h3>
        <UncertaintyList items={response?.uncertainties} />
      </section>
      <section className="copilot-page-panel copilot-page-ai-insufficient">
        <h3>Insufficient evidence</h3>
        <UncertaintyList
          items={response?.insufficient_evidence}
          emptyMessage="No insufficient evidence returned."
        />
      </section>
      <section className="copilot-page-panel copilot-page-ai-deterministic">
        <h3>Deterministic evidence</h3>
        <DeterministicEvidence evidence={evidence} />
      </section>
    </>
  )
}

function ExplanationAvailable({ response, evidence }) {
  return (
    <>
      <section className="copilot-page-panel copilot-page-ai-summary">
        <div className="copilot-page-panel-heading">
          <div>
            <span>AI explanation</span>
            <h3>Situation summary</h3>
          </div>
          <CheckCircle2 size={18} />
        </div>
        <p className="copilot-page-summary">
          {getText(response?.situation_summary) || 'No situation summary was returned.'}
        </p>
      </section>

      <section className="copilot-page-panel copilot-page-ai-findings">
        <h3>Key findings</h3>
        <FindingList items={response?.key_findings} emptyMessage="No key findings were returned." />
      </section>

      <section className="copilot-page-panel copilot-page-ai-causes">
        <h3>Possible causes</h3>
        <FindingList items={response?.possible_causes} emptyMessage="No possible causes were returned." />
      </section>

      <section className="copilot-page-panel copilot-page-ai-recommendations">
        <div className="copilot-page-panel-heading">
          <div>
            <span>Server-validated SOP text</span>
            <h3>AI-generated SOP-grounded recommendations</h3>
          </div>
          <Sparkles size={18} />
        </div>
        <RecommendationList items={response?.recommended_next_steps} mode="ai" />
      </section>

      <section className="copilot-page-panel copilot-page-ai-citations">
        <h3>SOP citations</h3>
        <CitationList items={response?.sop_citations} />
      </section>

      <section className="copilot-page-panel copilot-page-ai-uncertainties">
        <h3>Uncertainties</h3>
        <UncertaintyList items={response?.uncertainties} />
      </section>

      <section className="copilot-page-panel copilot-page-ai-insufficient">
        <h3>Insufficient evidence</h3>
        <UncertaintyList
          items={response?.insufficient_evidence}
          emptyMessage="No insufficient evidence returned."
        />
      </section>

      <section className="copilot-page-panel copilot-page-ai-deterministic">
        <h3>Deterministic evidence</h3>
        <DeterministicEvidence evidence={evidence} />
      </section>
    </>
  )
}

function AnalyzeResponse({ response }) {
  const recommendations = getArray(response?.recommendations)
  const stateChanges = getArray(response?.state_changes)

  return (
    <>
      <section className="copilot-page-status-panel copilot-page-success-panel">
        <CheckCircle2 size={20} />
        <div>
          <strong>Deterministic evidence generated</strong>
          <p>This request did not call Gemini and did not mutate operational state.</p>
        </div>
      </section>

      {recommendations.length > 0 && (
        <section className="copilot-page-panel copilot-page-deterministic-recommendations">
          <div className="copilot-page-panel-heading">
            <div>
              <span>Deterministic engine</span>
              <h3>Deterministic recommendations</h3>
            </div>
          </div>
          <RecommendationList items={recommendations} mode="deterministic" />
        </section>
      )}

      {stateChanges.length > 0 && (
        <details className="copilot-page-panel copilot-page-collapsible">
          <summary>State changes</summary>
          <div className="copilot-page-json-scroll">
            <pre>{JSON.stringify(stateChanges, null, 2)}</pre>
          </div>
        </details>
      )}

      <section className="copilot-page-panel copilot-page-deterministic-evidence">
        <h3>Deterministic evidence</h3>
        <DeterministicEvidence evidence={response} />
      </section>
    </>
  )
}

export default function CopilotPage({
  stores = [],
  storesLoading = false,
  storesError = '',
  slaOrders = [],
  slaOrdersLoading = false,
  slaOrdersError = '',
  exceptions = [],
  exceptionsLoading = false,
  exceptionsError = '',
}) {
  const [scope, setScope] = useState('network')
  const [scopeId, setScopeId] = useState('')
  const [status, setStatus] = useState('idle')
  const [error, setError] = useState('')
  const [response, setResponse] = useState(null)
  const [lastMode, setLastMode] = useState('')

  const requestSequenceRef = useRef(0)
  const controllerRef = useRef(null)
  const inFlightRef = useRef(null)
  const mountedRef = useRef(true)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestSequenceRef.current += 1
      controllerRef.current?.abort()
      controllerRef.current = null
      inFlightRef.current = null
    }
  }, [])

  const scopeOptions = useMemo(
    () => deduplicateOptions(
      buildScopeOptions(scope, stores, slaOrders, exceptions),
    ),
    [scope, stores, slaOrders, exceptions],
  )

  const sourceState = getSourceState(
    scope,
    stores,
    storesLoading,
    storesError,
    slaOrders,
    slaOrdersLoading,
    slaOrdersError,
    exceptions,
    exceptionsLoading,
    exceptionsError,
  )

  const scopeIdValid = (
    scope === 'network'
    || scopeOptions.some((option) => option.id === scopeId)
  )
  const loading = status === 'loading'
  const canRequest = (
    !loading
    && scopeIdValid
    && !sourceState.loading
    && !sourceState.error
  )

  function abortActiveRequest() {
    requestSequenceRef.current += 1
    controllerRef.current?.abort()
    controllerRef.current = null
    inFlightRef.current = null
  }

  function resetForSelection() {
    abortActiveRequest()
    setResponse(null)
    setError('')
    setStatus('idle')
    setLastMode('')
  }

  function handleScopeChange(event) {
    resetForSelection()
    setScope(event.target.value)
    setScopeId('')
  }

  function handleScopeIdChange(event) {
    resetForSelection()
    setScopeId(event.target.value)
  }

  function cancelRequest() {
    abortActiveRequest()
    setResponse(null)
    setError('')
    setStatus('idle')
  }

  async function runRequest(mode) {
    if (inFlightRef.current !== null) return
    if (scope !== 'network' && !scopeIdValid) {
      setStatus('error')
      setError('Select an actual record from the available source data.')
      return
    }

    const requestId = requestSequenceRef.current + 1
    requestSequenceRef.current = requestId
    const controller = new AbortController()
    controllerRef.current = controller
    inFlightRef.current = requestId

    setLastMode(mode)
    setResponse(null)
    setError('')
    setStatus('loading')

    try {
      const request = mode === 'analyze'
        ? analyzeCopilot(scope, scopeId, { signal: controller.signal })
        : explainCopilot(scope, scopeId, { signal: controller.signal })
      const result = await request

      if (
        !mountedRef.current
        || requestSequenceRef.current !== requestId
      ) {
        return
      }

      const data = result?.data
      const valid = mode === 'analyze'
        ? isValidAnalyzeResponse(data)
        : isValidExplainResponse(data)

      if (!valid) {
        setStatus('error')
        setError('The backend returned an empty or unsupported Copilot response.')
        return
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
      setError(
        isTimeoutError(requestError)
          ? 'The Copilot request timed out. Retry when the backend is available.'
          : getApiErrorMessage(requestError),
      )
    } finally {
      if (inFlightRef.current === requestId) {
        inFlightRef.current = null
      }
      if (controllerRef.current === controller) {
        controllerRef.current = null
      }
    }
  }

  function retry() {
    if (lastMode === 'analyze' || lastMode === 'explain') {
      void runRequest(lastMode)
    }
  }

  const evidence = getEvidence(response, lastMode)

  return (
    <div className="copilot-page">
      <header className="copilot-page-heading copilot-page-hero">
        <div>
          <span>OPERATIONS INTELLIGENCE</span>
          <h2>AI Operations Copilot</h2>
          <p>Analyze a synthetic operational snapshot or request a server-grounded AI explanation.</p>
        </div>
        <span className="copilot-page-hero-decoration" aria-hidden="true" />
      </header>

      <section className="copilot-page-warning copilot-page-human-review" role="note">
        <ShieldCheck size={19} />
        <div>
          <strong>Human review required</strong>
          <p>Copilot output supports investigation only. Review operational decisions before taking action.</p>
        </div>
      </section>

      <section className="copilot-page-warning copilot-page-synthetic-warning" role="note">
        <AlertTriangle size={19} />
        <div>
          <strong>Synthetic snapshot analysis</strong>
          <p>This prototype uses synthetic operational data and synthetic SOP content. It is not live operations or validated business policy.</p>
        </div>
      </section>

      <section className="copilot-page-panel copilot-page-controls">
        <div className="copilot-page-control-grid">
          <label>
            <span>Scope</span>
            <select value={scope} onChange={handleScopeChange}>
              {Object.entries(scopeLabels).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </label>

          {scope !== 'network' && (
            <label>
              <span>{scopeLabels[scope]} record</span>
              <select
                value={scopeId}
                onChange={handleScopeIdChange}
                disabled={sourceState.loading || Boolean(sourceState.error)}
              >
                <option value="">Select an actual {scopeLabels[scope].toLowerCase()} record</option>
                {scopeOptions.map((option) => (
                  <option key={option.id} value={option.id}>{option.label}</option>
                ))}
              </select>
            </label>
          )}
        </div>

        {scope !== 'network' && sourceState.loading && (
          <div className="copilot-page-source-state" role="status">
            <RefreshCw className="copilot-page-spinner" size={16} />
            Loading {scopeLabels[scope].toLowerCase()} records...
          </div>
        )}
        {scope !== 'network' && sourceState.error && (
          <div className="copilot-page-source-state copilot-page-source-error" role="alert">
            <AlertCircle size={16} />
            {sourceState.error}
          </div>
        )}
        {scope !== 'network' && !sourceState.loading && !sourceState.error && scopeOptions.length === 0 && (
          <div className="copilot-page-source-state">
            No actual {scopeLabels[scope].toLowerCase()} records are available.
          </div>
        )}

        <div className="copilot-page-actions">
          <button
            type="button"
            className="copilot-page-analyze-button"
            onClick={() => void runRequest('analyze')}
            disabled={!canRequest}
          >
            Analyze Evidence
          </button>
          <button
            type="button"
            className="copilot-page-primary"
            onClick={() => void runRequest('explain')}
            disabled={!canRequest}
          >
            Explain with AI
          </button>
          {loading && (
            <button type="button" className="copilot-page-cancel" onClick={cancelRequest}>
              <X size={15} /> Cancel request
            </button>
          )}
        </div>
      </section>

      {loading && (
        <section className="copilot-page-status-panel copilot-page-loading-state" role="status">
          <RefreshCw className="copilot-page-spinner" size={20} />
          <div>
            <strong>{lastMode === 'explain' ? 'Generating grounded explanation' : 'Analyzing deterministic evidence'}</strong>
            <p>Waiting for the Copilot backend response.</p>
          </div>
        </section>
      )}

      {status === 'error' && (
        <section className="copilot-page-status-panel copilot-page-error-panel" role="alert">
          <AlertCircle size={20} />
          <div>
            <strong>Copilot request could not be completed</strong>
            <p>{error}</p>
            <button type="button" onClick={retry} disabled={!lastMode}>
              <RefreshCw size={15} /> Retry
            </button>
          </div>
        </section>
      )}

      {status === 'complete' && response && lastMode === 'analyze' && (
        <AnalyzeResponse response={response} />
      )}

      {status === 'complete' && response && lastMode === 'explain' && (
        response.explanation_status === 'available'
          ? <ExplanationAvailable response={response} evidence={evidence} />
          : <ExplanationUnavailable response={response} evidence={evidence} />
      )}
    </div>
  )
}
