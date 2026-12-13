
import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000',
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export const getKpis = () => api.get('/api/kpis')
export const getSlaSummary = () => api.get('/api/sla/summary')
export const getSlaOrders = () => api.get('/api/sla/orders')
export const getSlaPredictions = (asOf, config = {}) =>
  api.get('/api/sla/predictions', {
    ...config,
    params: asOf ? { as_of: asOf } : undefined,
  })
export const askFrontlineAssistant = (payload, config = {}) =>
  api.post('/api/frontline/ask', payload, config)
export const getStores = () => api.get('/api/stores')
export const getExceptions = () => api.get('/api/exceptions')
export const getRegionalCrossStore = (filters = {}, config = {}) => {
  const params = new URLSearchParams()

  if (typeof filters.zone === 'string' && filters.zone.trim()) {
    params.append('zone', filters.zone.trim())
  }

  const storeIds = Array.isArray(filters.store_ids)
    ? filters.store_ids
    : filters.store_ids
      ? [filters.store_ids]
      : []

  storeIds.forEach((storeId) => {
    const normalizedStoreId = String(storeId).trim()
    if (normalizedStoreId) params.append('store_ids', normalizedStoreId)
  })

  return api.get('/api/regional/cross-store', {
    ...config,
    params,
    paramsSerializer: (value) => value.toString(),
  })
}
export const getExceptionDetails = (exceptionId) =>
  api.get(`/api/exceptions/${encodeURIComponent(exceptionId)}`)
export const assignException = (exceptionId, assignedTo) =>
  api.patch(`/api/exceptions/${encodeURIComponent(exceptionId)}/assign`, {
    assigned_to: assignedTo,
  })
export const submitExceptionApproval = (exceptionId, decision, approver) =>
  api.post(`/api/exceptions/${encodeURIComponent(exceptionId)}/approval`, {
    decision,
    approver,
  })
export const resolveException = (exceptionId, resolution) =>
  api.post(`/api/exceptions/${encodeURIComponent(exceptionId)}/resolve`, {
    resolution,
  })

export const buildCopilotPayload = (scope, scopeId) => {
  const payload = { scope }

  if (scope !== 'network') {
    payload.scope_id = scopeId
  }

  return payload
}

export const analyzeCopilot = (scope, scopeId, config = {}) =>
  api.post(
    '/api/copilot/analyze',
    buildCopilotPayload(scope, scopeId),
    config,
  )

export const explainCopilot = (scope, scopeId, config = {}) =>
  api.post(
    '/api/copilot/explain',
    buildCopilotPayload(scope, scopeId),
    {
      ...config,
      timeout: 35000,
    },
  )

export const askSopAssistant = (query) =>
  api.post('/api/sop/ask', {
    query,
    top_k: 5,
  })

export default api
