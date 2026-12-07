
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
export const getStores = () => api.get('/api/stores')
export const getExceptions = () => api.get('/api/exceptions')

export const askSopAssistant = (query) =>
  api.post('/api/sop/ask', {
    query,
    top_k: 5,
  })

export default api
