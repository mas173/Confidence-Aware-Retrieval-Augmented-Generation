import axios from 'axios'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
})

export function extractErrorMessage(err, fallback = 'Request failed.') {
  if (err?.response?.data?.detail) {
    const detail = err.response.data.detail
    return typeof detail === 'string' ? detail : JSON.stringify(detail)
  }
  if (err?.message) {
    return err.message
  }
  return fallback
}

export async function checkHealth() {
  const { data } = await api.get('/health')
  return data
}

export async function listDocuments() {
  const { data } = await api.get('/documents')
  return data
}

export async function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)
  const { data } = await api.post('/documents/upload', formData)
  return data
}

export async function indexDocuments(documentIds = null) {
  const payload = documentIds ? { document_ids: documentIds } : {}
  const { data } = await api.post('/documents/index', payload)
  return data
}

export async function deleteDocument(documentId) {
  const { data } = await api.delete(`/documents/${documentId}`)
  return data
}

export async function runQuery(payload) {
  const { data } = await api.post('/query', payload)
  return data
}

export async function listExperiments() {
  const { data } = await api.get('/experiments')
  return data
}

export async function getExperiment(experimentId) {
  const { data } = await api.get(`/experiments/${experimentId}`)
  return data
}

export async function runExperiment(payload) {
  const { data } = await api.post('/experiments/run', payload)
  return data
}
