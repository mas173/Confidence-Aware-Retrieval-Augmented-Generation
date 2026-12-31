import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  checkHealth,
  extractErrorMessage,
  listDocuments,
  listExperiments,
} from '../services/api'

export default function DashboardPage() {
  const [documents, setDocuments] = useState([])
  const [experiments, setExperiments] = useState([])
  const [healthStatus, setHealthStatus] = useState('checking')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let active = true
    Promise.all([checkHealth(), listDocuments(), listExperiments()])
      .then(([health, docs, exps]) => {
        if (!active) return
        setHealthStatus(health?.status || 'healthy')
        setDocuments(docs)
        setExperiments(exps)
      })
      .catch((err) => {
        if (!active) return
        setHealthStatus('offline')
        setError(extractErrorMessage(err, 'Could not connect to backend API.'))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const indexedCount = documents.filter((d) => d.is_indexed).length
  const totalChunks = documents.reduce((acc, d) => acc + (d.total_chunks || 0), 0)

  return (
    <div>
      <div className="page-header">
        <h1>Dashboard</h1>
        <p>
          Overview of uploaded document collections, recent experiments, and
          backend status.
        </p>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">System Status</div>
          <div className="kpi-value" style={{ fontSize: '1.25rem' }}>
            {healthStatus}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Documents</div>
          <div className="kpi-value">{documents.length}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Indexed Docs</div>
          <div className="kpi-value">{indexedCount}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Total Chunks</div>
          <div className="kpi-value">{totalChunks}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Experiments</div>
          <div className="kpi-value">{experiments.length}</div>
        </div>
      </div>

      <div className="card">
        <h2>Quick Workflow</h2>
        <div className="form-row">
          <Link to="/documents" className="btn btn-primary">
            1. Upload &amp; Index Documents
          </Link>
          <Link to="/query" className="btn">
            2. Ask Questions (E1 / E2 / E3)
          </Link>
          <Link to="/research" className="btn">
            3. Inspect Research Dashboard
          </Link>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Recent Documents</h2>
          {loading ? (
            <p className="muted">Loading...</p>
          ) : documents.length === 0 ? (
            <p className="muted">No documents uploaded yet.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Chunks</th>
                    <th>Indexed</th>
                  </tr>
                </thead>
                <tbody>
                  {documents.slice(0, 5).map((doc) => (
                    <tr key={doc.document_id}>
                      <td>{doc.filename}</td>
                      <td className="mono">{doc.total_chunks}</td>
                      <td>
                        <span
                          className={
                            doc.is_indexed ? 'badge badge-ok' : 'badge'
                          }
                        >
                          {doc.is_indexed ? 'Indexed' : 'Pending'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Recent Experiments</h2>
          {loading ? (
            <p className="muted">Loading...</p>
          ) : experiments.length === 0 ? (
            <p className="muted">No experiments recorded yet.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Strategy</th>
                    <th>Split</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.slice(0, 5).map((exp) => (
                    <tr key={exp.experiment_id}>
                      <td>{exp.experiment_name}</td>
                      <td className="mono">{exp.strategy}</td>
                      <td>{exp.split}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
