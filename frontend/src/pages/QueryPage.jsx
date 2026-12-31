import { useState } from 'react'
import ConfidencePanel from '../components/ConfidencePanel'
import { extractErrorMessage, runQuery } from '../services/api'

const STRATEGY_OPTIONS = [
  { value: 'traditional_rag', label: 'Traditional RAG (E1)' },
  { value: 'threshold_rag', label: 'Fixed Similarity Threshold (E2)' },
  { value: 'confidence_aware', label: 'Confidence-Aware RAG (E3)' },
]

export default function QueryPage() {
  const [question, setQuestion] = useState('')
  const [strategy, setStrategy] = useState('confidence_aware')
  const [topK, setTopK] = useState(5)
  const [similarityThreshold, setSimilarityThreshold] = useState('0.55')
  const [confidenceThreshold, setConfidenceThreshold] = useState('0.65')
  const [includeDebug, setIncludeDebug] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  async function handleSubmit(e) {
    e.preventDefault()
    if (submitting) return
    if (!question.trim()) {
      setError('Please enter a question.')
      return
    }

    setError('')
    setResult(null)
    setSubmitting(true)
    try {
      const payload = {
        question: question.trim(),
        strategy,
        collection_id: 'default',
        top_k: Number(topK) || 5,
        include_debug: includeDebug,
      }
      if (strategy === 'threshold_rag' && similarityThreshold !== '') {
        payload.similarity_threshold = Number(similarityThreshold)
      }
      if (strategy === 'confidence_aware' && confidenceThreshold !== '') {
        payload.confidence_threshold = Number(confidenceThreshold)
      }
      const data = await runQuery(payload)
      setResult(data)
    } catch (err) {
      setError(extractErrorMessage(err, 'Query failed.'))
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div>
      <div className="page-header">
        <h1>Question-Answer Interface</h1>
        <p>
          Compare Traditional RAG, Fixed Similarity Threshold, and
          Confidence-Aware RAG on your indexed documents.
        </p>
      </div>

      <div className="card">
        <form onSubmit={handleSubmit}>
          <div className="field" style={{ marginBottom: '0.85rem' }}>
            <label htmlFor="question-input">Question</label>
            <textarea
              id="question-input"
              placeholder="Ask a question about your indexed documents..."
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={submitting}
            />
          </div>

          <div className="form-row">
            <div className="field">
              <label htmlFor="strategy-select">Retrieval Strategy</label>
              <select
                id="strategy-select"
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
                disabled={submitting}
              >
                {STRATEGY_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field" style={{ maxWidth: '120px' }}>
              <label htmlFor="top-k-input">Top K</label>
              <input
                id="top-k-input"
                type="number"
                min={1}
                max={50}
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
                disabled={submitting}
              />
            </div>

            {strategy === 'threshold_rag' && (
              <div className="field" style={{ maxWidth: '180px' }}>
                <label htmlFor="sim-thresh">Similarity Threshold</label>
                <input
                  id="sim-thresh"
                  type="number"
                  step="0.05"
                  min={-1}
                  max={1}
                  value={similarityThreshold}
                  onChange={(e) => setSimilarityThreshold(e.target.value)}
                  disabled={submitting}
                />
              </div>
            )}

            {strategy === 'confidence_aware' && (
              <div className="field" style={{ maxWidth: '180px' }}>
                <label htmlFor="conf-thresh">Confidence Threshold</label>
                <input
                  id="conf-thresh"
                  type="number"
                  step="0.05"
                  min={0}
                  max={1}
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(e.target.value)}
                  disabled={submitting}
                />
              </div>
            )}

            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={includeDebug}
                onChange={(e) => setIncludeDebug(e.target.checked)}
                disabled={submitting}
              />
              Include debug details
            </label>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting}
            >
              {submitting ? 'Running...' : 'Submit Question'}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {result && (
        <div>
          <div className="card">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: '0.5rem',
                marginBottom: '0.75rem',
              }}
            >
              <h2 style={{ margin: 0 }}>
                {result.abstained ? 'Insufficient Evidence' : 'Answer'}
              </h2>
              <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                <span className="badge mono">{result.strategy}</span>
                <span className="badge mono">
                  Rounds: {result.retrieval_rounds}
                </span>
                <span className="badge mono">
                  {result.timings_ms.total.toFixed(0)} ms
                </span>
              </div>
            </div>

            {result.abstained ? (
              <div className="alert alert-warn" style={{ marginBottom: 0 }}>
                <strong>System Abstained:</strong>{' '}
                {result.answer ||
                  'I cannot answer reliably from the available evidence.'}
                {result.abstention_reason && (
                  <div className="muted" style={{ marginTop: '0.35rem' }}>
                    Reason: {result.abstention_reason}
                  </div>
                )}
              </div>
            ) : (
              <p style={{ whiteSpace: 'pre-wrap' }}>{result.answer}</p>
            )}

            {result.unknown_citations?.length > 0 && (
              <div className="alert alert-warn" style={{ marginTop: '0.75rem' }}>
                Flagged unknown citation(s):{' '}
                <span className="mono">
                  {result.unknown_citations.join(', ')}
                </span>
              </div>
            )}

            <p className="muted mono" style={{ marginTop: '0.85rem' }}>
              Retrieval: {result.timings_ms.retrieval.toFixed(1)} ms |
              Generation: {result.timings_ms.generation.toFixed(1)} ms | Total:{' '}
              {result.timings_ms.total.toFixed(1)} ms
            </p>
          </div>

          <ConfidencePanel
            confidence={result.confidence}
            abstained={result.abstained}
          />

          <div className="card">
            <h2>Verified Sources ({result.sources?.length || 0})</h2>
            {!result.sources || result.sources.length === 0 ? (
              <p className="muted">No source passages cited.</p>
            ) : (
              result.sources.map((src, idx) => (
                <div className="source-item" key={`${src.chunk_id}-${idx}`}>
                  <div className="source-meta">
                    {src.evidence_id && (
                      <span className="badge mono">[{src.evidence_id}]</span>
                    )}
                    <span>{src.filename || src.document_id}</span>
                    <span>Page: {src.page_number ?? 'N/A'}</span>
                    <span className="mono">Chunk: {src.chunk_id}</span>
                    {src.score !== null && src.score !== undefined && (
                      <span className="mono">
                        Score: {Number(src.score).toFixed(3)}
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: '0.9rem' }}>{src.passage}</div>
                </div>
              ))
            )}
          </div>

          {result.debug && (
            <div className="card">
              <h2>Debug Details</h2>
              <pre className="debug-pre">
                {JSON.stringify(result.debug, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
