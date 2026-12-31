import { useEffect, useState } from 'react'
import BarChart from '../components/BarChart'
import {
  extractErrorMessage,
  getExperiment,
  listExperiments,
} from '../services/api'

export default function ResearchPage() {
  const [experiments, setExperiments] = useState([])
  const [selected, setSelected] = useState(null)
  const [loading, setLoading] = useState(true)
  const [detailLoading, setDetailLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    listExperiments()
      .then((data) => {
        if (!active) return
        setExperiments(data)
        if (data.length > 0) {
          return getExperiment(data[0].experiment_id).then((detail) => {
            if (active) setSelected(detail)
          })
        }
        return null
      })
      .catch((err) => {
        if (active) {
          setError(extractErrorMessage(err, 'Failed to load experiments.'))
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  async function handleSelect(experimentId) {
    setDetailLoading(true)
    setError('')
    try {
      const detail = await getExperiment(experimentId)
      setSelected(detail)
    } catch (err) {
      setError(extractErrorMessage(err, 'Failed to load experiment details.'))
    } finally {
      setDetailLoading(false)
    }
  }

  const metrics = selected?.metrics || {}
  const timings = selected?.timings || {}

  const retrievalItems = [
    { label: 'MRR', value: metrics.retrieval?.mrr },
    { label: 'Recall@1', value: metrics.retrieval?.recall_at_k?.['1'] },
    { label: 'Recall@3', value: metrics.retrieval?.recall_at_k?.['3'] },
    { label: 'Recall@5', value: metrics.retrieval?.recall_at_k?.['5'] },
    { label: 'Precision@5', value: metrics.retrieval?.precision_at_k?.['5'] },
  ]

  const qaItems = [
    {
      label: 'EM (All Answerable)',
      value: metrics.answer_quality?.exact_match_answerable_all,
    },
    {
      label: 'F1 (All Answerable)',
      value: metrics.answer_quality?.token_f1_answerable_all,
    },
    {
      label: 'EM (Answered)',
      value: metrics.answer_quality?.exact_match_answered,
    },
    {
      label: 'F1 (Answered)',
      value: metrics.answer_quality?.token_f1_answered,
    },
  ]

  const reliabilityItems = [
    {
      label: 'Abstention Rate',
      value: metrics.reliability?.abstention_rate,
    },
    {
      label: 'Selective Risk',
      value: metrics.reliability?.selective_risk,
    },
    {
      label: 'Answer Support Rate',
      value: metrics.reliability?.answer_support_rate,
    },
    {
      label: 'Citation Valid Rate',
      value: metrics.reliability?.citation_valid_rate,
    },
  ]

  const latencyItems = [
    { label: 'Retrieval (mean)', value: timings.retrieval_ms?.mean },
    { label: 'Generation (mean)', value: timings.generation_ms?.mean },
    { label: 'Total (mean)', value: timings.total_ms?.mean },
    { label: 'Total (p95)', value: timings.total_ms?.p95 },
  ]

  const maxLatency = Math.max(
    1,
    ...latencyItems.map((i) => Number(i.value || 0)),
  )

  return (
    <div>
      <div className="page-header">
        <h1>Research Dashboard</h1>
        <p>
          Inspect recorded experiment runs across retrieval, answer quality,
          reliability, and latency metrics.
        </p>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      <div className="card">
        <h2>Recorded Experiments ({experiments.length})</h2>
        {loading ? (
          <p className="muted">Loading experiments...</p>
        ) : experiments.length === 0 ? (
          <p className="muted">
            No experiments recorded yet. Run an evaluation via{' '}
            <span className="mono">POST /api/experiments/run</span> to populate
            these charts.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Strategy</th>
                  <th>Dataset / Split</th>
                  <th>Examples</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {experiments.map((exp) => (
                  <tr key={exp.experiment_id}>
                    <td>
                      <div>{exp.experiment_name}</div>
                      <div className="mono muted">{exp.experiment_id}</div>
                    </td>
                    <td className="mono">{exp.strategy}</td>
                    <td>
                      {exp.dataset} / {exp.split}
                    </td>
                    <td className="mono">{exp.num_examples}</td>
                    <td>
                      <span className="badge badge-ok">{exp.status}</span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className={
                          selected?.experiment_id === exp.experiment_id
                            ? 'btn btn-primary'
                            : 'btn'
                        }
                        onClick={() => handleSelect(exp.experiment_id)}
                        disabled={detailLoading}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selected && (
        <div>
          <div className="grid-2">
            <BarChart title="Retrieval Metrics" items={retrievalItems} />
            <BarChart title="Answer Quality" items={qaItems} />
            <BarChart title="Reliability Metrics" items={reliabilityItems} />
            <BarChart
              title="Latency (ms)"
              items={latencyItems}
              maxValue={maxLatency}
              unit="ms"
            />
          </div>

          <div className="card">
            <h2>Frozen Run Configuration</h2>
            <pre className="debug-pre">
              {JSON.stringify(selected.config, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}
