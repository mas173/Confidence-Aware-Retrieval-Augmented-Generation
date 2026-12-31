const COMPONENT_LABELS = [
  ['semantic_similarity', 'Semantic Similarity (S)'],
  ['relevance', 'Evidence Relevance (R)'],
  ['agreement', 'Evidence Agreement (A)'],
  ['coverage', 'Evidence Coverage (C)'],
  ['consistency', 'Retrieval Consistency (Q)'],
]

// Neutral display bands for inspection only; cut-offs must be validated per dataset.
function getConfidenceLabel(confidence, abstained) {
  if (abstained || confidence?.status === 'insufficient') {
    return 'Insufficient Evidence'
  }
  const score = Number(confidence?.overall ?? 0)
  if (score >= 0.75) return 'High'
  if (score >= 0.5) return 'Medium'
  return 'Low'
}

export default function ConfidencePanel({ confidence, abstained }) {
  if (!confidence) return null

  const label = getConfidenceLabel(confidence, abstained)
  const overall = Number(confidence.overall ?? 0)

  return (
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
        <h2 style={{ margin: 0 }}>Evidence Confidence</h2>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <span className="badge">{label}</span>
          <span className="mono">{overall.toFixed(3)}</span>
        </div>
      </div>

      {confidence.has_contradiction && (
        <div className="alert alert-warn">
          Conflict detected among independent retrieved passages.
        </div>
      )}

      {COMPONENT_LABELS.map(([key, title]) => {
        const val = Number(confidence[key] ?? 0)
        const pct = Math.max(0, Math.min(100, val * 100))
        return (
          <div className="bar-row" key={key}>
            <span>{title}</span>
            <div className="bar-track" aria-hidden="true">
              <div className="bar-fill" style={{ width: `${pct}%` }} />
            </div>
            <span className="mono" style={{ textAlign: 'right' }}>
              {val.toFixed(2)}
            </span>
          </div>
        )
      })}

      {Array.isArray(confidence.reasons) && confidence.reasons.length > 0 && (
        <ul className="muted" style={{ margin: '0.75rem 0 0', paddingLeft: '1.2rem' }}>
          {confidence.reasons.map((reason, idx) => (
            <li key={idx}>{reason}</li>
          ))}
        </ul>
      )}

      <p className="muted" style={{ marginTop: '0.75rem', fontSize: '0.78rem' }}>
        Note: This numeric score is a composite evidence indicator — not a
        guaranteed probability of correctness unless calibrated on validation
        data.
      </p>
    </div>
  )
}
