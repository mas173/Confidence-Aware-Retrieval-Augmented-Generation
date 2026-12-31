export default function BarChart({ title, items, maxValue = 1, unit = '' }) {
  const safeMax = maxValue > 0 ? maxValue : 1

  return (
    <div className="card">
      <h2>{title}</h2>
      {items.length === 0 ? (
        <p className="muted">No data available yet.</p>
      ) : (
        <div>
          {items.map((item) => {
            const numeric =
              item.value === null || item.value === undefined
                ? null
                : Number(item.value)
            const widthPct =
              numeric === null
                ? 0
                : Math.max(0, Math.min(100, (numeric / safeMax) * 100))
            return (
              <div className="bar-row" key={item.label}>
                <span title={item.label}>{item.label}</span>
                <div className="bar-track" aria-hidden="true">
                  <div className="bar-fill" style={{ width: `${widthPct}%` }} />
                </div>
                <span className="mono" style={{ textAlign: 'right' }}>
                  {numeric === null ? '—' : `${numeric.toFixed(2)}${unit}`}
                </span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
