import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { checkHealth } from '../services/api'

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', end: true },
  { to: '/documents', label: 'Documents' },
  { to: '/query', label: 'Ask Questions' },
  { to: '/research', label: 'Research Dashboard' },
]

export default function Layout() {
  const [health, setHealth] = useState('checking')

  useEffect(() => {
    let active = true
    checkHealth()
      .then(() => {
        if (active) setHealth('online')
      })
      .catch(() => {
        if (active) setHealth('offline')
      })
    return () => {
      active = false
    }
  }, [])

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-title">Confidence-Aware RAG</span>
          <span className="brand-sub">Research Prototype</span>
        </div>

        <nav className="nav-list" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                isActive ? 'nav-link active' : 'nav-link'
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span className={`status-dot ${health}`} />
          <span>
            API:{' '}
            {health === 'online'
              ? 'Connected'
              : health === 'offline'
                ? 'Offline'
                : 'Checking...'}
          </span>
        </div>
      </aside>

      <main className="main-content">
        <Outlet />
      </main>
    </div>
  )
}
