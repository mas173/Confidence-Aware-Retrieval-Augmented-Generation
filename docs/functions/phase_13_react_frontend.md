# Phase 13 — React Frontend & Integration (Beginner's Guide)

## What is Phase 13?

Phase 13 builds the **website** that lets students, researchers, and evaluators interact with our FastAPI backend visually — no `curl` commands needed!

Think of the frontend like a **car dashboard**:
- **`services/api.js`** is the wiring connecting buttons on the dashboard to the engine (FastAPI backend on port `8000`).
- **`components/Layout.jsx`** is the frame holding the sidebar navigation and live API status dot.
- **`components/ConfidencePanel.jsx`** shows the 5 confidence indicators neutrally (with a clear reminder that the score is *not* automatically a probability!).
- **`components/BarChart.jsx`** draws clean horizontal bar charts for research metrics.
- **`pages/*.jsx`** are the four screens required by the SRS: **Dashboard**, **Documents**, **Ask Questions**, and **Research Dashboard**.

---

## Pages & Navigation

| URL | Component | What you can do |
| --- | --- | --- |
| `/` | [DashboardPage.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/pages/DashboardPage.jsx) | Check live backend health, document/chunk/experiment counts, quick links, and recent activity tables. |
| `/documents` | [DocumentsPage.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/pages/DocumentsPage.jsx) | Upload PDF/TXT files, inspect warnings, build/rebuild the FAISS index, and delete documents (removing their vectors too). |
| `/query` | [QueryPage.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/pages/QueryPage.jsx) | Choose **E1 Traditional**, **E2 Fixed Threshold**, or **E3 Confidence-Aware**, adjust `top_k`/thresholds, view abstentions clearly, inspect all 5 confidence bars, verified sources, timings, and optional debug JSON. |
| `/research` | [ResearchPage.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/pages/ResearchPage.jsx) | Browse recorded experiment runs and inspect charts for Retrieval (`MRR`/`Recall`/`Precision`), Answer Quality (`EM`/`F1`), Reliability (`Abstention`/`Selective Risk`/`Support`), and Latency (`mean`/`p95`). |

---

## Key Frontend Modules

### 1. API Client: `frontend/src/services/api.js`
Source: [api.js](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/services/api.js)

Uses `axios` configured with `import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000/api'`:
- `extractErrorMessage(err, fallback)` — pulls FastAPI's clean `detail` string so users see friendly errors instead of raw crashes.
- `checkHealth`, `listDocuments`, `uploadDocument` (using `FormData`), `indexDocuments`, `deleteDocument`, `runQuery`, `listExperiments`, `getExperiment`, `runExperiment`.

### 2. Layout Shell: `frontend/src/components/Layout.jsx`
Source: [Layout.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/components/Layout.jsx)

Uses `react-router-dom`'s `NavLink` (automatically highlights the active page) and `<Outlet />` (renders whichever page matches the current URL). Checks `GET /api/health` on load to show a live green/red status dot.

### 3. Confidence Panel: `frontend/src/components/ConfidencePanel.jsx`
Source: [ConfidencePanel.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/components/ConfidencePanel.jsx)

- Displays a **neutral** label (`High`, `Medium`, `Low`, or `Insufficient Evidence`) alongside the exact numeric score (no misleading "90% guaranteed true!" green badge).
- Shows a conflict warning when `has_contradiction` is `true`, draws one progress bar for each indicator (`S`, `R`, `A`, `C`, `Q`), lists plain-English `reasons`, and prints the uncalibrated-score note.

### 4. Reusable Bar Chart: `frontend/src/components/BarChart.jsx`
Source: [BarChart.jsx](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/components/BarChart.jsx)

Lightweight CSS-based horizontal bar chart taking `title`, `items` (`[{ label, value }]`), `maxValue`, and `unit` (`""` or `"ms"`). Handles missing `null` values cleanly by showing `"—"`.

### 5. Styling Note (`frontend/src/index.css`)
Source: [index.css](file:///home/vicky-raj/Desktop/GEN-AI%20AND%20RAG/confidence-aware-rag/frontend/src/index.css)

Uses clean CSS variables (`:root`), responsive CSS Grid, and accessible high-contrast cards — zero extra Tailwind Vite plugin installation required so `npm run build` works offline out of the box!

---

## How to Run Full-Stack Locally

Terminal 1 (Backend):
```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 (Frontend):
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser!
