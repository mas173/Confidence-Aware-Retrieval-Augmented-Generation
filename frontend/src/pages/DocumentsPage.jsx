import { useEffect, useRef, useState } from 'react'
import {
  deleteDocument,
  extractErrorMessage,
  indexDocuments,
  listDocuments,
  uploadDocument,
} from '../services/api'

export default function DocumentsPage() {
  const [documents, setDocuments] = useState([])
  const [selectedFile, setSelectedFile] = useState(null)
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [indexing, setIndexing] = useState(false)
  const [deletingId, setDeletingId] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const fileInputRef = useRef(null)

  async function refresh() {
    setLoading(true)
    try {
      const data = await listDocuments()
      setDocuments(data)
    } catch (err) {
      setError(extractErrorMessage(err, 'Failed to load documents.'))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    listDocuments()
      .then((data) => {
        if (active) setDocuments(data)
      })
      .catch((err) => {
        if (active) {
          setError(extractErrorMessage(err, 'Failed to load documents.'))
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  async function handleUpload(e) {
    e.preventDefault()
    if (!selectedFile) {
      setError('Please select a PDF or TXT file first.')
      return
    }
    setError('')
    setNotice('')
    setUploading(true)
    try {
      const result = await uploadDocument(selectedFile)
      setNotice(
        `Uploaded "${result.original_filename}" (${result.total_chunks} chunks, status: ${result.status}).`,
      )
      setSelectedFile(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
      await refresh()
    } catch (err) {
      setError(extractErrorMessage(err, 'Document upload failed.'))
    } finally {
      setUploading(false)
    }
  }

  async function handleIndexAll() {
    setError('')
    setNotice('')
    setIndexing(true)
    try {
      const result = await indexDocuments()
      setNotice(
        `Indexed ${result.indexed_documents.length} document(s): ${result.num_vectors} vectors (dim ${result.dimension}).`,
      )
      await refresh()
    } catch (err) {
      setError(extractErrorMessage(err, 'Indexing failed.'))
    } finally {
      setIndexing(false)
    }
  }

  async function handleDelete(doc) {
    setError('')
    setNotice('')
    setDeletingId(doc.document_id)
    try {
      const result = await deleteDocument(doc.document_id)
      setNotice(
        `Deleted "${doc.filename}" (removed ${result.removed_vectors} vector(s) from index).`,
      )
      await refresh()
    } catch (err) {
      setError(extractErrorMessage(err, 'Failed to delete document.'))
    } finally {
      setDeletingId('')
    }
  }

  return (
    <div>
      <div className="page-header">
        <h1>Document Management</h1>
        <p>
          Upload PDF or TXT files, monitor processing warnings, build the FAISS
          index, or delete documents.
        </p>
      </div>

      {error && <div className="alert alert-error">{error}</div>}
      {notice && <div className="alert alert-ok">{notice}</div>}

      <div className="card">
        <h2>Upload Document</h2>
        <form onSubmit={handleUpload} className="form-row">
          <div className="field">
            <label htmlFor="doc-upload">PDF or TXT File</label>
            <input
              ref={fileInputRef}
              id="doc-upload"
              type="file"
              accept=".pdf,.txt,application/pdf,text/plain"
              onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
              disabled={uploading}
            />
          </div>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={uploading || !selectedFile}
          >
            {uploading ? 'Uploading...' : 'Upload'}
          </button>
          <button
            type="button"
            className="btn"
            onClick={handleIndexAll}
            disabled={indexing || documents.length === 0}
          >
            {indexing ? 'Indexing...' : 'Build / Rebuild Index'}
          </button>
        </form>
      </div>

      <div className="card">
        <h2>Uploaded Documents ({documents.length})</h2>
        {loading ? (
          <p className="muted">Loading documents...</p>
        ) : documents.length === 0 ? (
          <p className="muted">
            No documents uploaded yet. Upload a PDF or TXT file above to get
            started.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Type</th>
                  <th>Pages</th>
                  <th>Chunks</th>
                  <th>Status</th>
                  <th>Index</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.document_id}>
                    <td>
                      <div>{doc.filename}</div>
                      <div className="mono muted">{doc.document_id}</div>
                      {doc.warnings?.length > 0 && (
                        <div className="muted" style={{ color: '#7a4f06' }}>
                          {doc.warnings.join(' ')}
                        </div>
                      )}
                    </td>
                    <td className="mono">{doc.file_type}</td>
                    <td className="mono">{doc.total_pages ?? '—'}</td>
                    <td className="mono">
                      {doc.total_chunks}
                      {doc.duplicate_chunks > 0
                        ? ` (${doc.duplicate_chunks} dup)`
                        : ''}
                    </td>
                    <td>
                      <span
                        className={
                          doc.status === 'processed'
                            ? 'badge badge-ok'
                            : 'badge badge-warn'
                        }
                      >
                        {doc.status}
                      </span>
                    </td>
                    <td>
                      <span
                        className={doc.is_indexed ? 'badge badge-ok' : 'badge'}
                      >
                        {doc.is_indexed ? 'Indexed' : 'Not Indexed'}
                      </span>
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-danger"
                        disabled={deletingId === doc.document_id}
                        onClick={() => handleDelete(doc)}
                      >
                        {deletingId === doc.document_id
                          ? 'Deleting...'
                          : 'Delete'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
