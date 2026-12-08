import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, type Claim, type DocumentChunk, type IndexedDocument } from './api'

type Page = 'overview'|'claims'|'claim'|'risk'|'network'|'investigation'|'documents'|'analytics'
const COLORS = ['#0f766e','#d97706','#dc2626','#2563eb','#7c3aed']

export default function App() {
  const [page, setPage] = useState<Page>('overview')
  const [claims, setClaims] = useState<Claim[]>([])
  const [selected, setSelected] = useState<string>('')
  const [detail, setDetail] = useState<any>(null)
  const [overview, setOverview] = useState<any>(null)
  const [monthly, setMonthly] = useState<any[]>([])
  const [statusData, setStatusData] = useState<any[]>([])
  const [amounts, setAmounts] = useState<any[]>([])
  const [network, setNetwork] = useState<any>(null)
  const [mlMeta, setMlMeta] = useState<any>(null)
  const [msg, setMsg] = useState<string>('Loading...')
  const [err, setErr] = useState<string>('')
  const [question, setQuestion] = useState('Why was this claim flagged as high risk?')
  const [answer, setAnswer] = useState<any>(null)
  const [busy, setBusy] = useState('')
  const [documents, setDocuments] = useState<IndexedDocument[]>([])
  const [docStatus, setDocStatus] = useState<any>(null)
  const [selectedDoc, setSelectedDoc] = useState<IndexedDocument | null>(null)
  const [docChunks, setDocChunks] = useState<DocumentChunk[]>([])
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadedBy, setUploadedBy] = useState('dashboard')
  const [uploadMsg, setUploadMsg] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  async function refreshAll(selectId?: string) {
    setErr('')
    try {
      const [c, o, m, s, a, n, ml] = await Promise.all([
        api.claims(200), api.overview(), api.monthly(), api.status(), api.amounts(), api.network(), api.mlStatus()
      ])
      setClaims(c.items || [])
      setOverview(o); setMonthly(m.items||[]); setStatusData(s.items||[]); setAmounts(a.items||[]); setNetwork(n); setMlMeta(ml)
      const id = selectId || selected || c.items?.[0]?.claim_number || ''
      setSelected(id)
      if (id) {
        const d = await api.claim(id)
        setDetail(d)
      }
      setMsg('Connected to FastAPI.')
    } catch (e:any) {
      setErr(e.message || String(e))
      setMsg('Backend not reachable. Start FastAPI on port 8001.')
    }
  }

  useEffect(() => { refreshAll() }, [])
  useEffect(() => { if (page === 'documents' && documents.length === 0) loadDocuments() }, [page])

  async function runEtl() {
    setBusy('Running ETL...'); setErr('')
    try { const r = await api.runSampleEtl(); setMsg(`ETL done: loaded=${r.rows_loaded}, skipped=${r.rows_skipped_existing}, invalid=${r.rows_invalid}`); await refreshAll() }
    catch(e:any){ setErr(e.message) } finally { setBusy('') }
  }
  async function train() {
    setBusy('Training model...'); setErr('')
    try { const r = await api.trainModel(); setMsg(`Model trained: ${r.selected_model} (synthetic labels).`); await refreshAll() }
    catch(e:any){ setErr(e.message) } finally { setBusy('') }
  }
  async function predict() {
    if (!selected) return
    setBusy('Scoring claim...'); setErr('')
    try { const r = await api.predictRisk(selected); setAnswer((a:any)=>a); setMsg(`Risk scored for ${selected}: ${r.risk_band} (${r.risk_score})`); await refreshAll(selected) }
    catch(e:any){ setErr(e.message) } finally { setBusy('') }
  }
  async function ask() {
    if (!selected) return
    setBusy('Investigating...'); setErr('')
    try { const r = await api.investigate(selected, question); setAnswer(r); }
    catch(e:any){ setErr(e.message) } finally { setBusy('') }
  }
  async function openClaim(id:string) {
    setSelected(id); setPage('claim')
    try { const d = await api.claim(id); setDetail(d) } catch(e:any){ setErr(e.message) }
  }

  async function openDocument(id: string) {
    try {
      const [doc, chunks] = await Promise.all([api.document(id), api.documentChunks(id)])
      setSelectedDoc(doc)
      setDocChunks(chunks.items || [])
    } catch (e:any) { setErr(e.message || String(e)) }
  }

  async function loadDocuments(selectId?: string) {
    setBusy('Loading documents...'); setErr('')
    try {
      const [list, status] = await Promise.all([api.documents(), api.documentStatus()])
      const items = list.items || []
      setDocuments(items); setDocStatus(status)
      const id = selectId || selectedDoc?.id || items[0]?.id
      if (id) { await openDocument(id) } else { setSelectedDoc(null); setDocChunks([]) }
    } catch (e:any) { setErr(e.message || String(e)) }
    finally { setBusy('') }
  }

  async function refreshDocuments() {
    await loadDocuments(selectedDoc?.id)
  }

  async function uploadPdf() {
    if (!uploadFile) return
    setBusy('Uploading and indexing PDF...'); setErr(''); setUploadMsg('')
    try {
      const result = await api.uploadDocument(uploadFile, uploadedBy)
      setUploadMsg(result.duplicate
        ? `${result.document.file_name} is already indexed; loaded the existing record.`
        : `Indexed ${result.document.file_name} (${result.chunks_created} chunks).`)
      setUploadFile(null)
      if (fileInputRef.current) fileInputRef.current.value = ''
      await loadDocuments(result.document.id)
    } catch (e:any) { setErr(e.message || String(e)) }
    finally { setBusy('') }
  }

  const riskPie = useMemo(() => {
    const dist = overview?.risk_distribution || {}
    return ['low','medium','high'].map(k => ({name:k, value: Number(dist[k]||0)}))
  }, [overview])

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">CN</div>
          <div><h1>ClaimNexus AI</h1><p>Claims Intelligence MVP</p></div>
        </div>
        <nav>
          {([
            ['overview','Overview'],['claims','Claims'],['claim','Claim Details'],['risk','Risk Analysis'],
            ['network','Claim Network'],['documents','Documents'],['investigation','AI Investigation'],['analytics','Analytics']
          ] as [Page,string][]).map(([k,label]) => (
            <button key={k} className={page===k?'nav active':'nav'} onClick={()=>setPage(k)}>{label}</button>
          ))}
        </nav>
        <div className="side-note">
          <strong>Safety</strong>
          <p>Risk scores are decision support only (synthetic training labels). No claim is auto-rejected.</p>
        </div>
      </aside>
      <main className="main">
        <header className="topbar">
          <div>
            <h2>{({overview:'Overview',claims:'Claims',claim:'Claim Details',risk:'Risk Analysis',network:'Claim Network',documents:'Policy Documents',investigation:'AI Investigation',analytics:'Analytics'} as any)[page]}</h2>
            <p className="muted">{msg}</p>
          </div>
          <div className="actions">
            <button onClick={runEtl} disabled={!!busy}>Run Sample ETL</button>
            <button onClick={train} disabled={!!busy}>Train Model</button>
            <button className="primary" onClick={()=>refreshAll()} disabled={!!busy}>Refresh</button>
          </div>
        </header>
        {busy && <div className="banner info">{busy}</div>}
        {err && <div className="banner error">{err}</div>}

        {page==='overview' && (
          <>
            <div className="cards">
              <Card title="Total Claims" value={overview?.total_claims ?? 0} sub="Warehouse fact_claim rows" />
              <Card title="Total Amount" value={`$${Number(overview?.total_amount||0).toLocaleString()}`} sub="Sum of claim amounts" />
              <Card title="Avg Amount" value={`$${Number(overview?.avg_amount||0).toFixed(0)}`} sub="Average claim amount" />
              <Card title="Model" value={overview?.model_trained ? 'Trained' : 'Not trained'} sub={mlMeta?.meta?.selected_model || 'Train after ETL'} />
            </div>
            <div className="grid2">
              <Panel title="Risk Distribution" subtitle="Based on model scores (synthetic proxy labels)">
                <ResponsiveContainer width="100%" height={280}>
                  <PieChart><Pie data={riskPie} dataKey="value" nameKey="name" outerRadius={100} label>
                    {riskPie.map((_,i)=><Cell key={i} fill={COLORS[i%COLORS.length]} />)}
                  </Pie><Tooltip /><Legend /></PieChart>
                </ResponsiveContainer>
              </Panel>
              <Panel title="Claims by Status" subtitle="From analytics_claim_status view">
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={statusData}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="status" /><YAxis /><Tooltip />
                    <Bar dataKey="claim_count" fill="#0f766e" radius={[6,6,0,0]} /></BarChart>
                </ResponsiveContainer>
              </Panel>
            </div>
          </>
        )}

        {page==='claims' && (
          <Panel title="Claims Table" subtitle="Live data from FastAPI /api/claims (warehouse)">
            <div className="table-wrap">
              <table>
                <thead><tr><th>Claim</th><th>Type</th><th>Status</th><th>Amount</th><th>Vehicle</th><th>Shop</th><th>Risk</th><th></th></tr></thead>
                <tbody>
                  {claims.map(c => (
                    <tr key={c.claim_number} className={selected===c.claim_number?'selected':''} onClick={()=>openClaim(c.claim_number)}>
                      <td><strong>{c.claim_number}</strong><div className="muted small">{c.claim_id}</div></td>
                      <td>{c.claim_type}</td><td><span className={`pill ${c.status}`}>{c.status}</span></td>
                      <td>${Number(c.amount||0).toLocaleString()}</td>
                      <td>{c.vehicle_id || '-'}</td><td>{c.repair_shop || '-'}</td>
                      <td>{c.risk ? <span className={`pill risk-${c.risk.risk_band}`}>{c.risk.risk_band} {Number(c.risk.risk_score).toFixed(2)}</span> : <span className="muted">not scored</span>}</td>
                      <td><button className="link" onClick={(e)=>{e.stopPropagation(); openClaim(c.claim_number)}}>Open</button></td>
                    </tr>
                  ))}
                  {claims.length===0 && <tr><td colSpan={8} className="muted">No claims loaded. Click "Run Sample ETL".</td></tr>}
                </tbody>
              </table>
            </div>
          </Panel>
        )}

        {page==='claim' && (
          <div className="grid2">
            <Panel title="Claim Details" subtitle={selected ? `Claim ${selected}` : 'Select a claim'}>
              {!detail?.claim && <p className="muted">Select a claim from the Claims table.</p>}
              {detail?.claim && (
                <div className="detail">
                  {Object.entries(detail.claim).map(([k,v]) => (
                    <div className="kv" key={k}><span>{k}</span><strong>{String(v ?? '-')}</strong></div>
                  ))}
                </div>
              )}
            </Panel>
            <Panel title="Risk & Connected Entities" subtitle="Model score + graph links">
              <div style={{display:'flex', gap:8, marginBottom:12}}>
                <button onClick={predict} disabled={!selected||!!busy}>Predict Risk</button>
                <button onClick={()=>setPage('investigation')} disabled={!selected}>Ask AI Investigator</button>
              </div>
              {detail?.risk ? (
                <div className="risk-box">
                  <div className={`risk-score risk-${detail.risk.risk_band}`}>{detail.risk.risk_band?.toUpperCase()} ({Number(detail.risk.risk_score).toFixed(3)})</div>

                  <p className="muted small">Fraud prob: {Number(detail.risk.fraud_probability||0).toFixed(3)} | Anomaly: {Number(detail.risk.anomaly_score||0).toFixed(3)}</p>
                  <p className="muted small">Synthetic-proxy model score; not a confirmed fraud outcome.</p>
                  <ul>{(detail.risk.top_reasons||[]).map((r:string,i:number)=><li key={i}>{r}</li>)}</ul>
                </div>
              ) : <p className="muted">No risk score yet. Click "Predict Risk".</p>}
              <h4>Connected entities</h4>
              <ul>{(detail?.connected_entities||[]).map((e:any,i:number)=><li key={i}>{e.type}: <strong>{e.value}</strong> ({e.connected_claim_count} linked claims)</li>)}</ul>
              <h4>Suspicious patterns (review only)</h4>
              <ul>{(detail?.suspicious_patterns||[]).map((p:any,i:number)=><li key={i}>{p.type}: {p.entity} ({p.connected_claim_count} claims)</li>)}
              {(detail?.suspicious_patterns||[]).length===0 && <li className="muted">No repeated-entity pattern found.</li>}</ul>
            </Panel>
          </div>
        )}

        {page==='risk' && (
          <div className="grid2">
            <Panel title="Fraud Risk Analysis" subtitle="Scikit-learn classifier + Isolation Forest anomaly score">
              <p className="muted small">Labels used for training are <strong>synthetic proxies</strong> for demo only, not confirmed fraud outcomes. Scores support investigation; they do not auto-reject claims.</p>
              <div className="cards mini">
                <Card title="Selected Model" value={mlMeta?.meta?.selected_model || 'Not trained'} sub="Best by PR-AUC/F1" />
                <Card title="Train Rows" value={mlMeta?.meta?.train_rows ?? '-'} sub={`Test rows: ${mlMeta?.meta?.test_rows ?? '-'}`} />
              </div>
              <h4>Model comparison</h4>
              <div className="table-wrap"><table>
                <thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th></tr></thead>
                <tbody>
                  {Object.entries(mlMeta?.meta?.comparison || {}).map(([name,m]:any)=>(
                    <tr key={name}><td>{name}</td><td>{Number(m.precision).toFixed(3)}</td><td>{Number(m.recall).toFixed(3)}</td><td>{Number(m.f1).toFixed(3)}</td><td>{Number(m.pr_auc).toFixed(3)}</td></tr>
                  ))}
                  {!mlMeta?.meta?.comparison && <tr><td colSpan={5} className="muted">Train model to see metrics.</td></tr>}
                </tbody>
              </table></div>
            </Panel>
            <Panel title="Feature Importance" subtitle="Interpretable contributing features">
              <div className="table-wrap"><table>
                <thead><tr><th>Feature</th><th>Importance</th></tr></thead>
                <tbody>
                  {Object.entries(mlMeta?.meta?.feature_importance || {}).map(([k,v]:any)=>(
                    <tr key={k}><td>{k}</td><td><div className="bar-bg"><div className="bar-fill" style={{width:`${Math.min(100, Number(v)*200)}%`}}></div></div> {Number(v).toFixed(3)}</td></tr>
                  ))}
                </tbody>
              </table></div>
              <div style={{marginTop:12}}>
                <label className="muted small">Score a claim</label>
                <div style={{display:'flex', gap:8}}>
                  <select value={selected} onChange={e=>setSelected(e.target.value)}>
                    <option value="">Select claim</option>
                    {claims.map(c=><option key={c.claim_number} value={c.claim_number}>{c.claim_number}</option>)}
                  </select>
                  <button className="primary" onClick={predict} disabled={!selected||!!busy}>Predict</button>
                </div>
              </div>
            </Panel>
          </div>
        )}

        {page==='network' && (
          <div className="grid2">
            <Panel title="Suspicious Network Patterns" subtitle="NetworkX links: claimants, vehicles, repair shops (review indicators only)">
              <div className="table-wrap"><table>
                <thead><tr><th>Pattern</th><th>Entity</th><th>Connected Claims</th><th>Claims</th></tr></thead>
                <tbody>
                  {(network?.suspicious_patterns||[]).map((p:any,i:number)=>(
                    <tr key={i}><td><span className="pill investigate">{p.type}</span></td><td>{p.entity}</td><td>{p.connected_claim_count}</td><td className="small">{(p.connected_claims||[]).join(', ')}</td></tr>
                  ))}
                  {(network?.suspicious_patterns||[]).length===0 && <tr><td colSpan={4} className="muted">No repeated-entity patterns found. Run ETL first.</td></tr>}
                </tbody>
              </table></div>
            </Panel>
            <Panel title="Network Graph (simple view)" subtitle={`Nodes: ${network?.total_nodes||0}, Edges: ${network?.total_edges||0}`}>
              <NetworkViz patterns={network?.suspicious_patterns||[]} />
              <p className="muted small">Edges represent shared claimant/vehicle/shop/policy entities. This is an investigation aid, not proof of fraud.</p>
            </Panel>
          </div>
        )}

        {page==='documents' && (
          <div className="grid2">
            <Panel title="Policy Documents" subtitle="Upload insurance PDFs and monitor indexing status">
              <div className="upload-row">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={e=>{ setUploadFile(e.target.files?.[0] || null); setUploadMsg('') }}
                />
                <input
                  value={uploadedBy}
                  onChange={e=>setUploadedBy(e.target.value)}
                  placeholder="Uploaded by"
                  aria-label="Uploaded by"
                />
                <button className="primary" onClick={uploadPdf} disabled={!uploadFile||!!busy}>Upload & Index</button>
              </div>
              {uploadFile && <p className="muted small">Selected: {uploadFile.name} ({formatBytes(uploadFile.size)})</p>}
              {uploadMsg && <div className="banner info">{uploadMsg}</div>}

              {docStatus && (
                <div className="doc-stats">
                  <div><span>Documents</span><strong>{docStatus.documents ?? 0}</strong></div>
                  <div><span>Chunks</span><strong>{docStatus.chunks ?? 0}</strong></div>
                  <div><span>Embedding</span><strong>{docStatus.embedding_model || '-'}</strong></div>
                  <div><span>FAISS vectors</span><strong>{docStatus.vector_index?.count ?? 0}</strong></div>
                </div>
              )}

              <div className="list-head">
                <h4>Uploaded documents</h4>
                <button onClick={refreshDocuments} disabled={!!busy}>Refresh</button>
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>File</th><th>Status</th><th>Pages</th><th>Chunks</th><th>Size</th></tr></thead>
                  <tbody>
                    {documents.map(d => (
                      <tr key={d.id} className={selectedDoc?.id===d.id?'selected':''} onClick={()=>openDocument(d.id)}>
                        <td>
                          <strong>{d.file_name}</strong>
                          <div className="muted small">{d.uploaded_by || 'api'}{d.created_at ? ` · ${new Date(d.created_at).toLocaleString()}` : ''}</div>
                          {d.error && <div className="error-text small">{d.error}</div>}
                        </td>
                        <td><span className={`pill ${d.status}`}>{d.status}</span></td>
                        <td>{d.num_pages}</td>
                        <td>{d.chunk_count}</td>
                        <td>{formatBytes(d.file_size)}</td>
                      </tr>
                    ))}
                    {documents.length===0 && <tr><td colSpan={5} className="muted">No documents yet. Upload a PDF to get started.</td></tr>}
                  </tbody>
                </table>
              </div>
            </Panel>

            <Panel title="Document Details" subtitle={selectedDoc ? selectedDoc.file_name : 'Select a document'}>
              {!selectedDoc && <p className="muted">Select a document to inspect its extracted text chunks.</p>}
              {selectedDoc && (
                <>
                  <div className="detail">
                    <div className="kv"><span>Status</span><strong><span className={`pill ${selectedDoc.status}`}>{selectedDoc.status}</span></strong></div>
                    <div className="kv"><span>Pages</span><strong>{selectedDoc.num_pages}</strong></div>
                    <div className="kv"><span>Chunks</span><strong>{selectedDoc.chunk_count}</strong></div>
                    <div className="kv"><span>Embedding</span><strong>{selectedDoc.embedding_model || '-'}</strong></div>
                    <div className="kv"><span>Title</span><strong>{selectedDoc.title || '-'}</strong></div>
                    <div className="kv"><span>SHA-256</span><strong className="mono">{selectedDoc.sha256 ? `${selectedDoc.sha256.slice(0,16)}…` : '-'}</strong></div>
                  </div>
                  {selectedDoc.error && <div className="banner error">{selectedDoc.error}</div>}
                  <div className="list-head"><h4>Extracted chunks ({docChunks.length})</h4></div>
                  <div className="chunk-list">
                    {docChunks.map(c => (
                      <div className="chunk" key={c.id}>
                        <div className="chunk-head">
                          <span className="pill">page {c.page_number}</span>
                          <span className="muted small">chunk {c.chunk_index}</span>
                          <span className="muted small">chars {c.char_start}-{c.char_end}</span>
                        </div>
                        <p>{c.text}</p>
                      </div>
                    ))}
                    {docChunks.length===0 && <p className="muted">No chunks available for this document.</p>}
                  </div>
                </>
              )}
            </Panel>
          </div>
        )}

        {page==='investigation' && (
          <div className="grid2">
            <Panel title="AI Investigation Assistant" subtitle="Evidence-grounded answers with source references (Gemini/OpenAI used when configured; local evidence mode otherwise)">
              <label className="muted small">Claim</label>
              <select value={selected} onChange={e=>{setSelected(e.target.value); refreshAll(e.target.value)}}>
                <option value="">Select claim</option>
                {claims.map(c=><option key={c.claim_number} value={c.claim_number}>{c.claim_number} ({c.status})</option>)}
              </select>
              <label className="muted small" style={{marginTop:10, display:'block'}}>Question</label>
              <textarea value={question} onChange={e=>setQuestion(e.target.value)} rows={4} />
              <div style={{display:'flex', gap:8, marginTop:10}}>
                <button className="primary" onClick={ask} disabled={!selected||!!busy}>Ask Investigator</button>
                <button onClick={()=>setQuestion('List related claims and explain the network connections.')}>Related claims</button>
                <button onClick={()=>setQuestion('What evidence supports or does not support this claim?')}>Evidence check</button>
                <button onClick={()=>setQuestion('What does the policy say about coverage for this claim?')}>Policy coverage</button>
              </div>
              {answer && (
                <div className="answer">
                  <div className="muted small">Mode: {answer.mode}{answer.citations?.length ? ` · ${answer.citations.length} sources` : ''}</div>
                  <p>{answer.answer}</p>
                  {(answer.citations?.length || 0) > 0 && (
                    <div className="citations">
                      <div className="muted small">Citations used</div>
                      <ol>
                        {answer.citations.map((c:any) => (
                          <li key={c.index}>
                            <strong>{c.citation || c.source_id}</strong>
                            {c.score != null && <span className="muted small"> · score {Number(c.score).toFixed(3)}</span>}
                          </li>
                        ))}
                      </ol>
                    </div>
                  )}
                </div>
              )}
            </Panel>
            <Panel title="Evidence & Sources" subtitle="Retrieved records used for the answer">
              {(answer?.evidence||detail && []).length===0 && <p className="muted">Ask a question to see evidence.</p>}
              {(answer?.evidence||[]).map((e:any,i:number)=>(
                <div key={i} className="evidence">
                  <div className="evidence-head">
                    <span className="pill">{e.source_type}</span>
                    <strong>{e.source_id}</strong>
                    {e.page_number != null && <span className="muted small">p.{e.page_number}</span>}
                    {e.chunk_index != null && <span className="muted small">chunk {e.chunk_index}</span>}
                    {e.score != null && <span className="muted small">score {Number(e.score).toFixed(3)}</span>}
                  </div>
                  {e.document_title && <div className="muted small">{e.document_title}</div>}
                  <p>{e.snippet}</p>
                </div>
              ))}
              {!answer && detail?.claim && <div className="evidence"><div className="evidence-head"><span className="pill">warehouse.fact_claim</span><strong>{detail.claim.claim_number}</strong></div><p>{detail.claim.description}</p></div>}
            </Panel>
          </div>
        )}

        {page==='analytics' && (
          <>
            <div className="grid2">
              <Panel title="Monthly Claims" subtitle="SQL view: analytics_monthly_claims">
                <ResponsiveContainer width="100%" height={280}>
                  <LineChart data={monthly}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="month" /><YAxis /><Tooltip /><Legend />
                    <Line type="monotone" dataKey="claim_count" stroke="#0f766e" /><Line type="monotone" dataKey="total_amount" stroke="#d97706" /></LineChart>
                </ResponsiveContainer>
              </Panel>
              <Panel title="Claim Amounts by Type" subtitle="SQL view: analytics_claim_amounts">
                <ResponsiveContainer width="100%" height={280}>
                  <BarChart data={amounts}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="claim_type" /><YAxis /><Tooltip /><Legend />
                    <Bar dataKey="avg_amount" fill="#2563eb" radius={[6,6,0,0]} /><Bar dataKey="max_amount" fill="#dc2626" radius={[6,6,0,0]} /></BarChart>
                </ResponsiveContainer>
              </Panel>
            </div>
            <Panel title="Status Breakdown" subtitle="SQL view: analytics_claim_status">
              <div className="table-wrap"><table>
                <thead><tr><th>Status</th><th>Count</th><th>Total Amount</th></tr></thead>
                <tbody>{statusData.map((r:any,i:number)=>(<tr key={i}><td>{r.status}</td><td>{r.claim_count}</td><td>${Number(r.total_amount||0).toLocaleString()}</td></tr>))}</tbody>
              </table></div>
            </Panel>
          </>
        )}
      </main>
    </div>
  )
}

function formatBytes(bytes?: number) {
  if (!bytes) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function Card({title,value,sub}:{title:string;value:any;sub:string}) {
  return <div className="card"><div className="card-title">{title}</div><div className="card-value">{value}</div><div className="muted small">{sub}</div></div>
}
function Panel({title,subtitle,children}:{title:string;subtitle:string;children:any}) {
  return <section className="panel"><div className="panel-head"><div><h3>{title}</h3><p className="muted small">{subtitle}</p></div></div>{children}</section>
}
function NetworkViz({patterns}:{patterns:any[]}) {
  const nodes: any[] = []
  const links: any[] = []
  const seen = new Set<string>()
  patterns.slice(0,8).forEach((p, idx) => {
    const center = { id:`e:${p.entity}`, label:String(p.entity), type:p.type, x: 120 + (idx%4)*180, y: 80 + Math.floor(idx/4)*160 }
    if(!seen.has(center.id)){ nodes.push(center); seen.add(center.id) }
    ;(p.connected_claims||[]).slice(0,4).forEach((c:string, j:number) => {
      const id = `c:${c}`
      const x = center.x + Math.cos((j/4)*Math.PI*2)*70
      const y = center.y + Math.sin((j/4)*Math.PI*2)*55
      if(!seen.has(id)){ nodes.push({id,label:c,type:'claim',x,y}); seen.add(id) }
      links.push({x1:center.x,y1:center.y,x2:x,y2:y})
    })
  })
  if (nodes.length===0) return <p className="muted">No network patterns to draw yet.</p>
  return (
    <svg viewBox="0 0 760 320" className="network-svg">
      {links.map((l,i)=><line key={i} x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2} stroke="#94a3b8" strokeWidth="2" />)}
      {nodes.map((n)=> (
        <g key={n.id}>
          <circle cx={n.x} cy={n.y} r={n.type==='claim'?18:24} fill={n.type==='claim'?'#2563eb':'#d97706'} opacity="0.9" />
          <text x={n.x} y={n.y+4} textAnchor="middle" fontSize="9" fill="white">{String(n.label).slice(0,10)}</text>
        </g>
      ))}
    </svg>
  )
}

