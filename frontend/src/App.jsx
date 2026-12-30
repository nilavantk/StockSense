import { useCallback, useEffect, useMemo, useState } from 'react'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Activity, ArrowDownToLine, ArrowUpRight, Check, ChevronDown, CircleHelp, FileSpreadsheet, Package, RefreshCw, Search, ShieldCheck, ShoppingCart, Sparkles, UploadCloud, X } from 'lucide-react'

const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const money = (n) => new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(Number(n || 0))
async function request(path, options) {
  const response = await fetch(`${API}${path}`, options)
  let data
  try { data = await response.json() } catch { data = {} }
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Request failed (${response.status})`)
  return data
}
function escapeCsv(value) { return `"${String(value ?? '').replaceAll('"', '""')}"` }
function exportOrders(rows) {
  const fields = ['StockCode', 'CurrentStock', 'LeadTimeWeeks', 'Forecast', 'SafetyStock', 'ReorderPoint', 'SuggestedQty', 'Decision']
  const content = [fields.join(','), ...rows.map(row => fields.map(key => escapeCsv(key === 'Decision' ? 'Approved' : row[key])).join(','))].join('\r\n')
  const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([content], { type: 'text/csv;charset=utf-8' })); link.download = 'stocksense-approved-orders.csv'; link.click(); URL.revokeObjectURL(link.href)
}
function Badge({ status }) { return <span className={`badge ${status.toLowerCase()}`}><i />{status}</span> }
function UploadCard({ title, endpoint, hint, onUploaded }) {
  const [file, setFile] = useState(null); const [busy, setBusy] = useState(false); const [error, setError] = useState(''); const [done, setDone] = useState('')
  async function submit(event) {
    event.preventDefault(); if (!file) return
    setBusy(true); setError(''); setDone('')
    const body = new FormData(); body.append('file', file)
    try { const result = await request(endpoint, { method: 'POST', body }); setDone(`${result.rows ?? result.products} rows loaded`); onUploaded() }
    catch (err) { setError(err.message) } finally { setBusy(false) }
  }
  return <form className="upload-card" onSubmit={submit}>
    <div className="upload-icon"><FileSpreadsheet size={19} /></div><div className="upload-copy"><strong>{title}</strong><span>{hint}</span></div>
    <label className="file-picker">{file ? file.name : 'Choose CSV'}<input type="file" accept=".csv,text/csv" onChange={e => { setFile(e.target.files?.[0] || null); setError(''); setDone('') }} /></label>
    <button className="btn upload-btn" disabled={!file || busy}>{busy ? 'Uploading…' : 'Upload'}</button>
    {error && <div className="upload-result error"><X size={14} />{error}</div>}{done && <div className="upload-result success"><Check size={14} />{done}</div>}
  </form>
}
function ChartTip({ active, payload, label }) { if (!active || !payload?.length) return null; return <div className="chart-tip"><span>{label}</span><b>{money(payload[0].value)}</b><small>units</small></div> }

export default function App() {
  const hour = new Date().getHours()
  const greeting = hour < 12 ? 'Good morning' : hour < 17 ? 'Good afternoon' : 'Good evening'
  const [salesReady, setSalesReady] = useState(false); const [stockReady, setStockReady] = useState(false)
  const [monthly, setMonthly] = useState([]); const [top, setTop] = useState([]); const [slow, setSlow] = useState([]); const [orders, setOrders] = useState([])
  const [boughtTogether, setBoughtTogether] = useState([])
  const [decisions, setDecisions] = useState({}); const [error, setError] = useState(''); const [loading, setLoading] = useState(false); const [query, setQuery] = useState(''); const [filter, setFilter] = useState('All statuses'); const [editing, setEditing] = useState(null)
  const refresh = useCallback(async () => {
    setError(''); setLoading(true)
    try {
      const [m, t, s] = await Promise.all(['/monthly-trend', '/top-products', '/slow-products'].map(path => request(path)))
      setMonthly(m); setTop(t); setSlow(s); setSalesReady(true)
      setBoughtTogether(await request('/bought-together').catch(() => []))
      try { const r = await request('/reorder'); setOrders(r); setStockReady(true) }
      catch { setOrders([]); setStockReady(false) }
    } catch (err) { setError(err.message) } finally { setLoading(false) }
  }, [])
  useEffect(() => { refresh() }, []) // Load existing server-side data when available.
  async function uploadDone(endpoint) {
    setError('');
    try {
      if (endpoint === '/upload') { const [m, t, s] = await Promise.all(['/monthly-trend', '/top-products', '/slow-products'].map(path => request(path))); setMonthly(m); setTop(t); setSlow(s); setSalesReady(true); if (stockReady) setOrders(await request('/reorder')) }
      else { setStockReady(true); if (salesReady) setOrders(await request('/reorder')) }
    } catch (err) { setError(err.message) }
  }
  const approved = useMemo(() => orders.filter(row => (decisions[row.StockCode]?.decision || 'pending') === 'approved'), [orders, decisions])
  const visible = useMemo(() => orders.filter(row => (filter === 'All statuses' || row.Status === filter) && String(row.StockCode).toLowerCase().includes(query.toLowerCase())), [orders, filter, query])
  function decide(code, decision) { setDecisions(prev => ({ ...prev, [code]: { ...prev[code], decision } })) }
  function saveQty(code) { const qty = Math.max(0, Number(editing.value) || 0); setDecisions(prev => ({ ...prev, [code]: { ...prev[code], qty } })); setEditing(null) }
  const reorderCount = orders.filter(row => row.Status === 'Reorder').length
  return <div className="app-shell">
    <aside className="sidebar"><a className="brand" href="#top"><span className="brand-mark"><Activity size={19}/></span><span>stock<span className="brand-light">sense</span><small>INVENTORY INTELLIGENCE</small></span></a>
      <div className="nav-label">WORKSPACE</div><a className="nav-item active" href="#overview"><span className="nav-square">◫</span>Overview</a><a className="nav-item" href="#inventory"><Package size={17}/>Inventory</a>
      <div className="side-bottom"><div className="health"><span className="health-dot"/><div><b>System operational</b><small>Connected to API</small></div></div><div className="side-user"><div className="avatar">S</div><div><b>StockSense</b><small>Workspace</small></div><ChevronDown size={15}/></div></div>
    </aside>
    <main id="top" className="main"><header className="topbar"><div className="crumb">Workspace <span>/</span> <b>Overview</b></div><div className="top-actions"><span className="live"><i/>LIVE DATA</span><button className="icon-btn" title="Refresh data" onClick={refresh}><RefreshCw size={16} className={loading ? 'spin' : ''}/></button><div className="avatar top-avatar">S</div></div></header>
      <div className="content"><section id="overview" className="welcome"><div><div className="eyebrow"><Sparkles size={13}/> INVENTORY OVERVIEW</div><h1>{greeting}, <em>let’s get in sync.</em></h1><p>Your inventory at a glance. Upload the latest data to get started.</p></div><button className="btn dark" onClick={() => document.getElementById('uploads').scrollIntoView({ behavior: 'smooth' })}><UploadCloud size={16}/> Upload data</button></section>
      {error && <div className="global-error"><X size={17}/><span><b>Could not load dashboard data</b>{error}</span><button onClick={() => setError('')} aria-label="Dismiss"><X size={16}/></button></div>}
      <section id="uploads" className="uploads"><UploadCard title="Sales data" endpoint="/upload" hint="sample.csv · Sales & demand history" onUploaded={() => uploadDone('/upload')}/><UploadCard title="Stock data" endpoint="/upload-stock" hint="stock.csv · Current inventory levels" onUploaded={() => uploadDone('/upload-stock')}/></section>
      <section className="metric-grid"><article className="metric-card"><div className="metric-heading">PRODUCTS IN HIGHLIGHTS <span className="metric-icon mint"><Package size={17}/></span></div><div className="metric-value">{salesReady ? money(top.length ? new Set([...top, ...slow].map(x => x.StockCode)).size : 0) : '—'}</div><div className="metric-foot"><span className="foot-muted">Top & lowest seller groups</span></div></article><article className="metric-card"><div className="metric-heading">REORDER NEEDED <span className="metric-icon amber"><ArrowUpRight size={17}/></span></div><div className="metric-value">{stockReady ? money(reorderCount) : '—'}</div><div className="metric-foot"><span className="foot-muted">Based on forecast & lead time</span></div></article><article className="metric-card"><div className="metric-heading">APPROVED ORDERS <span className="metric-icon blue"><ShieldCheck size={17}/></span></div><div className="metric-value">{money(approved.length)}</div><div className="metric-foot"><span className="foot-muted">Ready to export</span></div></article><article className="metric-card"><div className="metric-heading">UNITS TO ORDER <span className="metric-icon lilac"><Activity size={17}/></span></div><div className="metric-value">{money(approved.reduce((sum, row) => sum + (decisions[row.StockCode]?.qty ?? row.SuggestedQty), 0))}</div><div className="metric-foot"><span className="foot-muted">Across approved products</span></div></article></section>
      <section className="charts-grid"><article className="panel trend-panel"><div className="panel-head"><div><h2>Monthly quantity trend</h2><p>Sales volume across your uploaded history</p></div><span className="chart-pill"><i/>QUANTITY</span></div>{monthly.length ? <div className="chart-area"><ResponsiveContainer width="100%" height="100%"><AreaChart data={monthly} margin={{ top: 12, right: 8, bottom: 0, left: 4 }}><defs><linearGradient id="trendFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#629a7d" stopOpacity={.24}/><stop offset="100%" stopColor="#629a7d" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#edf0ec" vertical={false}/><XAxis dataKey="Month" tickLine={false} axisLine={false} tick={{ fill: '#89918c', fontSize: 11 }} tickMargin={12}/><YAxis width={58} tickMargin={8} tickLine={false} axisLine={false} tick={{ fill: '#89918c', fontSize: 11 }} tickFormatter={money}/><Tooltip content={<ChartTip/>}/><Area type="monotone" dataKey="Quantity" stroke="#4f8b6a" strokeWidth={2.5} fill="url(#trendFill)" activeDot={{ r: 4, fill: '#4f8b6a', stroke: '#fff', strokeWidth: 2 }}/></AreaChart></ResponsiveContainer></div> : <div className="empty-chart"><Activity size={22}/><b>No sales trend yet</b><span>Upload sales data to see monthly movement.</span></div>}</article>
        <article className="panel ranking-panel"><div className="panel-head"><div><h2>Top products</h2><p>Highest quantity sold</p></div><span className="rank-icon"><ArrowUpRight size={17}/></span></div>{top.length ? <div className="rank-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={top.slice(0, 6)} layout="vertical" margin={{ top: 2, right: 15, bottom: 2, left: 0 }}><CartesianGrid stroke="#edf0ec" horizontal={false}/><XAxis type="number" hide/><YAxis type="category" dataKey="StockCode" width={58} tickLine={false} axisLine={false} tick={{ fill: '#68746c', fontSize: 11 }}/><Tooltip content={<ChartTip/>}/><Bar dataKey="Quantity" radius={[0, 5, 5, 0]} barSize={13}>{top.slice(0,6).map((_,i)=><Cell key={i} fill={i===0?'#4f8b6a':'#9bc4aa'}/>)}</Bar></BarChart></ResponsiveContainer></div> : <div className="empty-chart compact"><Package size={20}/><span>Upload sales data to see top products.</span></div>}</article></section>
      <section className="panel slow-panel"><div className="panel-head"><div><h2>Lowest sellers</h2><p>Products with the lowest total quantity sold</p></div><span className="lowest-tag"><ArrowDownToLine size={14}/> LOWEST 10</span></div>{slow.length ? <div className="slow-list">{slow.slice(0,8).map((item,i)=><div className="slow-row" key={item.StockCode}><span className="slow-index">{String(i+1).padStart(2,'0')}</span><span className="slow-code">{item.StockCode}</span><span className="slow-desc" title={item.Description}>{item.Description}</span><span className="slow-track"><i style={{width:`${Math.max(5,Math.min(100,(Number(item.Quantity)/(Math.max(1,...slow.map(x=>Number(x.Quantity)))))*100))}%`}}/></span><b className="slow-qty">{money(item.Quantity)} <small>units</small></b></div>)}</div> : <div className="empty-inline">Lowest sellers appear once sales data is uploaded.</div>}</section>
      <section className="panel together-panel"><div className="panel-head"><div><h2>Frequently bought together</h2><p>Products that appear in the same invoice</p></div><span className="together-tag"><ShoppingCart size={14}/> TOP RULES</span></div>{boughtTogether.length ? <div className="rules-list">{[...boughtTogether].sort((a,b)=>Number(b.lift)-Number(a.lift)).slice(0,10).map((rule,index)=><article className="rule-card" key={`${rule.antecedent_products}-${rule.consequent_products}`}><span className="rule-index">{String(index+1).padStart(2,'0')}</span><div className="rule-copy"><span className="rule-intro">Customers who bought</span><b>{rule.antecedent_names}</b><span className="rule-intro">also bought</span><b>{rule.consequent_names}</b></div><div className="rule-stats"><span><b>{Number(rule.lift).toFixed(2)}×</b> lift</span><span>{(Number(rule.confidence)*100).toFixed(0)}% confidence</span><span>{(Number(rule.support)*100).toFixed(1)}% support</span></div></article>)}</div> : <div className="empty-inline">No product association rules are available yet. Run <code>python mine_rules.py</code> to mine the sales data.</div>}</section>
      <section id="inventory" className="panel orders-panel"><div className="orders-heading"><div><div className="eyebrow table-eyebrow">INVENTORY ACTIONS</div><h2>Reorder recommendations</h2><p>Review suggested quantities and choose what to do next.</p></div><button className="btn export" disabled={!approved.length} onClick={()=>exportOrders(approved)}><ArrowDownToLine size={16}/> Export approved <span className="export-count">{approved.length}</span></button></div><div className="table-toolbar"><div className="searchbox"><Search size={15}/><input value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search product code…"/></div><select value={filter} onChange={e=>setFilter(e.target.value)}><option>All statuses</option><option>Reorder</option><option>OK</option><option>Overstocked</option></select><span className="result-count">{visible.length} products</span></div><div className="table-wrap"><table><thead><tr><th>PRODUCT</th><th>ON HAND</th><th>WEEKLY FORECAST</th><th>REORDER POINT</th><th>STATUS</th><th>ORDER QTY</th><th className="action-col">ACTIONS</th></tr></thead><tbody>{visible.map(row=>{const d=decisions[row.StockCode]||{}; const qty=d.qty ?? row.SuggestedQty; return <tr key={row.StockCode}><td><b className="product-code">{row.StockCode}</b></td><td>{money(row.CurrentStock)} <span className="unit">units</span></td><td>{Number(row.Forecast).toFixed(1)} <span className="unit">units</span></td><td>{money(row.ReorderPoint)} <span className="unit">units</span></td><td><Badge status={row.Status}/></td><td>{editing?.code===row.StockCode?<div className="qty-edit"><input autoFocus type="number" min="0" value={editing.value} onChange={e=>setEditing({...editing,value:e.target.value})} onKeyDown={e=>e.key==='Enter'&&saveQty(row.StockCode)}/><button onClick={()=>saveQty(row.StockCode)}><Check size={13}/></button></div>:<><b>{money(qty)}</b> <span className="unit">units</span></>}{d.decision&&<span className={`decision ${d.decision}`}>{d.decision}</span>}</td><td>{row.Status==='Reorder'?<div className="row-actions">{d.decision==='approved'?<button className="action approved" onClick={()=>decide(row.StockCode,'pending')}><Check size={13}/> Approved</button>:<button className="action approve" onClick={()=>decide(row.StockCode,'approved')}><Check size={13}/> Approve</button>}<button className="action edit" onClick={()=>setEditing({code:row.StockCode,value:qty})}>Edit</button><button className="action reject" onClick={()=>decide(row.StockCode,d.decision==='rejected'?'pending':'rejected')}>{d.decision==='rejected'?'Undo':'Reject'}</button></div>:<span className="no-action">—</span>}</td></tr>})}</tbody></table>{!visible.length&&<div className="table-empty">{orders.length?'No products match your filters.':'Upload both sales and stock CSVs to generate recommendations.'}</div>}</div><div className="table-foot"><span><CircleHelp size={14}/> Forecasts use the latest 12 complete weeks.</span><span>Showing {visible.length} of {orders.length}</span></div></section>
      <footer>StockSense <span>·</span> Inventory decisions, made clearer. <a href={`${API}/docs`} target="_blank" rel="noreferrer">API documentation <ArrowUpRight size={12}/></a></footer></div></main></div>
}
