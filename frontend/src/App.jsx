import React, { useState, useEffect, useRef, useCallback } from 'react'

const API_KEY = import.meta.env.VITE_API_KEY
const SEV = { Normal: 'safe', DoS: 'crit', Probe: 'warn', R2L: 'crit', U2R: 'crit' }
const COLORS = { Normal: '#3ECF8E', DoS: '#FF3B4E', Probe: '#F2A94A', R2L: '#B33951', U2R: '#7A1F2B' }
const STEPS = ['Acquisition', 'Prétraitement', 'Deep Learning (ONNX)', 'Classification', 'Alerte', 'Prévention (IPS)', 'Visualisation']

async function api(path, method = 'GET', body) {
  const r = await fetch(path, {
    method,
    headers: { 'Content-Type': 'application/json', ...(API_KEY ? { 'X-API-Key': API_KEY } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!r.ok) throw new Error(`${r.status}`)
  return r.json()
}

/** WebSocket avec reconnexion exponentielle. Les événements sont mis en tampon puis
 *  injectés dans React 4 fois/s : on peut recevoir des centaines de flux/s sans saturer le rendu. */
function useLiveStream() {
  const [status, setStatus] = useState('connecting')
  const [classes, setClasses] = useState([])
  const [metrics, setMetrics] = useState(null)
  const [stats, setStats] = useState(null)
  const [blocks, setBlocks] = useState([])
  const [events, setEvents] = useState([])
  const buffer = useRef([])

  useEffect(() => {
    let ws, retry = 0, timer, closed = false
    const connect = () => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      ws = new WebSocket(`${proto}://${location.host}/ws`)
      ws.onopen = () => { retry = 0; setStatus('live') }
      ws.onmessage = (m) => {
        const msg = JSON.parse(m.data)
        if (msg.type === 'hello') {
          setClasses(msg.classes); setMetrics(msg.metrics); setStats(msg.stats); setBlocks(msg.blocks)
          setEvents([...msg.recent].reverse())
        } else if (msg.type === 'events') {
          buffer.current.push(...msg.events)
          if (buffer.current.length > 500) buffer.current = buffer.current.slice(-500)
        } else if (msg.type === 'reset') {
          buffer.current = []; setEvents([])
        } else if (msg.type === 'stats') {
          setStats(msg.stats); setBlocks(msg.blocks)
        }
      }
      ws.onclose = () => {
        if (closed) return
        setStatus('reconnecting')
        timer = setTimeout(connect, Math.min(10000, 500 * 2 ** retry++))
      }
      ws.onerror = () => ws.close()
    }
    connect()
    const flush = setInterval(() => {
      if (!buffer.current.length) return
      const batch = buffer.current.reverse()
      buffer.current = []
      setEvents((prev) => [...batch, ...prev].slice(0, 120))
    }, 250)
    return () => { closed = true; clearTimeout(timer); clearInterval(flush); ws && ws.close() }
  }, [])

  return { status, classes, metrics, stats, blocks, events }
}

function Header({ status, stats }) {
  const [clock, setClock] = useState(new Date())
  useEffect(() => { const t = setInterval(() => setClock(new Date()), 1000); return () => clearInterval(t) }, [])
  const color = status === 'live' ? 'var(--safe)' : status === 'connecting' ? 'var(--warn)' : 'var(--crit)'
  const text = { live: 'Temps réel — WebSocket connecté', connecting: 'Connexion…', reconnecting: 'Backend injoignable — reconnexion…' }[status]
  return (
    <div className="topbar">
      <div className="brand">
        <img src="/logo.png" alt="" style={{ width: 38, height: 38, borderRadius: 9 }} />
        <h1>NIDS-AI <span className="sub">Détection d'intrusions par Deep Learning — NSL-KDD</span></h1>
      </div>
      <div className="top-right">
        <div className="mono">{clock.toLocaleTimeString('fr-FR', { hour12: false })}</div>
        <div className="status-pill"><div className="dot" style={{ background: color }} /><span>{text}</span>
          {stats && status === 'live' && <span className="dim mono">· {stats.clients} client(s)</span>}</div>
      </div>
    </div>
  )
}

function Controls({ stats }) {
  const [rate, setRate] = useState(20)
  useEffect(() => { if (stats) setRate(stats.rate_target) }, [stats?.rate_target])
  const timer = useRef()
  const onRate = (v) => {
    setRate(v); clearTimeout(timer.current)
    timer.current = setTimeout(() => api('/api/control', 'POST', { rate: v }).catch(() => {}), 200)
  }
  const paused = stats?.paused
  return (
    <div className="controls">
      <label>Débit de rejeu <input type="range" min="1" max="500" value={rate} onChange={(e) => onRate(+e.target.value)} />
        <span className="mono">{rate} flux/s</span></label>
      <button className="btn" onClick={() => api('/api/control', 'POST', { paused: !paused }).catch(() => {})}>
        {paused ? '▶ Reprendre' : '⏸ Pause'}</button>
      <span className="dim small mono">Source : {stats?.source_name || '—'}
        {stats && !stats.loop ? ` · ${stats.source_total} flux · ${(stats.progress * 100).toFixed(0)}%${stats.finished ? ' · terminé ✓' : ''}` : ''}</span>
      {stats && stats.source_name && !stats.source_name.includes('par défaut') &&
        <button className="btn" onClick={() => api('/api/source/reset', 'POST').catch(() => {})}>↺ Jeu par défaut</button>}
    </div>
  )
}

function Kpis({ stats }) {
  const s = stats
  const items = [
    ['Flux / s', s ? s.flows_per_s : '—', 'cyan'],
    ['Alertes / s', s ? s.alerts_per_s : '—', 'crit'],
    ['Flux analysés', s ? s.total.toLocaleString('fr-FR') : '—', 'cyan'],
    ['Latence inférence p50 / p95', s ? `${s.latency_ms_p50} / ${s.latency_ms_p95} ms` : '—', 'safe'],
    ['Précision live (vérité terrain)', s?.live_accuracy != null ? (s.live_accuracy * 100).toFixed(1) + '%' : '—', 'safe'],
    ['IP bloquées', s ? s.blocked : '—', 'crit'],
  ]
  return (
    <div className="card">
      <h3>Indicateurs temps réel</h3>
      <div className="kpi-stack">
        {items.map(([l, v, c]) => (
          <div className="kpi" key={l}><div className="kpi-label">{l}</div><div className={`kpi-value mono ${c}`} style={{ fontSize: 15 }}>{v}</div></div>
        ))}
      </div>
    </div>
  )
}

function Throughput({ series }) {
  const W = 600, H = 150
  const data = series || []
  const max = Math.max(5, ...data.map((d) => d[0]))
  const pts = (i) => data.map((d, k) => `${(k / Math.max(1, 59)) * W},${H - 8 - (d[i] / max) * (H - 20)}`).join(' ')
  return (
    <div className="card">
      <h3>Débit — 60 dernières secondes</h3>
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        {[0.25, 0.5, 0.75].map((f) => <line key={f} x1="0" x2={W} y1={H * f} y2={H * f} stroke="#35262A" strokeWidth="1" />)}
        <polyline points={pts(0)} fill="none" stroke="#FF6B6B" strokeWidth="2" vectorEffect="non-scaling-stroke" />
        <polyline points={pts(1)} fill="none" stroke="#FF3B4E" strokeWidth="2" strokeDasharray="5 3" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="legend mono"><span>── flux/s (max {max})</span><span>-- alertes/s</span></div>
    </div>
  )
}

function Distribution({ counts, classes }) {
  const total = Object.values(counts || {}).reduce((a, b) => a + b, 0) || 1
  return (
    <div className="card">
      <h3>Répartition du trafic classifié</h3>
      <div className="bar-viz">
        {classes.map((c) => {
          const v = counts?.[c] || 0, pct = (v / total) * 100
          return (
            <div key={c}>
              <div className="bar-row-head"><span><span className="legend-swatch" style={{ background: COLORS[c] }} />{c}</span>
                <span className="mono">{v.toLocaleString('fr-FR')} ({pct.toFixed(1)}%)</span></div>
              <div className="bar-track"><div className="bar-fill" style={{ width: `${pct}%`, background: COLORS[c] }} /></div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function Feed({ events }) {
  const attacks = events.filter((e) => e.is_attack).slice(0, 40)
  return (
    <div className="card">
      <h3>Journal d'alertes (live)</h3>
      <div className="feed">
        {attacks.length === 0 && <p className="dim small mono">Aucune attaque détectée pour l'instant…</p>}
        {attacks.map((e) => (
          <div className={`feed-row ${SEV[e.label]}`} key={e.id}>
            <span className="feed-time">{new Date(e.ts * 1000).toLocaleTimeString('fr-FR', { hour12: false })}</span>
            <span className={`feed-tag ${SEV[e.label]}`}>{e.label.toUpperCase()}</span>
            <span>{e.src_ip} · {e.protocol}/{e.service} · {(e.confidence * 100).toFixed(0)}%
              {e.correct === false && <span className="dim"> (vrai : {e.true_label})</span>}</span>
            <span className={`pill-action ${e.action === 'blocked' ? 'blocked' : ''}`}>{e.action}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function Pipeline({ events, status }) {
  const [step, setStep] = useState(0)
  useEffect(() => {
    if (status !== 'live') return
    const t = setInterval(() => setStep((s) => (s + 1) % STEPS.length), 350)
    return () => clearInterval(t)
  }, [status])
  const last = events[0]
  const alert = last?.is_attack
  return (
    <div className="pipeline">
      <div className="pipeline-head"><h2>Pipeline de détection — 7 modules</h2>
        <div className="mono dim small">{last ? `dernier flux : ${last.label} (${(last.confidence * 100).toFixed(0)}%) en ${last.latency_ms} ms` : '—'}</div></div>
      <div className="pipe-track"><div className="pipe-line" />
        {STEPS.map((l, i) => (
          <div key={l} className={`pipe-node ${i === step ? (alert && i >= 3 ? 'alert' : 'active') : ''}`}>
            <div className="pipe-circle">{String(i + 1).padStart(2, '0')}</div><div className="pipe-label">{l}</div></div>
        ))}
      </div>
    </div>
  )
}

function Blocklist({ blocks }) {
  const unblock = (ip) => api(`/api/unblock?ip=${encodeURIComponent(ip)}`, 'POST').catch(() => {})
  return (
    <div className="card">
      <h3>Blocages actifs (IPS) <span className="badge warn-badge">{blocks[0]?.executed ? 'enforce' : 'dry-run'}</span></h3>
      <div style={{ maxHeight: 320, overflow: 'auto' }}><table>
        <thead><tr><th>IP source</th><th>Motif</th><th>Confiance</th><th>Expire dans</th><th>Règle</th><th></th></tr></thead>
        <tbody>
          {blocks.length === 0 && <tr><td colSpan="6" className="dim">Aucun blocage actif</td></tr>}
          {blocks.map((b) => (
            <tr key={b.ip}><td>{b.ip}</td><td className="feed-tag crit">{b.reason}</td><td>{(b.confidence * 100).toFixed(0)}%</td>
              <td>{Math.round(b.expires_in_s)}s</td><td className="dim">{b.rule}</td>
              <td><button className="link-btn" onClick={() => unblock(b.ip)}>débloquer</button></td></tr>
          ))}
        </tbody>
      </table></div>
    </div>
  )
}

function ModelPanel({ metrics }) {
  if (!metrics?.confusion_matrix) return <div className="card"><h3>Modèle</h3><p className="dim mono small">Métriques indisponibles (lance l'entraînement).</p></div>
  const cm = metrics.confusion_matrix, cls = metrics.classes
  const pc = (v) => (v * 100).toFixed(1) + '%'
  return (
    <div className="card">
      <h3>Modèle & évaluation (KDDTest+, jamais vu à l'entraînement)</h3>
      <p className="mono small dim" style={{ marginBottom: 10 }}>{metrics.model}</p>
      <div className="mono small" style={{ marginBottom: 12 }}>
        Accuracy <b>{pc(metrics.accuracy)}</b> · Macro-F1 <b>{pc(metrics.macro_f1)}</b> · Taux de détection <b>{pc(metrics.detection_rate)}</b> · Faux positifs <b>{pc(metrics.false_positive_rate)}</b>
      </div>
      <table style={{ marginBottom: 14 }}>
        <thead><tr><th>Classe</th><th>Précision</th><th>Rappel</th><th>F1</th><th>Support</th></tr></thead>
        <tbody>{cls.map((c) => { const m = metrics.per_class[c]; return (
          <tr key={c}><td>{c}</td><td>{pc(m.precision)}</td><td>{pc(m.recall)}</td><td>{pc(m.f1)}</td><td>{m.support}</td></tr>) })}</tbody>
      </table>
      <div className="cm" style={{ gridTemplateColumns: `60px repeat(${cls.length}, 1fr)` }}>
        <div className="h">vrai ↓ prédit →</div>{cls.map((c) => <div className="h" key={c}>{c}</div>)}
        {cm.map((row, i) => { const tot = row.reduce((a, b) => a + b, 0) || 1; return (
          <React.Fragment key={i}><div className="h">{cls[i]}</div>
            {row.map((v, j) => <div key={j} style={{ background: `rgba(${i === j ? '62,207,142' : '255,59,78'},${Math.min(0.85, (v / tot) * (i === j ? 0.8 : 3))})` }}>{v}</div>)}
          </React.Fragment>) })}
      </div>
    </div>
  )
}


function ImportPanel() {
  const [samples, setSamples] = useState([])
  const [file, setFile] = useState(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [drag, setDrag] = useState(false)
  const input = useRef()
  useEffect(() => { api('/api/datasets').then(setSamples).catch(() => {}) }, [])

  const send = async (blob, name, mode) => {
    setBusy(true); setError(null); setResult(null)
    try {
      const r = await fetch(`/api/import?mode=${mode}&name=${encodeURIComponent(name)}`, {
        method: 'POST', body: blob,
        headers: { 'Content-Type': 'application/octet-stream', ...(API_KEY ? { 'X-API-Key': API_KEY } : {}) },
      })
      const data = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(data.detail || `Erreur ${r.status}`)
      setResult(data)
    } catch (e) { setError(e.message) }
    setBusy(false)
  }
  const sendSample = async (s, mode) => {
    try { send(await (await fetch(s.url)).blob(), s.title, mode) } catch (e) { setError(e.message) }
  }
  const pc = (v) => (v == null ? '—' : (v * 100).toFixed(1) + '%')

  return (
    <div className="card" style={{ marginTop: 20 }}>
      <h3>Importer des données & jeux de test</h3>
      <div className="grid2" style={{ marginTop: 0, gridTemplateColumns: '1fr 1.4fr' }}>
        <div>
          <div className={`drop ${drag ? 'over' : ''}`}
               onClick={() => input.current.click()}
               onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
               onDrop={(e) => { e.preventDefault(); setDrag(false); setFile(e.dataTransfer.files[0]) }}>
            <input ref={input} type="file" accept=".csv,.txt,.tsv" hidden onChange={(e) => setFile(e.target.files[0])} />
            {file ? <span className="mono">{file.name} · {(file.size / 1024).toFixed(0)} Ko</span>
                  : <span className="dim">Glisse un fichier CSV / TXT ici<br />ou clique pour choisir</span>}
          </div>
          <div className="row">
            <button className="btn" disabled={!file || busy} onClick={() => send(file, file.name, 'batch')}>⚡ Analyser (rapide)</button>
            <button className="btn" disabled={!file || busy} onClick={() => send(file, file.name, 'replay')}>▶ Rejouer en live</button>
          </div>
          <p className="note">Format : 41 features NSL-KDD, avec ou sans en-tête ; colonnes optionnelles <b>label</b> (pour mesurer la précision) et <b>src_ip</b>.</p>
          {busy && <p className="mono small dim">Traitement…</p>}
          {error && <p className="mono small" style={{ color: 'var(--crit)' }}>✗ {error}</p>}
          {result && <ImportResult r={result} pc={pc} />}
        </div>
        <div style={{ maxHeight: 380, overflow: 'auto' }}>
          <table>
            <thead><tr><th>Jeu de test</th><th>Lignes</th><th>Précision attendue</th><th></th></tr></thead>
            <tbody>
              {samples.length === 0 && <tr><td colSpan="4" className="dim">Aucun jeu fourni (dossier datasets/)</td></tr>}
              {samples.map((s) => (
                <tr key={s.file} title={s.description}>
                  <td className="model-name">{s.title}<div className="dim small" style={{ fontWeight: 400 }}>{s.file}</div></td>
                  <td>{s.rows}</td><td>{s.expected ? pc(s.expected.accuracy) : '—'}</td>
                  <td style={{ whiteSpace: 'nowrap' }}>
                    <button className="link-btn" disabled={busy} onClick={() => sendSample(s, 'batch')}>analyser</button>{' · '}
                    <button className="link-btn" disabled={busy} onClick={() => sendSample(s, 'replay')}>rejouer</button>{' · '}
                    <a className="link-btn" href={s.url} download>⬇</a>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

function ImportResult({ r, pc }) {
  if (r.mode === 'replay')
    return <p className="mono small" style={{ color: 'var(--safe)' }}>✓ « {r.name} » : {r.rows} flux en rejeu live à {r.rate} flux/s (voir le journal et les blocages).
      {r.dropped > 0 && ` ${r.dropped} ligne(s) ignorée(s).`}</p>
  const cm = r.confusion_matrix, cls = r.classes
  return (
    <div className="result-box mono">
      <div style={{ color: 'var(--safe)', fontWeight: 600 }}>✓ {r.name} — {r.rows} flux en {r.seconds}s ({r.flows_per_s.toLocaleString('fr-FR')} flux/s)</div>
      <div>Attaques détectées : <b>{r.attacks_detected}</b> / {r.rows} · confiance moyenne {pc(r.mean_confidence)}</div>
      <div className="dim">{cls.map((c) => `${c}: ${r.predicted[c]}`).join(' · ')}</div>
      {r.accuracy != null
        ? <div style={{ marginTop: 6 }}>Précision <b>{pc(r.accuracy)}</b> · Détection <b>{pc(r.detection_rate)}</b> · Faux positifs <b>{pc(r.false_positive_rate)}</b></div>
        : <div className="dim" style={{ marginTop: 6 }}>Pas de labels reconnus : pas de précision calculée.</div>}
      {r.dropped > 0 && <div className="dim">{r.dropped} ligne(s) invalide(s) ignorée(s)</div>}
      {cm && (
        <div className="cm" style={{ gridTemplateColumns: `52px repeat(${cls.length}, 1fr)`, marginTop: 8 }}>
          <div className="h">vrai↓</div>{cls.map((c) => <div className="h" key={c}>{c}</div>)}
          {cm.map((row, i) => { const t = row.reduce((a, b) => a + b, 0) || 1; return (
            <React.Fragment key={i}><div className="h">{cls[i]}</div>
              {row.map((v, j) => <div key={j} style={{ background: `rgba(${i === j ? '62,207,142' : '255,59,78'},${Math.min(0.85, (v / t) * (i === j ? 0.8 : 3))})` }}>{v}</div>)}
            </React.Fragment>) })}
        </div>
      )}
    </div>
  )
}

export default function App() {
  const { status, classes, metrics, stats, blocks, events } = useLiveStream()
  return (
    <div className="app">
      <Header status={status} stats={stats} />
      <Pipeline events={events} status={status} />
      <Controls stats={stats} />
      <div className="grid3">
        <Kpis stats={stats} />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          <Throughput series={stats?.series} />
          <Distribution counts={stats?.class_counts} classes={classes} />
        </div>
        <Feed events={events} />
      </div>
      <ImportPanel />
      <Blocklist blocks={blocks} />
      <div style={{ marginTop: 20 }}><ModelPanel metrics={metrics} /></div>
    </div>
  )
}
