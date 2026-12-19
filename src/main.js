import './style.css'
import { initScene } from './scene.js'

const $ = (s, r = document) => r.querySelector(s)
const $$ = (s, r = document) => [...r.querySelectorAll(s)]
const API = import.meta.env.VITE_API_BASE || '/api'

try { initScene($('#scene')) } catch (e) { console.warn('WebGL unavailable', e) }
$('#year').textContent = new Date().getFullYear()

// nav
$('#burger').onclick = () => $('#menu').classList.toggle('open')
$$('#menu a').forEach(a => a.addEventListener('click', () => $('#menu').classList.remove('open')))

// tabs
$$('.tab').forEach(t => t.onclick = () => {
  $$('.tab').forEach(x => x.classList.toggle('active', x === t))
  $$('.panel').forEach(p => p.classList.toggle('active', p.id === 'p-' + t.dataset.tab))
})

async function api(path, opts = {}) {
  const r = await fetch(API + path, opts)
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(j.detail || r.statusText)
  return j
}
const post = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

function add(log, cls, text, meta) {
  const d = document.createElement('div'); d.className = 'msg ' + cls
  d.textContent = text
  if (meta) { const s = document.createElement('small'); s.textContent = meta; d.append(s) }
  log.append(d); log.scrollTop = log.scrollHeight; return d
}
async function busy(btn, fn) { btn.disabled = true; try { await fn() } finally { btn.disabled = false } }

// status
async function health() {
  const s = $('#status')
  try {
    const h = await api('/health')
    const on = Object.entries(h.providers).filter(([, v]) => v).map(([k]) => k)
    s.classList.add('ok'); $('em', s).textContent = on.length ? 'online · ' + on.join('/') : 'online · no keys'
  } catch { s.classList.remove('ok'); $('em', s).textContent = 'backend offline' }
}
health()

// chat
const history = []
$('#chat-form').onsubmit = e => {
  e.preventDefault()
  const inp = $('#chat-input'), msg = inp.value.trim(); if (!msg) return
  inp.value = ''
  const log = $('#chat-log'); add(log, 'u', msg)
  const wait = add(log, 'a', '…')
  busy($('button', e.target), async () => {
    try {
      const r = await post('/chat', { message: msg, provider: $('#chat-provider').value, use_rag: $('#chat-rag').checked, history })
      history.push({ role: 'user', content: msg }, { role: 'assistant', content: r.reply })
      wait.textContent = r.reply
      const s = document.createElement('small')
      s.textContent = `via ${r.provider}` + (r.sources.length ? ' · sources: ' + r.sources.map(x => x.title).join(', ') : '')
      wait.append(s)
    } catch (err) { wait.textContent = 'Error: ' + err.message; wait.classList.add('err') }
  })
}

// agent
$('#agent-form').onsubmit = e => {
  e.preventDefault()
  const goal = $('#agent-input').value.trim(); if (!goal) return
  const log = $('#agent-log'); log.replaceChildren(); add(log, 'u', goal)
  const wait = add(log, 'a', 'Agent thinking…')
  busy($('button', e.target), async () => {
    try {
      const r = await post('/agent', { goal, provider: $('#agent-provider').value })
      wait.remove()
      r.trace.forEach(t => {
        const d = document.createElement('div'); d.className = 'step'
        const b = document.createElement('b'); b.textContent = `Step ${t.step}`
        d.append(b, ` ${t.thought || ''}`)
        if (t.action) d.append(`\n→ ${t.action}(${t.input})\n← ${t.observation}`)
        log.append(d)
      })
      add(log, 'a', r.answer, `via ${r.provider}`)
    } catch (err) { wait.textContent = 'Error: ' + err.message; wait.classList.add('err') }
  })
}

// rag
async function docs() {
  try { const d = await api('/rag/docs'); $('#rag-docs').textContent = 'Knowledge base: ' + d.docs.map(x => `${x.title} (${x.chunks})`).join(' · ') } catch {}
}
docs()
$('#rag-form').onsubmit = e => {
  e.preventDefault()
  busy($('button', e.target), async () => {
    try {
      const r = await post('/rag/ingest', { title: $('#rag-title').value, text: $('#rag-text').value })
      add($('#rag-log'), 'a', `Ingested “${r.title}” as ${r.chunks} chunk(s).`)
      e.target.reset(); docs()
    } catch (err) { add($('#rag-log'), 'a err', err.message) }
  })
}
$('#rag-search-form').onsubmit = e => {
  e.preventDefault()
  busy($('button', e.target), async () => {
    const log = $('#rag-log'); log.replaceChildren()
    try {
      const r = await api('/rag/search?q=' + encodeURIComponent($('#rag-q').value))
      if (!r.results.length) add(log, 'a', 'No matches.')
      r.results.forEach(x => add(log, 'a', x.text, `${x.title} · cosine ${x.score}`))
    } catch (err) { add(log, 'a err', err.message) }
  })
}

// vision
const drop = $('#drop'), fileIn = $('#vision-file')
async function analyze(file) {
  if (!file || !file.type.startsWith('image/')) return
  const prev = $('#preview'); prev.src = URL.createObjectURL(file); prev.hidden = false
  const log = $('#vision-log'); log.replaceChildren(); add(log, 'a', 'Running CNN…')
  const fd = new FormData(); fd.append('file', file)
  try {
    const r = await api('/vision', { method: 'POST', body: fd })
    log.replaceChildren()
    const box = add(log, 'a', '', 'engine: ' + r.engine)
    r.predictions.forEach(p => {
      const l = document.createElement('div'); l.textContent = `${p.label} — ${(p.score * 100).toFixed(1)}%`
      const bar = document.createElement('div'); bar.className = 'bar'
      const i = document.createElement('i'); i.style.width = Math.min(100, p.score * 100) + '%'; bar.append(i)
      box.insertBefore(bar, box.querySelector('small')); box.insertBefore(l, bar)
    })
    if (r.stats) add(log, 'a', Object.entries(r.stats).map(([k, v]) => `${k}: ${v}`).join('\n'))
  } catch (err) { log.replaceChildren(); add(log, 'a err', 'Error: ' + err.message) }
}
fileIn.onchange = () => analyze(fileIn.files[0])
;['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over') }))
;['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over') }))
drop.addEventListener('drop', e => analyze(e.dataTransfer.files[0]))
