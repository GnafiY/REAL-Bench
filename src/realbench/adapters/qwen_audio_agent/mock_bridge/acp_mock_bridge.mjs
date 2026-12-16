import { randomUUID } from 'node:crypto'
import { request as httpRequest } from 'node:http'
import { createInterface } from 'node:readline'

function parseArgs(argv) {
  const out = {}
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--url' && argv[i + 1]) { out.url = argv[++i] }
    else if (arg === '--socket' && argv[i + 1]) { out.socket = argv[++i] }
    else if (arg === '--payload-source' && argv[i + 1]) { out.payloadSource = argv[++i] }
  }
  return out
}

const cli = parseArgs(process.argv.slice(2))
const socketPath = cli.socket || process.env.REALBENCH_MOCK_BACKEND_SOCKET || ''
const baseUrl = cli.url || process.env.REALBENCH_MOCK_BACKEND_URL || ''
const payloadSource = cli.payloadSource || process.env.REALBENCH_MOCK_PAYLOAD_SOURCE || 'native_c_del'
const bootNs = process.hrtime.bigint()
const sessions = new Set()
const active = new Map()
const nowMs = () => Math.round(Number(process.hrtime.bigint() - bootNs) / 1e6)
const writeOut = msg => process.stdout.write(JSON.stringify(msg) + '\n')

function emitDiagnostic(type, fields) {
  const params = { ...fields, type }
  writeOut({ jsonrpc: '2.0', method: 'realbench/diagnostic', params })
  try { process.stderr.write(JSON.stringify(params) + '\n') } catch { /* ignore */ }
}

function sendUpdate(sessionId, d) {
  const sessionUpdate = d.channel === 'thinking' ? 'agent_thought_chunk' : 'agent_message_chunk'
  writeOut({
    jsonrpc: '2.0', method: 'session/update',
    params: {
      sessionId,
      update: {
        sessionUpdate, content: { type: 'text', text: d.text },
        _meta: {
          task_id: d.task_id ?? null, delegation_id: d.delegation_id, channel: d.channel,
          kind: d.kind, stale: Boolean(d.stale), inject_ms: d.inject_ms ?? 0, atomic_facts: d.atomic_facts ?? [],
        },
      },
    },
  })
}

function openRequest(path, payload) {
  if (!socketPath && !baseUrl) {
    throw new Error('Set REALBENCH_MOCK_BACKEND_SOCKET or REALBENCH_MOCK_BACKEND_URL')
  }
  const body = JSON.stringify(payload)
  const headers = { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body), connection: 'close' }
  const req = socketPath
    ? httpRequest({ socketPath, path, method: 'POST', headers, agent: false })
    : httpRequest(new URL(baseUrl.replace(/\/+$/, '') + path), { method: 'POST', headers, agent: false })
  req.write(body)
  req.end()
  return req
}

function postJson(path, payload) {
  return new Promise((resolve, reject) => {
    const req = openRequest(path, payload)
    req.on('error', reject)
    req.on('response', res => {
      const chunks = []
      res.on('data', c => chunks.push(c))
      res.on('end', () => {
        try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')) }
        catch (err) { reject(err) }
      })
    })
  })
}

function prompt({ sessionId, prompt: content = [], delegationId, receivedMs }) {
  if (!sessions.has(sessionId)) throw new Error('Unknown ACP session')
  const text = content.filter(b => b?.type === 'text').map(b => b.text).join('\n')
  const id = delegationId || randomUUID()
  return new Promise((resolve, reject) => {
    let settled = false
    const req = openRequest('/delegate/stream', {
      delegation_id: id, payload_source: payloadSource, frontend_payload: text, raw_messages: [{ role: 'user', content: text }],
      received_ms: Number.isFinite(receivedMs) ? receivedMs : nowMs(),
    })
    const entry = { delegationId: id, req, cancelled: false }
    active.set(sessionId, entry)
    const cleanup = () => { if (active.get(sessionId) === entry) active.delete(sessionId) }
    const finish = cancelled => {
      if (settled) return
      settled = true
      cleanup()
      resolve({ stopReason: cancelled || entry.cancelled ? 'cancelled' : 'end_turn' })
    }
    req.on('error', err => {
      cleanup()
      if (!settled) entry.cancelled ? finish(true) : ((settled = true), reject(err))
    })
    req.on('response', res => {
      const lines = createInterface({ input: res })
      lines.on('error', () => finish(true))
      res.on('error', () => finish(true))
      lines.on('line', line => {
        if (!line.trim()) return
        const ev = JSON.parse(line)
        if (ev.type === 'ack') emitDiagnostic('mock_delegation_accepted', { sessionId, ...ev })
        else if (ev.type === 'delivery') { sendUpdate(sessionId, ev); emitDiagnostic('mock_result_injected', { sessionId, ...ev }) }
        else if (ev.type === 'done') { lines.close(); finish(Boolean(ev.cancelled)) }
      })
      res.on('end', () => { lines.close(); finish(false) })
      res.on('close', () => { lines.close(); finish(entry.cancelled) })
    })
  })
}

async function cancel({ sessionId, taskId, delegationId, receivedMs } = {}) {
  const entry = active.get(sessionId)
  if (entry) entry.cancelled = true
  await postJson('/cancel', {
    task_id: taskId ?? null, delegation_id: delegationId || entry?.delegationId || null,
    received_ms: Number.isFinite(receivedMs) ? receivedMs : nowMs(),
  }).catch(() => {})
  if (entry && active.get(sessionId) === entry) entry.req.destroy()
  return { cancelled: true }
}

const handlers = {
  initialize: ({ protocolVersion } = {}) => ({
    protocolVersion, agentInfo: { name: 'track1-mock-backend', version: '1.0.0' },
    agentCapabilities: { mcpCapabilities: { http: true } },
  }),
  'session/new': () => { const sessionId = randomUUID(); sessions.add(sessionId); return { sessionId } },
  'session/prompt': prompt,
  'session/cancel': cancel,
}

async function handle({ id, method, params }) {
  try {
    if (!(method in handlers)) {
      if (id !== undefined) writeOut({ jsonrpc: '2.0', id, error: { code: -32601, message: 'Method not found' } })
      return
    }
    const result = await handlers[method](params)
    if (id !== undefined) writeOut({ jsonrpc: '2.0', id, result: result ?? {} })
  } catch (err) {
    if (id !== undefined) writeOut({ jsonrpc: '2.0', id, error: { code: -32603, message: err.message } })
  }
}

createInterface({ input: process.stdin }).on('line', line => { if (line.trim()) void handle(JSON.parse(line)) })
