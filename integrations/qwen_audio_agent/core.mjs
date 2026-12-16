// The bridge exposes a standard, stateless Streamable HTTP MCP server.
// It transports requests; only realbench's orchestrator executes business operations.
import { randomUUID } from 'node:crypto'

export class ToolBroker {
  constructor({ tools, policy, send, timeoutMs, onFailure = () => {} }) {
    this.tools = new Map(tools.map(tool => [tool.name, tool]))
    if (this.tools.size !== tools.length) throw new Error('Duplicate tool names')
    this.policy = policy
    this.send = send
    this.timeoutMs = timeoutMs
    this.onFailure = onFailure
    this.pending = new Map()
    this.closed = false
    this.discovered = false
    this.connected = false
  }

  async rpc(message) {
    if (this.closed) throw new Error('Business environment is closed')
    switch (message.method) {
      case 'initialize':
        this.connected = true
        return {
          protocolVersion: '2025-03-26',
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: 'realbench', version: '1.0.0' },
          instructions: this.policy,
        }
      case 'ping': return {}
      case 'tools/list':
        this.discovered = true
        return { tools: [...this.tools.values()].map(tool => ({
          name: tool.name, description: tool.description, inputSchema: tool.parameters,
        })) }
      case 'tools/call': return this.call(message.params)
      default: throw new Error(`Unsupported MCP method: ${message.method}`)
    }
  }

  call({ name, arguments: args = {} } = {}) {
    if (this.closed) return Promise.reject(new Error('Business environment is closed'))
    if (!this.tools.has(name)) return Promise.reject(new Error('Unknown business tool'))
    const callId = randomUUID()
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(callId)
        const error = new Error('Business tool timed out; its outcome must not be retried')
        reject(error)
        this.onFailure(error)
      }, this.timeoutMs)
      this.pending.set(callId, { resolve, reject, timer })
      try { this.send({ type: 'tool_call', call_id: callId, name, arguments: args }) }
      catch (error) { clearTimeout(timer); this.pending.delete(callId); reject(error) }
    })
  }

  complete({ call_id: callId, content, is_error: isError }) {
    const pending = this.pending.get(callId)
    if (!pending) throw new Error('Unknown or already completed tool request')
    clearTimeout(pending.timer)
    this.pending.delete(callId)
    pending.resolve({ content: [{ type: 'text', text: String(content) }], isError: Boolean(isError) })
  }

  close() {
    this.closed = true
    for (const { reject, timer } of this.pending.values()) {
      clearTimeout(timer)
      reject(new Error('Business environment closed'))
    }
    this.pending.clear()
  }
}

export function gatewayMedia(event) {
  const responseId = event.responseId || event.response_id
  switch (event.type) {
    case 'audio.delta':
    case 'response.output_audio.delta':
      return { type: 'audio', response_id: responseId,
        sample_rate: event.sampleRate || event.sample_rate, audio: event.audio || event.delta }
    case 'audio.done':
    case 'response.output_audio.done':
      return { type: 'audio_done', response_id: responseId }
    case 'playback.clear':
    case 'response.interrupted':
      return { type: 'clear', ...(responseId ? { response_id: responseId } : {}) }
    default: return { type: 'gateway_event', event }
  }
}

export function composePolicy(originalPrompt, policy, locale = 'en-US') {
  if (!['en-US', 'zh-CN'].includes(locale)) throw new Error('Unsupported office locale')
  // Keep Qwen's original routing, task, permission and voice rules byte-for-byte.
  const combined = `${originalPrompt}\n\n# Evaluation business environment\n\n`
    + 'Your existing Qwen Code backend has an additional MCP server named realbench exposing the business tools referenced by this policy. '
    + `Respond to the user in ${locale === 'zh-CN' ? 'Mandarin Chinese' : 'English'}. The following policy governs the simulated application environment. `
    + 'Its scenario dates and authoritative clock take precedence over the host computer date.\n\n'
    + policy
  if ([...combined].length > 16000) throw new Error('Full policy exceeds Qwen prompt limit')
  return combined
}

export function composeLivePolicy(originalPrompt, policy, locale = 'en-US') {
  if (!['en-US', 'zh-CN'].includes(locale)) throw new Error('Unsupported office locale')
  const combined = `${originalPrompt}\n\n# Evaluation business environment\n\n`
    + `Respond to the user in ${locale === 'zh-CN' ? 'Mandarin Chinese' : 'English'}. `
    + 'Delegate requests that require office records or actions to the backend Agent. '
    + 'The following policy governs the simulated application environment. '
    + 'Its scenario dates and authoritative clock take precedence over the host computer date.\n\n'
    + policy
  if ([...combined].length > 16000) throw new Error('Full live policy exceeds Qwen prompt limit')
  return combined
}

export class MockBackendProxy {
  constructor({ send }) {
    this.send = send
    this.streams = new Map()
    this.cancels = new Map()
    this.closed = false
  }

  async _readJson(request) {
    const chunks = []
    let size = 0
    for await (const chunk of request) {
      size += chunk.length
      if (size > 16 * 1024 * 1024) throw new Error('Mock backend request too large')
      chunks.push(chunk)
    }
    return JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')
  }

  async handleHttp(request, response, prefix) {
    if (this.closed) { response.writeHead(503); response.end(); return }
    if (request.method !== 'POST') { response.writeHead(405); response.end(); return }
    const suffix = (request.url || '').slice(prefix.length)
    const body = await this._readJson(request)
    if (suffix === '/delegate/stream') {
      const requestId = randomUUID()
      response.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8' })
      this.streams.set(requestId, response)
      response.on('close', () => { this.streams.delete(requestId) })
      this.send({
        type: 'mock_delegate',
        request_id: requestId,
        delegation_id: body.delegation_id || requestId,
        payload_source: body.payload_source || 'native_c_del',
        frontend_payload: body.frontend_payload ?? body.payload_text ?? '',
        raw_messages: body.raw_messages ?? null,
        received_ms: Number.isFinite(body.received_ms) ? body.received_ms : 0,
      })
      return
    }
    if (suffix === '/cancel') {
      const requestId = randomUUID()
      const ack = await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          this.cancels.delete(requestId)
          resolve({ cancelled: false, reason: 'cancel timed out' })
        }, 5000)
        this.cancels.set(requestId, { resolve, reject, timer })
        try {
          this.send({
            type: 'mock_cancel',
            request_id: requestId,
            task_id: body.task_id ?? null,
            delegation_id: body.delegation_id ?? null,
            received_ms: Number.isFinite(body.received_ms) ? body.received_ms : 0,
          })
        } catch (err) {
          clearTimeout(timer)
          this.cancels.delete(requestId)
          reject(err)
        }
      })
      if (!response.destroyed) {
        response.writeHead(200, { 'Content-Type': 'application/json' })
        response.end(JSON.stringify(ack))
      }
      return
    }
    response.writeHead(404)
    response.end()
  }

  handleHostMessage(message) {
    const requestId = message.request_id
    if (!requestId) return
    if (message.type === 'mock_cancel_ack') {
      const pending = this.cancels.get(requestId)
      if (!pending) return
      clearTimeout(pending.timer)
      this.cancels.delete(requestId)
      pending.resolve(message.ack || { cancelled: false })
      return
    }
    const stream = this.streams.get(requestId)
    if (!stream || stream.destroyed) return
    if (message.type === 'mock_ack') {
      stream.write(JSON.stringify({ type: 'ack', ...(message.ack || {}) }) + '\n')
    } else if (message.type === 'mock_delivery') {
      stream.write(JSON.stringify({ type: 'delivery', ...(message.delivery || {}) }) + '\n')
    } else if (message.type === 'mock_done') {
      stream.write(JSON.stringify({ type: 'done', cancelled: Boolean(message.cancelled) }) + '\n')
      this.streams.delete(requestId)
      stream.end()
    }
  }

  close() {
    this.closed = true
    for (const stream of this.streams.values()) {
      if (!stream.destroyed) stream.end()
    }
    this.streams.clear()
    for (const { resolve, timer } of this.cancels.values()) {
      clearTimeout(timer)
      resolve({ cancelled: false, reason: 'proxy closed' })
    }
    this.cancels.clear()
  }
}

export async function serveMcp(request, response, broker) {
  if (request.method !== 'POST') { response.writeHead(405); response.end(); return }
  let message
  try {
    const chunks = []
    let size = 0
    for await (const chunk of request) {
      size += chunk.length
      if (size > 16 * 1024 * 1024) throw new Error('MCP request too large')
      chunks.push(chunk)
    }
    message = JSON.parse(Buffer.concat(chunks).toString())
    if (message.jsonrpc !== '2.0' || typeof message.method !== 'string') throw new Error('Invalid JSON-RPC')
    if (message.id === undefined) { response.writeHead(202); response.end(); return }
    const result = await broker.rpc(message)
    response.writeHead(200, { 'Content-Type': 'application/json' })
    response.end(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }))
  } catch (error) {
    if (response.destroyed) return
    response.writeHead(200, { 'Content-Type': 'application/json' })
    response.end(JSON.stringify({ jsonrpc: '2.0', id: message?.id ?? null,
      error: { code: -32603, message: error.message } }))
  }
}

export function gatewayFailure(event) {
  if (event.type === 'voice.provider_error') {
    // Native classification decides permanence; transient events remain visible
    // as evidence while the native session owns recovery.
    if (event.fatal !== true || !event.error) return null
    const detail = event.error
    const error = new Error(detail.message || 'Realtime provider rejected the session')
    for (const field of ['code', 'request_id', 'status_code', 'close_code', 'close_reason']) {
      if (detail[field] != null) error[field] = detail[field]
    }
    error.provider = event.provider
    error.model = event.model
    error.category = detail.code === 'Arrearage' ? 'billing' : 'realtime_fatal'
    error.retryable = false
    return error
  }
  if (event.type !== 'voice.connection' || !['unavailable', 'blocked'].includes(event.state)) return null
  // The original Agent may recover a temporary voice interruption itself.
  // Explicitly blocked failures carry a message; no adapter replay is added.
  if (event.state === 'unavailable' && !event.message) return null
  const code = String(event.message || '').match(/(?:HTTP|response:)\s*(\d{3})/i)?.[1]
  const error = new Error(`Agent realtime voice connection failed${code ? ` (HTTP ${code})` : ''}; inspect the private system trace`)
  if (code) error.status_code = Number(code)
  error.category = 'gateway_connection'
  return error
}

/** Passive evidence at native BackendPort and ACP request boundaries. */
export function observeBackend(backend, emit, getStage = () => undefined, { diagnostics = true } = {}) {
  const pending = new Map()
  const safe = event => { try { emit(event) } catch { /* observer never changes work */ } }
  const report = event => { if (diagnostics) safe(event) }
  const accept = event => {
    if (event.accepted !== true && event.role === 'prompt' && !event.internal) {
      safe({ type: 'backend_delegation_started', id: event.id })
    }
    event.accepted = true
    report({ ...event })
  }
  const coordinator = sessionId => [...backend.coordinatorSessions.values()]
    .some(session => session.sessionId === sessionId) || backend.client.sessions?.get(sessionId)?.role === 'utility'
  if (diagnostics) {
    for (const method of ['submit', 'update']) {
      const original = backend[method]?.bind(backend)
      if (!original) continue
      backend[method] = (...args) => {
        safe({ type: 'diagnostic_backend', id: randomUUID(), role: method,
          content: args[0], time: performance.now() / 1000, accepted: null,
          task_id: method === 'submit' ? args[0]?.id : args[0] })
        return original(...args)
      }
    }
  }
  const request = backend.client.request.bind(backend.client)
  backend.client.request = (method, params, options) => {
    if (!['session/prompt', '_session/steering'].includes(method)) return request(method, params, options)
    const id = randomUUID()
    const event = {
      type: 'diagnostic_backend', id, role: method === 'session/prompt' ? 'prompt' : 'steer',
      session_id: params.sessionId, internal: !coordinator(params.sessionId), accepted: null,
      ...(diagnostics ? { content: params.prompt, time: performance.now() / 1000, stage: getStage() } : {}),
    }
    pending.set(params.sessionId, event)
    report(event)
    const promise = request(method, params, options)
    promise.then(() => {
      accept(event)
      if (pending.get(params.sessionId) === event) pending.delete(params.sessionId)
    }, () => {
      report({ ...event, accepted: event.accepted === true })
      if (pending.get(params.sessionId) === event) pending.delete(params.sessionId)
    })
    return promise
  }
  const update = backend.client.handleUpdate.bind(backend.client)
  backend.client.handleUpdate = notification => {
    const event = pending.get(notification?.sessionId)
    if (event && event.accepted !== true) {
      accept(event)
    }
    return update(notification)
  }
  if (!diagnostics) return
  const drain = backend.client.drainMidTurnQueue.bind(backend.client)
  backend.client.drainMidTurnQueue = params => {
    const result = drain(params)
    for (const item of result?.items || []) safe({ type: 'diagnostic_backend',
      id: randomUUID(), role: 'steer', session_id: params.sessionId,
      content: item.content, time: performance.now() / 1000,
      accepted: true, internal: !coordinator(params.sessionId), stage: getStage() })
    return result
  }
  safe({ type: 'diagnostic_backend_ready', version: 2 })
}
