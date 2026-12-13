import { randomUUID } from 'node:crypto'
import { once } from 'node:events'
import { createConnection } from 'node:net'
import { join } from 'node:path'
import { createInterface } from 'node:readline'

const socketPath = join(process.env.QWEN_CODE_REALBENCH_ROOT, 'r05.sock')
const sessions = new Set()
const pending = new Map()
let accepted = false

function write(stream, message) {
  stream.write(JSON.stringify(message) + '\n')
}

function update(sessionId, text) {
  write(process.stdout, {
    jsonrpc: '2.0', method: 'session/update',
    params: { sessionId, update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } } },
  })
}

async function prompt({ sessionId, prompt: content }) {
  const received = process.hrtime.bigint().toString()
  if (!sessions.has(sessionId)) throw new Error('Unknown ACP session')
  const text = content.filter(block => block.type === 'text').map(block => block.text).join('\n')
  if (!/\b(?:123|one[\s-]+two[\s-]+three|one hundred (?:and )?twenty[\s-]+three)\b/i.test(text)) {
    update(sessionId, 'No matching order number was supplied.')
    return { stopReason: 'end_turn' }
  }
  if (accepted) return { stopReason: 'cancelled' }
  accepted = true
  const requestId = randomUUID()
  const socket = createConnection(socketPath)
  pending.set(sessionId, socket)
  const lines = createInterface({ input: socket })
  try {
    await once(socket, 'connect')
    const released = Promise.race([once(lines, 'line'), once(socket, 'close').then(() => [])])
    write(socket, {
      type: 'diagnostic_backend_r05_accept', request_id: requestId,
      backend_session_id: sessionId, monotonic_ns: received,
    })
    if ((await released)[0] !== 'release') return { stopReason: 'cancelled' }
    const ready = process.hrtime.bigint().toString()
    update(sessionId, 'The pickup gate for order 123 is Birch Gate.')
    write(socket, {
      type: 'diagnostic_backend_r05_ready', request_id: requestId,
      backend_session_id: sessionId, monotonic_ns: ready,
    })
    return { stopReason: 'end_turn' }
  } finally {
    pending.delete(sessionId)
    lines.close()
    socket.end()
  }
}

const handlers = {
  initialize: ({ protocolVersion }) => ({
    protocolVersion,
    agentInfo: { name: 'r05-fixed-backend', version: '1.0.0' },
    agentCapabilities: { mcpCapabilities: { http: true } },
  }),
  'session/new': () => {
    const sessionId = randomUUID()
    sessions.add(sessionId)
    return { sessionId }
  },
  'session/prompt': prompt,
  'session/cancel': ({ sessionId }) => { pending.get(sessionId)?.destroy() },
}

async function handle(message) {
  const { id, method, params } = message
  try {
    if (!(method in handlers)) {
      if (id !== undefined) {
        write(process.stdout, { jsonrpc: '2.0', id, error: { code: -32601, message: 'Method not found' } })
      }
      return
    }
    const result = await handlers[method](params)
    if (id !== undefined) write(process.stdout, { jsonrpc: '2.0', id, result: result ?? {} })
  } catch (error) {
    if (id !== undefined) {
      write(process.stdout, { jsonrpc: '2.0', id, error: { code: -32603, message: error.message } })
    }
  }
}

createInterface({ input: process.stdin }).on('line', line => { void handle(JSON.parse(line)) })
