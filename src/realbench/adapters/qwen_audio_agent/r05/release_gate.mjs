import { once } from 'node:events'
import { createServer } from 'node:net'
import { join } from 'node:path'
import { createInterface } from 'node:readline'

// Only the experiment's ACP process uses this socket. The driver uses the bridge's
// existing authenticated connection for the release signal.
export async function startReleaseGate(trial, emit) {
  const pending = new Map()
  const server = createServer(socket => {
    let requestId
    socket.on('error', () => socket.destroy())
    socket.on('close', () => {
      if (pending.get(requestId) === socket) pending.delete(requestId)
    })
    createInterface({ input: socket }).on('line', line => {
      const event = JSON.parse(line)
      if (event.type === 'diagnostic_backend_r05_accept') {
        requestId = event.request_id
        pending.set(requestId, socket)
      }
      // A disconnected trial is already being cleaned up by the bridge.
      try { emit(event) } catch { socket.destroy() }
    })
  })
  server.listen(join(trial, 'r05.sock'))
  await once(server, 'listening')
  server.unref()
  return {
    release(requestId) {
      const socket = pending.get(requestId)
      if (!socket) return
      pending.delete(requestId)
      socket.write('release\n')
    },
  }
}
