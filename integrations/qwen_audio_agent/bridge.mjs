// Embeds the Gateway using its native ACP backend, clock injection and GCP SDK.
import { createServer } from 'node:http'
import { once } from 'node:events'
import { readFileSync, mkdirSync, writeFileSync, existsSync } from 'node:fs'
import { randomUUID, createHash, timingSafeEqual } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { execFile } from 'node:child_process'
import { promisify } from 'node:util'
import { pathToFileURL } from 'node:url'
import { WebSocketServer, WebSocket } from 'ws'
import { ToolBroker, composePolicy, composeLivePolicy, gatewayMedia, gatewayFailure, serveMcp, observeBackend, MockBackendProxy } from './core.mjs'
import { startSpeechToSpeech } from './speech-runtime.mjs'
import { observePersistentTasks } from './persistent-observer.mjs'
import { createScenarioTimeProvider, SCENARIO_TIME_TOOL, SCENARIO_TIME_POLICY } from './scenario-time.mjs'
import { credentialValues, errorDetail, safeText } from './errors.mjs'
import { createShutdown } from './lifecycle.mjs'

const port = Number(process.env.REALBENCH_BRIDGE_PORT || 8787)
const root = process.env.REALBENCH_QWEN_ROOT || '/opt/qwen-audio-agent'
const trial = process.env.REALBENCH_TRIAL_ROOT
if (!trial) throw new Error('Start through the confined launcher')
const workspace = `${trial}/workspace`
const qwen = '/opt/realbench-bridge/qwen-wrapper'
const token = process.env.REALBENCH_BRIDGE_TOKEN
if (!token) throw new Error('REALBENCH_BRIDGE_TOKEN is required')
const mcpPath = `/mcp/${randomUUID()}`
const mockPath = `/mock-backend/${randomUUID()}`
let controller, broker, mockProxy, application, gateway, client, initialized = false, closing = false
let speech
let stopPersistentObserver
let firstFailure
const cleanupErrors = []
const shutdown = createShutdown({
  steps: () => [
    ['persistent_observer', () => stopPersistentObserver?.()],
    ['mock_proxy', () => mockProxy?.close()],
    ['tool_broker', () => broker?.close()],
    ['gateway_client', () => client?.stop()],
    ['gateway_application', () => application?.close()],
    ['backend_agent', () => application?.services.agent.close()],
    ['gateway_server', () => gateway?.close()],
    ['speech', () => speech?.stop()],
  ],
  onError(error, phase) {
    const detail = errorDetail(error, { operation: phase, secrets: credentialValues() })
    cleanupErrors.push(detail)
    firstFailure ||= detail
    diagnostic({ phase: 'cleanup', error_detail: detail, first_failure: firstFailure })
  },
  onExit(code) {
    diagnostic({ phase: 'shutdown_complete', exit_code: code, first_failure: firstFailure,
      cleanup_errors: cleanupErrors })
    process.exit(code)
  },
})
let currentStage
const getStage = () => currentStage

function send(event) {
  if (controller?.readyState !== WebSocket.OPEN) throw new Error('Evaluator disconnected')
  controller.send(JSON.stringify(event))
}
function diagnostic(detail) {
  // stderr remains available through the owned container log after socket close.
  const event = { type: 'diagnostic_bridge', ...detail }
  try { process.stderr.write(JSON.stringify(event) + '\n') } catch { /* preserve primary error */ }
}
function fail(error, operation = 'bridge') {
  const detail = errorDetail(error, { operation, secrets: credentialValues() })
  firstFailure ||= detail
  shutdown.markFailed()
  try { send({ type: 'error', message: detail.message, error_detail: detail }) }
  catch { diagnostic({ phase: operation, error_detail: detail, first_failure: firstFailure }) }
}
function stop(code = 0) {
  closing = true
  return shutdown.exit(code)
}
async function initialize(message) {
  if (initialized || message.protocol !== 1) throw new Error('Invalid bridge initialization')
  initialized = true
  if (!message.policy || !Array.isArray(message.tools)) throw new Error('Policy and tools are required')
  const scenarioTimeEnabled = message.tools.some(tool => tool.name === SCENARIO_TIME_TOOL)
  const policy = message.policy + (scenarioTimeEnabled ? `\n\n${SCENARIO_TIME_POLICY}\n` : '')
  broker = new ToolBroker({ tools: message.tools, policy, send,
    timeoutMs: message.tool_timeout_ms, onFailure: error => fail(error, 'business_tool_wait') })
  mkdirSync(`${trial}/prompts`, { recursive: true })
  mkdirSync(`${trial}/config`, { recursive: true })
  // Extend the immutable Qwen catalog with the DashScope model selected by realbench.
  // The gateway merges this file with its built-in profiles at startup.
  writeFileSync(`${trial}/config/frontend-models.json`, JSON.stringify({
    providers: {
      dashscope: {
        models: {
          'qwen-audio-3.1-realtime-flash': {
            api: 'audio',
            label: 'Qwen Audio 3.1 Realtime Flash',
            voice: 'longanqian_v3.1',
          },
        },
      },
    },
  }))
  mkdirSync(`${workspace}/.qwen`, { recursive: true })
  const original = readFileSync(`${root}/config/frontend-agent/PROMPT.md`, 'utf8')
  const locale = message.locale ?? 'en-US'
  const combined = composePolicy(original, policy, locale)
  writeFileSync(`${trial}/prompts/PROMPT.md`, combined)
  writeFileSync(`${trial}/prompts/ASSISTANT.md`, readFileSync(`${root}/config/frontend-agent/ASSISTANT.md`))
  const livePromptPath = `${root}/config/frontend-agent/LIVE_PROMPT.md`
  if (existsSync(livePromptPath)) {
    const liveOriginal = readFileSync(livePromptPath, 'utf8')
    writeFileSync(`${trial}/prompts/LIVE_PROMPT.md`, composeLivePolicy(liveOriginal, policy, locale))
  }
  writeFileSync(`${workspace}/QWEN.md`, policy)
  const settings = {
    security: { auth: { selectedType: 'openai' } },
    model: { name: process.env.OPENAI_MODEL,
      ...(process.env.QWEN_CODE_REASONING_EFFORT ? { generationConfig: {
        reasoning: { effort: process.env.QWEN_CODE_REASONING_EFFORT },
        extra_body: { reasoning_effort: process.env.QWEN_CODE_REASONING_EFFORT },
      } } : {}),
    },
    mcpServers: { realbench: { httpUrl: `http://127.0.0.1:${port}${mcpPath}` } },
  }
  // Install the business environment as normal user-scoped native MCP config.
  // Project-scoped servers require a separate configuration-approval ceremony;
  // that is deployment setup, not a business decision for the simulated caller.
  const userQwen = `${trial}/qwen`
  mkdirSync(userQwen, { recursive: true })
  writeFileSync(`${userQwen}/settings.json`, JSON.stringify(settings), { mode: 0o600 })
  const useMockBackend = Boolean(message.mock_backend)
  Object.assign(process.env, {
    QWAUDIO_CONFIG_DIR: `${trial}/config`, QWAUDIO_DATA_DIR: `${trial}/data`,
    QWAUDIO_STATE_DIR: `${trial}/state`, QWAUDIO_CACHE_DIR: `${trial}/cache`,
    QWEN_CODE_WORKSPACE: workspace, AGENT_PROTOCOL: useMockBackend ? 'acp' : 'qwen', QWEN_CODE_BIN: qwen,
    QWEN_AUDIO_AGENT_BACKEND_PERMISSION_MODE: 'native',
    QWEN_AUDIO_AGENT_FRONTEND_PROMPT_DIR: `${trial}/prompts`,
  })
  // Native discovery runs after confinement, without touching shared home.
  if (!useMockBackend) {
    await promisify(execFile)(qwen, ['mcp', 'list'], { cwd: workspace, timeout: 30000 })
    if (!broker.connected && message.tools.length) throw new Error('Qwen Code could not connect to the business MCP server')
  }
  speech = await startSpeechToSpeech({ onFailure: error => fail(error, 'speech'),
    timeoutMs: Number(process.env.REALBENCH_S2S_BOOT_TIMEOUT_MS || 120000) })
  // Set all deployment configuration BEFORE importing Qwen's config singleton.
  const { createGatewayApplication, supportsCurrentTimeSnapshotProvider } = await import(pathToFileURL(`${root}/server/src/app/gateway-application.mjs`))
  let getCurrentTimeSnapshot
  if (scenarioTimeEnabled) {
    if (supportsCurrentTimeSnapshotProvider !== true) {
      throw new Error('This Qwen image does not support scenario time injection; rebuild with the clock provider interface')
    }
    const { currentTimeSnapshot } = await import(pathToFileURL(`${root}/server/src/conversation/frontend-agent-context.mjs`))
    getCurrentTimeSnapshot = createScenarioTimeProvider(broker, currentTimeSnapshot)
  }
  const { GatewayClient } = await import(pathToFileURL(`${root}/shared/gateway/client-sdk.mjs`))
  const { config } = await import(pathToFileURL(`${root}/server/src/core/config.mjs`))
  const { AcpBackendAdapter, acpBackendProfile } = await import(pathToFileURL(`${root}/server/src/backend/adapters/acp/backend-adapter.mjs`))
  const { builtinMcpServers } = await import(pathToFileURL(`${root}/server/src/backend/adapters/acp/builtin-mcp.mjs`))
  const { createBackendAgentHost } = await import(pathToFileURL(`${root}/server/src/backend/backend-adapter-sdk.mjs`))
  let backend
  if (useMockBackend) {
    mockProxy = new MockBackendProxy({ send })
    const mockBridgeScript = process.env.REALBENCH_ACP_MOCK_BRIDGE || '/opt/realbench-bridge/acp_mock_bridge.mjs'
    const mockUrl = `http://127.0.0.1:${port}${mockPath}`
    const mockPerm = config.backendPermissionMode === 'full' ? 'native' : config.backendPermissionMode
    const mockProfile = acpBackendProfile({
      protocol: 'acp', root: config.root, ownership: config.backendOwnership,
      permissionMode: mockPerm, directory: workspace,
      cliPath: process.execPath,
      args: [
        mockBridgeScript,
        '--url', mockUrl,
        '--payload-source', message.mock_payload_source || 'native_c_del',
      ],
      label: 'Track 1 Mock Backend',
    })
    backend = new AcpBackendAdapter({
      protocol: 'acp', root: config.root, ownership: config.backendOwnership,
      permissionMode: mockPerm, timeoutMs: config.agentTimeoutMs,
      directory: workspace, profile: mockProfile,
      sessionStatePath: config.backendSessionStatePath,
      builtinMcp: [],
    })
  } else {
    // ACP creates explicit per-session tool environments. Use the native
    // constructor's composition parameter, retaining all original baseline tools,
    // so the business environment also reaches delegated native Sessions.
    backend = new AcpBackendAdapter({
      protocol: 'qwen', root: config.root, ownership: config.backendOwnership,
      permissionMode: config.backendPermissionMode, timeoutMs: config.agentTimeoutMs,
      ...config.backends.qwen, sessionStatePath: config.backendSessionStatePath,
      builtinMcp: [...builtinMcpServers(), {
        name: 'realbench', type: 'http', url: `http://127.0.0.1:${port}${mcpPath}`, headers: [],
      }],
    })
  }
  observeBackend(backend, send, getStage, { diagnostics: Boolean(message.diagnostics_enabled) })
  application = createGatewayApplication({ autoStart: false, agent: createBackendAgentHost(backend),
    ...(scenarioTimeEnabled ? { getCurrentTimeSnapshot } : {}),
  })
  if (message.persistent_tasks_enabled) {
    const { AgentTaskRuntime } = await import(pathToFileURL(`${root}/server/src/frontend/tools/agent-task-runtime.mjs`))
    stopPersistentObserver = observePersistentTasks({ taskManager: application.services.taskManager, AgentTaskRuntime, emit: send, getStage })
  }
  await application.services.agent.start()
  gateway = application.start({ host: '127.0.0.1', port: 0 })
  await once(gateway, 'listening')
  const metadata = existsSync('/opt/provenance.json')
    ? JSON.parse(readFileSync('/opt/provenance.json', 'utf8'))
    : { runtime: process.env.REALBENCH_LOCAL_RUNTIME ? 'local_process' : 'unknown', qwen_root: root }
  Object.assign(metadata, {
    locale,
    qwen_code_version: useMockBackend ? null : execFileSync(qwen, ['--version'], { encoding: 'utf8' }).trim(),
    frontend_model: speech ? process.env.REALBENCH_S2S_LLM_MODEL : process.env.QWEN_AUDIO_REALTIME_MODEL || 'qwen-audio-3.1-realtime-plus',
    frontend_provider: process.env.QWEN_AUDIO_REALTIME_PROVIDER || 'dashscope',
    frontend_time_source: scenarioTimeEnabled ? 'scenario' : 'host',
    ...(scenarioTimeEnabled ? { frontend_time_tool: SCENARIO_TIME_TOOL } : {}),
    ...(speech ? { speech_to_speech: speech.metadata } : {}),
    backend_protocol: useMockBackend ? 'track1_mock_acp' : 'qwen',
    backend_permission_mode: 'native',
    backend_delegation_observation: true,
    backend_model: useMockBackend ? 'track1_mock' : (process.env.OPENAI_MODEL || null),
    backend_reasoning_effort: useMockBackend ? null : (process.env.QWEN_CODE_REASONING_EFFORT || null),
    sandbox: existsSync(`${trial}/sandbox-proof.json`)
      ? JSON.parse(readFileSync(`${trial}/sandbox-proof.json`, 'utf8'))
      : { mechanism: 'local_process', trial_root: trial },
    policy_sha256: createHash('sha256').update(policy).digest('hex'),
    original_prompt_sha256: createHash('sha256').update(original).digest('hex'),
    effective_prompt_sha256: createHash('sha256').update(combined).digest('hex'),
    tool_names: message.tools.map(tool => tool.name),
  })
  client = new GatewayClient({
    url: `ws://127.0.0.1:${gateway.address().port}/api/realtime?sessionId=${encodeURIComponent(message.session_id)}`,
    createSocket: url => new WebSocket(url), clientType: 'realbench-voice', reconnect: false,
    locale, timeZone: 'UTC',
    capabilities: ['input.audio', 'playback.receipts', 'permissions.respond', 'tasks.input.respond', 'session.heartbeat'],
    configure: { voiceEnabled: true, inputEnabled: true, outputEnabled: true, textOnly: false,
      workingDirectory: workspace },
    onStatus(status) {
      if (['unavailable', 'disconnected', 'occupied', 'replaced', 'revoked'].includes(status.state) && !closing) {
        fail(new Error(`Gateway connection ${status.state}`), 'gateway_status')
      }
    },
    onEvent(event) {
      const failure = gatewayFailure(event)
      if (failure) { fail(failure, 'gateway_voice'); return }
      if (event.type === 'voice.ready') {
        send({ type: 'ready', protocol: 1, input_sample_rate: event.inputSampleRate, metadata })
      } else send(gatewayMedia(event))
    },
  })
  client.start()
}

const server = createServer((request, response) => {
  if (request.url === mcpPath && broker) {
    serveMcp(request, response, broker).catch(error => fail(error, 'mcp_transport'))
  } else if (mockProxy && request.url?.startsWith(mockPath)) {
    mockProxy.handleHttp(request, response, mockPath).catch(error => fail(error, 'mock_backend_proxy'))
  } else { response.writeHead(404); response.end() }
})
const sockets = new WebSocketServer({ noServer: true, maxPayload: 16 * 1024 * 1024 })
server.on('upgrade', (request, socket, head) => {
  const supplied = Buffer.from(request.headers.authorization || '')
  const expected = Buffer.from(`Bearer ${token}`)
  if (request.url !== '/control' || controller || supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) {
    socket.end('HTTP/1.1 403 Forbidden\r\n\r\n'); return
  }
  sockets.handleUpgrade(request, socket, head, ws => sockets.emit('connection', ws))
})
sockets.on('connection', ws => {
  controller = ws
  ws.on('error', error => { fail(error, 'control_socket'); void stop(1) })
  ws.on('close', (code, reason) => {
    const { unexpected } = shutdown.controlClosed(code)
    closing = true
    const detail = { phase: 'control_close', close_code: code,
      close_reason: safeText(reason.toString(), credentialValues()), expected: !unexpected }
    if (unexpected && !firstFailure) {
      firstFailure = { error_type: 'ConnectionClosed', operation: 'control_socket', ...detail }
    }
    diagnostic({ ...detail, first_failure: firstFailure })
  })
  ws.on('message', raw => {
    try {
      const message = JSON.parse(raw)
      if (message.type === 'initialize') {
        initialize(message).catch(error => fail(error, 'initialize'))
      } else if (!initialized || !client) {
        throw new Error('Bridge is not initialized')
      } else if (message.type === 'input_audio') {
        const stageChanged = Number.isInteger(message.stage) && message.stage !== currentStage
        if (stageChanged) currentStage = message.stage
        if (!client.send({ type: 'input_audio_buffer.append', audio: message.audio })) throw new Error('Audio input rejected')
        if (stageChanged) send({ type: 'diagnostic_backend_stage', stage: currentStage })
      } else if (message.type === 'playback') {
        if (!['playback.started', 'playback.ended', 'playback.cancelled'].includes(message.event)) throw new Error('Invalid playback event')
        if (!client.send({ type: message.event, responseId: message.response_id })) throw new Error('Playback receipt rejected')
      } else if (message.type === 'tool_result') {
        broker.complete(message)
      } else if (['mock_ack', 'mock_delivery', 'mock_done', 'mock_cancel_ack'].includes(message.type)) {
        mockProxy?.handleHostMessage(message)
      } else throw new Error('Unknown bridge message')
    } catch (error) { fail(error, 'control_message') }
  })
})
server.listen(port, process.env.REALBENCH_LOCAL_RUNTIME ? '127.0.0.1' : '0.0.0.0')
for (const signal of ['SIGTERM', 'SIGINT']) process.on(signal, () => { void stop(0) })
