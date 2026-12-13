import { readFileSync, renameSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const bridge = new URL('../bridge.mjs', import.meta.url)
let source = readFileSync(bridge, 'utf8')
function insert(anchor, addition) {
  if (source.split(anchor).length !== 2) throw new Error(`Unsupported Qwen bridge: ${anchor}`)
  source = source.replace(anchor, addition)
}

insert('let speech\n', "import { startReleaseGate } from './r05/release_gate.mjs'\nlet releaseGate\nlet speech\n")
insert('  await application.services.agent.start()', '  releaseGate = await startReleaseGate(trial, send)\n  await application.services.agent.start()')
insert("      } else if (message.type === 'input_audio') {",
  "      } else if (message.type === 'r05_release') {\n        releaseGate.release(message.request_id)\n      } else if (message.type === 'input_audio') {")
writeFileSync(bridge, source)

const wrapper = fileURLToPath(new URL('../qwen-wrapper', import.meta.url))
renameSync(wrapper, `${wrapper}.native`)
writeFileSync(wrapper, `#!/bin/sh
set -eu
if [ "\${1:-}" = --acp ]; then
  exec node /opt/realbench-bridge/r05/acp_fixture.mjs
fi
exec /opt/realbench-bridge/qwen-wrapper.native "$@"
`, { mode: 0o755 })
