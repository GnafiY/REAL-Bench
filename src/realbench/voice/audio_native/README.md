# Shared Audio-Native Runtime

This directory contains the shared media and timing utilities used by the
full-duplex adapters. Provider implementations live under
[`realbench.adapters`](../../adapters/README.md). `adapter.py` remains as a small
compatibility import for callers that used the old module path.

## Provider implementations

| Provider | Type | API | Model |
|----------|------|-----|-------|
| Provider | Implementation |
|----------|----------------|
| `openai`, `xai`, `nova`, `qwen`, `phonic`, `livekit`, `launa`, `avartha_pipecat` | `src/realbench/adapters/<provider>/` |
| `qwen_agent` | `src/realbench/adapters/qwen_audio_agent/` |

## Architecture

```
DiscreteTimeAdapter (realbench/adapters/base.py) ← shared base class
├── _async_run_tick()                     ← template method: buffering, transcript, timing
├── _send_audio_chunked()                 ← shared VoIP send helper
├── StreamingTelephonyConverter           ← shared audio format conversion (audio_converter.py)
│
├── openai/discrete_time_adapter.py
├── xai/discrete_time_adapter.py
├── qwen/discrete_time_adapter.py
├── nova/discrete_time_adapter.py
├── avartha_pipecat/discrete_time_adapter.py
├── phonic/discrete_time_adapter.py       ← realtime audio pump (see phonic/README.md)
└── livekit/discrete_time_adapter.py      ← own run_tick (cascaded pipeline, different interaction model)
```

Each provider under `realbench/adapters/` typically has:
- `provider.py` — WebSocket/API client (connect, send audio, receive events)
- `events.py` — Pydantic models for provider-specific event types
- `discrete_time_adapter.py` — Implements `_execute_tick()`: convert audio, send, receive, process events

The base class records presented audio, playback timing, cancellations, and tool results in TickResult. The shared evaluator transcribes the audio presented to the simulated caller.

## Avartha

Call a hosted Avartha agent over Pipecat SmallWebRTC (requires the `live`
extra and `AVARTHA_API_KEY`):

```bash
export AVARTHA_API_KEY=<your-api-key>
realbench run --audio-native --benchmark none --domain gaia2 \
  --audio-native-provider avartha_pipecat \
  --avartha-base-url https://<host>/inference/serverless/pipecat/v1/public/<agent_id> \
  --num-tasks 1
```

The adapter installs the domain policy as the call's prompt, registers the
domain tools, and records the call's session ID on each simulation. See the
[Avartha provider guide](../../adapters/avartha_pipecat/README.md) for the protocol,
options, and live test setup.

`openai_live` uses the delegated GPT-Live-1 frontend/backend protocol.
Install the `live` extra and select it with `--audio-native-provider openai_live`.
Set `OPENAI_LIVE_BASE_URL` to `https://api.openai.com` for public Live or
`https://routify-pub-realtime.alibaba-inc.com/protocol/openai` for the Router.
Use the corresponding gateway key in `OPENAI_LIVE_API_KEY`. The frontend model
is sent in the session configuration. The Router also receives it in the
handshake query. Use `--live-config` to override backend or voice settings.

The default `delegation_mode` is `responses`. To run the client-managed
comparison, add `--live-config '{"delegation_mode":"client"}'` to the same
command and choose a fresh `--save-to` directory. The client calls
`/v1/responses` on the Live gateway with its existing key. Both modes use the configured
business policy, environment tools, model and reasoning settings. In client
mode the frontend receives continuous caller audio. Live detects speech and
interruptions. Set `caller_boundary_mode` to `signalled` to reproduce the
simulator-driven mute and barge-in condition.

The client builds the backend context from Live's transcript deltas, runs
business tools through the environment, and keeps their results in the backend
history. Terra can call the client-only `deliver_partial_result` function
alongside a business tool to release a confirmed result immediately, then
return the remaining answer. Each delivery is tagged with its delegation ID.
The protocol trace records logical deliveries as `client_result_delivered`.
Use played audio to determine what reached the caller.

See the [OpenAI client delegation guide](https://developers.openai.com/api/docs/guides/live-delegation?delegation-mode=client).

To evaluate English caller-side ASR after a client run recorded with
`--audio-taps`, run the following from the repository root:

```bash
.venv/bin/python scripts/score_live_input_asr.py "$RUN_DIR" --output "$RUN_DIR/live-input-asr.json"
```

The report aligns each complete call's delivered caller text with Live input
transcript deltas, and aggregates word substitutions, deletions and insertions
over reference words. It lists unavailable calls and word-level differences.
Spelled-out emails and verbalized numbers can contribute differences when the
caller reference uses their written form.

For Compact three-stage v3, run from the repository root and pass
`--played-audio-asr-config examples/played-audio-asr.compact-three-stage-v3.json`.
This loads the reviewed vocabulary for each stage into playback ASR. The
`env` scorer evaluates environment assertions and applicable reply requirements.

`gemini` is retired; saved results remain readable
through the compatibility readers, while new runs and resume are rejected.

## Adding a New Provider

Voice agent and provider integrations live in [`realbench/adapters`](../../adapters/README.md).

1. Create `provider.py` with `connect()`, `send_audio()`, `receive_events_for_duration()`, `send_tool_result()`
2. Create `events.py` with typed event models and a `parse_*_event()` function
3. Create `discrete_time_adapter.py` extending `DiscreteTimeAdapter`:
   - `__init__`: set up converter, chunk size, provider
   - `_execute_tick`: convert audio, send + receive concurrently, process events
   - `_flush_pending_tool_results`: send queued tool results to API
   - `connect` / `disconnect` / `run_tick` / `is_connected`: lifecycle (use `BackgroundAsyncLoop`)
4. Register the adapter in `realbench/adapters/registry.py`
5. Add to `config.py` (model, sample rates, endpoints)
6. Run `test_provider_suite.py` to validate

## Testing

```bash
# Run suite for all available providers
uv run tests/test_voice/test_audio_native/run_provider_suite.py

# Run for a specific provider
uv run pytest tests/test_voice/test_audio_native/test_provider_suite.py -v -k openai
```

See `test_provider_suite.py` docstring for architecture details.
