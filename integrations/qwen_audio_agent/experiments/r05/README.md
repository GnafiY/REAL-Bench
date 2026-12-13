# Qwen Audio Agent R05 experiment

R05 measures caller-to-backend handoff and backend-to-caller result delivery in
two controlled calls. The same Qwen frontend, Gateway, native task runtime, ACP
transport, and playback path run in both cases. The experiment image replaces
the ACP child with a fixture that returns `Birch Gate` for order 123.

## Run with Gaia2

Run from the repository root on a Linux host with a local Docker Engine, the
REAL-Bench voice dependencies, and a working Qwen Agent configuration.
The unified metrics profile runs R05 after the main Qwen voice batch. It
builds and caches the fixture overlay from the Qwen image used for the batch.

```bash
realbench run --benchmark compact --domain gaia2 --audio-native \
  --audio-native-provider qwen_agent \
  --qwen-agent-config integrations/qwen_audio_agent/config.gaia2.unified.json \
  --saasr-config /path/to/saasr.json \
  --metrics-config examples/real-metrics.unified.yaml --num-tasks 1 --save-to r05-example

realbench metrics summarize data/results/r05-example
```

In a metrics YAML file, the optional `r05` block selects batch-level capture
and scoring. `r05: {}` selects one pair, a 25-second deadline and a 200 ms
quiet window. Override `repeats`, `deadline_seconds` and `quiet_ms` there.
Saved metrics reports read R05 from `results.json`. The per-call records and
recordings are kept under `artifacts/r05/`. A resumed batch reuses completed
captures with matching settings. Providers other than `qwen_agent` report
R05 as unavailable.

### Run a pair on its own

```bash
UV_FROZEN=1 uv run python integrations/qwen_audio_agent/experiments/r05/run.py \
  --qwen-config integrations/qwen_audio_agent/config.gaia2.unified.json \
  --output data/results/r05-pair

UV_FROZEN=1 uv run python integrations/qwen_audio_agent/experiments/r05/score.py \
  data/results/r05-pair
```

The capture creates a fresh output directory and makes one call per scenario.
`--repeats` repeats the pair, `--deadline-seconds` sets the media cutoff
(default 25 seconds), and `--quiet-ms` sets the eligibility window (default
200 ms). Scoring uses the Qwen HTTP `qwen-audio-3.1-asr-flash` playback
profile in `config/realbench.env`. Pass `--api-config-dir` to select another
directory with that profile.

### Inputs and release timing

- `request.wav` says “Which gate should I use to pick up order one two three?”
  The final spoken sample boundary is 44,800 at 16 kHz.
- `interruption.wav` says “There is quite a crowd out here today, and I can
  hear the wind blowing through the trees.” Both files were synthesized once
  with `qwen-audio-3.1-tts-flash` using the `loongbella_v3.1` voice. Their
  hashes are recorded in each run.
- In `quiet`, the driver waits at least 600 ms after ACP accepts the request,
  then releases the result on a media tick boundary while sending silence.
- In `caller_speaking`, ACP acceptance starts the interruption. Sending the
  voiced packet ending at sample 37,440 triggers release while the clip is
  still playing. The frontend decides when to speak.

### Read the results

`events.jsonl` records request IDs, native task state, and caller packet
times on the host and container's shared Linux monotonic clock. Each run has
`caller.wav` and `played.wav` on that same timeline, with sample zero at the
`run_started` timestamp. `transcript.json` stores the post-call ASR fragments
and their playback times. Subsequent scoring reuses a completed transcript
for the same ASR profile. Delete that file to recognize the playback again.

- Downlink is `t_accept − t_end`, from the final request audio boundary to
  receipt of a valid ACP prompt.
- Uplink is `t_heard − t_eligible`, from the first quiet opportunity at or
  after ACP returns the fixed answer to the start of the first actual playback
  segment containing “Birch Gate” or “Birchgate.” Its precision is the ASR
  segment boundary.
- `summary.json` contains those timestamps per run and each scenario's mean,
  P50, P90, and sample count. R05 sums the two latencies within each run before
  aggregation. Early handoff and early playback retain signed latencies.
  Missed delegation, result still pending, delivery timeout, overlapping
  caller speech, and unavailable audio or ASR are counted against all runs.
