#!/usr/bin/env bash
set -euo pipefail

# Text counterpart of the GPT-Live Compact v3 run.
# Usage: bash scripts/run_text_full.sh [-n 1..100] [-o DIRECTORY] [--dry-run]
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
python="${PYTHON:-$repo/.venv/bin/python}"
export REALBENCH_DATA_DIR="$repo/data/datasets/compact-100-three-stage"
export LITELLM_LOCAL_MODEL_COST_MAP=True
tasks=100
workers="${WORKERS:-0}"
concurrency="${MAX_CONCURRENCY:-${CONCURRENCY:-4}}"
effort="${TEXT_REASONING_EFFORT:-low}"
output="${SAVE_TO:-}"
extra=()

while (($#)); do
    case "$1" in
        -n|--num-tasks) tasks="${2:?missing task count}"; shift 2 ;;
        -o|--save-to) output="${2:?missing output directory}"; shift 2 ;;
        -w|--workers) workers="${2:?missing worker count}"; shift 2 ;;
        -c|--concurrency) concurrency="${2:?missing concurrency}"; shift 2 ;;
        --reasoning-effort) effort="${2:?missing reasoning effort}"; shift 2 ;;
        --dry-run) extra+=(--dry-run); shift ;;
        -h|--help) sed -n '4,5p' "$0"; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ ! "$tasks" =~ ^([1-9][0-9]?|100)$ ]]; then
    echo "Choose between 1 and 100 Compact v3 tasks." >&2
    exit 2
fi
case "$effort" in
    none|low|medium|high|xhigh|max) ;;
    *) echo "Invalid reasoning effort: $effort" >&2; exit 2 ;;
esac

# Keep the private key in its existing file. Only the text agent gets a new
# profile. A stable profile path lets saved runs resolve the same judge later.
profile="$repo/.venv/realbench-text-live-$effort"
mkdir -p -m 700 "$profile"
ln -sfn "$repo/config/config.env" "$profile/config.env"
ln -sfn "$repo/config/realbench.env" "$profile/realbench.env"

agent_args=$("$python" - "$profile" "$effort" <<'PY'
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from realbench.data_model.live_config import LiveConfig
from realbench.utils.env_config import read_environment_files, resolve_env_reference

profile = Path(sys.argv[1])
live = LiveConfig(backend_reasoning_effort=sys.argv[2])
if live.backend_model != "gpt-5.6-terra":
    raise SystemExit(f"Live backend is {live.backend_model}, expected gpt-5.6-terra")
settings = read_environment_files([profile / "config.env"])
base = resolve_env_reference(settings, "OPENAI_LIVE_BASE_URL")
if not base or not resolve_env_reference(settings, "OPENAI_LIVE_API_KEY"):
    raise SystemExit("Set OPENAI_LIVE_BASE_URL and OPENAI_LIVE_API_KEY in config/config.env")
version = "" if base.rstrip("/").endswith("/v1") else ("v1" if base.endswith("/") else "/v1")
with NamedTemporaryFile(mode="w", dir=profile, delete=False) as tmp:
    tmp.write(
        f"GAIA2_BACKEND_MODEL={live.backend_model}\n"
        f"GAIA2_BACKEND_API_BASE=${{OPENAI_LIVE_BASE_URL}}{version}\n"
        "GAIA2_BACKEND_API_KEY=${OPENAI_LIVE_API_KEY}\n"
        "GAIA2_BACKEND_API=responses\n"
        f"GAIA2_BACKEND_REASONING_EFFORT={live.backend_reasoning_effort}\n"
    )
Path(tmp.name).replace(profile / "qw.env")
# Pass Responses-native fields through the LiteLLM bridge for this agent only.
body = {"reasoning": {"effort": live.backend_reasoning_effort}}
if live.backend_max_output_tokens is not None:
    body["max_output_tokens"] = live.backend_max_output_tokens
if live.backend_verbosity is not None:
    body["text"] = {"verbosity": live.backend_verbosity}
print(json.dumps({"api_config_dir": str(profile), "extra_body": body}))
PY
)

output="${output:-$repo/data/exp/runs/gpt-5.6-terra_${effort}_compact-v3-text_env_${tasks}}"
[[ "$output" == /* ]] || output="$repo/$output"
exec "$python" -m realbench.cli run \
    --benchmark none --domain gaia2 --task-split-name all --num-tasks "$tasks" \
    --api-config-dir "$profile" --agent-llm-args "$agent_args" \
    --evaluation-type env --seed 300 --num-trials 1 --max-retries "${MAX_RETRIES:-0}" \
    --workers "$workers" --max-concurrency "$concurrency" \
    --verbose-logs --llm-log-mode all --auto-resume --save-to "$output" "${extra[@]}"
