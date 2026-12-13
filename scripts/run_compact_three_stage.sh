#!/usr/bin/env bash
# Run the local three-stage Compact dataset with the shared Qwen launcher.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

export REALBENCH_DATA_DIR="${REALBENCH_DATA_DIR:-$repo/data/datasets/compact-100-three-stage-v4}"
dataset="$REALBENCH_DATA_DIR/realbench/domains/gaia2"
dataset_ready() {
    [[ -f "$dataset/manifest.json" && -f "$dataset/tasks.json" ]] || return 1
    local manifest
    manifest=$(< "$dataset/manifest.json")
    [[ $manifest != *'"revision": "compact-100-three-stage-local'* &&
        $manifest != *'"revision": "compact-100-three-stage-ascii-v1"'* &&
        $manifest != *'"revision": "compact-100-three-stage-ascii-v2"'* ]]
}
if ! dataset_ready; then
    mkdir -p "$REALBENCH_DATA_DIR"
    (
        flock -x 9
        if ! dataset_ready; then
            .venv/bin/python scripts/build_compact_three_stage.py --output "$REALBENCH_DATA_DIR" >&2
        fi
    ) 9>"$REALBENCH_DATA_DIR/.compact-build.lock"
fi
run_name="${RUN_NAME:-compact-100-three-stage-$(date +%Y%m%d-%H%M%S)}"
saasr_config="$(.venv/bin/python scripts/build_compact_three_stage.py \
    --output "$REALBENCH_DATA_DIR" \
    --saasr-config "${SAASR_CONFIG:-integrations/saasr/runtime.local.json}")"

exec integrations/qwen_audio_agent/run_hpc.sh smoke \
    --domain gaia2 \
    --task-split-name all \
    --num-tasks 100 \
    --max-concurrency "${MAX_CONCURRENCY:-4}" \
    --config integrations/qwen_audio_agent/config.gaia2.unified.json \
    --metrics-config examples/real-metrics.unified.yaml \
    --saasr-config "$saasr_config" \
    --save-to "$repo/data/results/$run_name" \
    "$@"
