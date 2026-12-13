#!/usr/bin/env bash
# Run a prepared office dataset through the existing timed caller and playback ASR.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

usage() {
    cat <<'EOF'
Usage: scripts/run_office_pilot.sh [options]
  --agent qwen|gpt-live   Default: qwen. GPT-Live uses client delegation.
  --config FILE           Qwen image config (default: integrations/qwen_audio_agent/config.office.json)
  --cases-dir DIR         Prepared office cases. Default: ${REALBENCH_DATA_DIR:-data}/realbench/domains/office_pilot
  --task-ids ID ...       Run these cases in order; default: all, sorted by ID
  --num-tasks N           Take the first N selected cases
  --save-to DIR           Output directory; default: data/results/$RUN_NAME (timestamped if unset)
  --office-noise-snr-db N Add continuous synthetic ventilation noise to the caller input
  --dry-run               Show selected cases and commands without starting providers
  --stage 5               Grade an existing --save-to directory (no voice calls)
  --metrics-config FILE   Stage 5 judge configuration
Runs stage 3 (calls), then stage 4 (played-audio ASR). Log: DIR.launcher.log
EOF
}
die() { echo "$*" >&2; exit 2; }

agent=qwen
config=
cases_dir="${REALBENCH_DATA_DIR:-data}/realbench/domains/office_pilot"
output=
limit=
dry_run=false
stage=
metrics=examples/office-metrics.yaml
office_noise_snr_db=
ids=()
while (($#)); do
    case "$1" in
        --agent) agent=${2:?missing agent}; shift 2 ;;
        --config) config=${2:?missing config}; shift 2 ;;
        --cases-dir) cases_dir=${2:?missing cases directory}; shift 2 ;;
        --save-to) output=${2:?missing output directory}; shift 2 ;;
        --num-tasks) limit=${2:?missing task count}; shift 2 ;;
        --task-ids)
            shift
            [[ $# -gt 0 && $1 != -* ]] || die "--task-ids requires at least one ID"
            while (($#)) && [[ $1 != -* ]]; do ids+=("$1"); shift; done ;;
        --dry-run) dry_run=true; shift ;;
        --stage) stage=${2:?missing stage}; [[ $stage == 5 ]] || die "Use the office recipe for other individual stages"; shift 2 ;;
        --office-noise-snr-db) office_noise_snr_db=${2:?missing SNR}; shift 2 ;;
        --metrics-config) metrics=${2:?missing metrics config}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
done

agent_args=()
case "$agent" in
    qwen)
        config=${config:-integrations/qwen_audio_agent/config.office.json}
        [[ -f $config ]] || die "Missing Qwen config: $config"
        agent_args+=(--qwen-agent-config "$config") ;;
    gpt-live)
        [[ -z $config ]] || die "--config selects a Qwen image; use --agent qwen"
        agent_args+=(--delegation-mode client) ;;
    *) die "Unknown agent: $agent" ;;
esac
[[ -f "$cases_dir/office_db.json" ]] || die "Missing $cases_dir/office_db.json. Set --cases-dir to a prepared office bundle."
if ((${#ids[@]} == 0)); then
    shopt -s nullglob
    export LC_COLLATE=C
    for path in "$cases_dir"/*/case.json; do
        dir=${path%/case.json}
        ids+=("${dir##*/}")
    done
fi
((${#ids[@]})) || die "No office cases under $cases_dir"
if [[ -n $limit ]]; then
    [[ $limit =~ ^[1-9][0-9]*$ ]] || die "--num-tasks requires a positive integer"
    ids=("${ids[@]:0:limit}")
fi
if [[ $stage == 5 && -z $output && -z ${RUN_NAME:-} ]]; then die "Stage 5 requires --save-to DIR or RUN_NAME"; fi
output=${output:-data/results/${RUN_NAME:-office-pilot-$agent-$(date +%Y%m%d-%H%M%S)}}
declare -A seen=()
for id in "${ids[@]}"; do
    [[ $id != */* && $id != . && $id != .. && -f "$cases_dir/$id/case.json" ]] || die "Unknown office task: $id"
    [[ -z ${seen[$id]+x} ]] || die "Duplicate office task: $id"
    seen[$id]=1
    [[ $stage == 5 || ! -e "$output/live/$id" ]] || die "Existing call: $output/live/$id. Choose a new --save-to."
done

if ! "$dry_run"; then
    mkdir -p -- "$(dirname -- "$output")"
    exec > >(tee -a -- "$output.launcher.log") 2>&1
fi
if [[ $stage == 5 ]]; then
    echo "Grade saved calls | Cases: $cases_dir | Tasks: ${ids[*]} | Output: $output"
    command=(experiments/office_pilot/scripts/run.sh score --cases "$cases_dir" --live "$output/live" --output "$output/scores" --metrics-config "$metrics" --task-ids "${ids[@]}")
    if "$dry_run"; then printf '%q ' "${command[@]}"; printf '\n'; else "${command[@]}"; fi
    exit 0
fi
echo "Agent: $agent | Cases: $cases_dir | Tasks: ${ids[*]} | Output: $output"
for stage in 3 4; do
    for id in "${ids[@]}"; do
        command=(experiments/office_pilot/scripts/run.sh --stage "$stage"
                 --cases-dir "$cases_dir" --exp-dir "$output" --case-id "$id")
        if [[ $stage == 3 ]]; then
            command+=("${agent_args[@]}")
            if [[ -n $office_noise_snr_db ]]; then command+=(--office-noise-snr-db "$office_noise_snr_db"); fi
        fi
        if "$dry_run"; then printf '%q ' "${command[@]}"; printf '\n'; else "${command[@]}"; fi
    done
done
