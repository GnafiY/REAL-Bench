#!/usr/bin/env bash
set -euo pipefail

pilot_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_dir=$(cd -- "$pilot_dir/../.." && pwd)
export PYTHONPATH="$pilot_dir/src${PYTHONPATH:+:$PYTHONPATH}"

# Select an inclusive range. A single --stage runs that stage only.
stage=-1
stop_stage=-1
python="$repo_dir/.venv/bin/python"
exp_dir="$repo_dir/data/results/office-pilot"
seeds_dir=
cases_dir=
text_output=
live_dir=
metrics_config="$repo_dir/examples/office-metrics.yaml"
scores_dir=

# Stage 0: generate and review seeds. Stage 1: prepare timed audio.
theme='差旅报销，重点考察查询中改口，以及用户对同事说旁白后继续查询'
count=2
buckets='C A'
db="$pilot_dir/data/office_db.json"
resume=false

# Stage 3: Live calls. Stage 4: transcribe saved playback.
case_id=  # Empty selects all cases for the stage.
delegation_mode=client
qwen_agent_config=
office_noise_snr_db=
timeout=300
trigger_wait=120
final_wait=90

help_message='Usage: run.sh --stage N [--stop_stage M] [--exp_dir DIR] [options]
  0  Generate seeds           --theme TEXT --count N --buckets "C A" --db FILE
  1  Prepare voice cases      --seeds_dir DIR --cases_dir DIR
  2  Run text gate            --cases_dir DIR --text_output FILE
  3  Run voice calls          --cases_dir DIR --case_id ID --live_dir DIR
  4  Transcribe playback      --live_dir DIR --case_id ID
  5  Grade saved calls        --metrics_config FILE --scores_dir DIR --cases_dir DIR --live_dir DIR

No stage runs by default. A range includes both ends. With no case_id, stage 3
runs all prepared cases and stage 4 transcribes all recordings under live_dir.
--resume true resumes stages 0 and 1. Stages 2 and 3 require fresh outputs.
Live options: --delegation_mode client|responses --timeout 300 --trigger_wait 120 --final_wait 90
Set --qwen_agent_config FILE to run Qwen Audio Agent in stage 3.
Set --office_noise_snr_db 15 for continuous synthetic ventilation noise on the caller channel.
Paths default to EXP_DIR/{seeds,cases,text_gate.jsonl,live}.
--python PATH selects the interpreter. --conf FILE loads trusted Bash settings;
command-line options override them. Hyphens and underscores are interchangeable
in option names. Individual office-pilot CLI subcommands are also supported.'

run_step() {
    "$python" -m office_pilot.cli "$@"
}

# Preserve the original direct subcommand interface.
case "${1:-}" in
    generate-seeds|prepare-scenarios|text-gate|run-live|transcribe-playback|score|score-fixed|score-input-asr)
        run_step "$@"
        exit 0
        ;;
esac

. "$pilot_dir/scripts/parse_options.sh"

if [[ $stage == -1 && $stop_stage == -1 ]]; then
    printf '%s\n' "$help_message"
    exit 0
fi
if [[ $stage == -1 ]]; then stage=0; fi
if [[ $stop_stage == -1 ]]; then stop_stage=$stage; fi
if ! [[ $stage =~ ^[0-5]$ && $stop_stage =~ ^[0-5]$ ]] || ((stage > stop_stage)); then
    echo "Expected 0 <= stage <= stop_stage <= 5; got $stage..$stop_stage" >&2
    exit 2
fi

seeds_dir=${seeds_dir:-"$exp_dir/seeds"}
cases_dir=${cases_dir:-"$exp_dir/cases"}
text_output=${text_output:-"$exp_dir/text_gate.jsonl"}
live_dir=${live_dir:-"$exp_dir/live"}
scores_dir=${scores_dir:-"$exp_dir/scores"}
resume_args=()
case "$resume" in
    true) resume_args+=(--resume) ;;
    false) ;;
    *) echo "Expected --resume true or false" >&2; exit 2 ;;
esac
shopt -s nullglob

if ((stage <= 0 && stop_stage >= 0)); then
    echo "Stage 0: generate seeds -> $seeds_dir"
    read -r -a bucket_list <<< "$buckets"
    run_step generate-seeds --theme "$theme" --count "$count" --buckets "${bucket_list[@]}" \
        --db "$db" --output "$seeds_dir" "${resume_args[@]}"
fi

if ((stage <= 1 && stop_stage >= 1)); then
    echo "Stage 1: prepare voice cases -> $cases_dir"
    run_step prepare-scenarios --seed-batch "$seeds_dir" --output "$cases_dir" "${resume_args[@]}"
fi

if ((stage <= 2 && stop_stage >= 2)); then
    echo "Stage 2: text gate -> $text_output"
    mkdir -p -- "$(dirname -- "$text_output")"
    run_step text-gate "$cases_dir" "$text_output"
fi

if ((stage <= 3 && stop_stage >= 3)); then
    agent_args=(--delegation-mode "$delegation_mode")
    agent_name=GPT-Live
    if [[ -n $qwen_agent_config ]]; then
        agent_args=(--qwen-agent-config "$qwen_agent_config")
        agent_name="Qwen Audio Agent"
    fi
    echo "Stage 3: run $agent_name -> $live_dir"
    cases=("$cases_dir"/*/case.json)
    if [[ -n $case_id ]]; then cases=("$cases_dir/$case_id/case.json"); fi
    if ((${#cases[@]} == 0)); then echo "No prepared cases under $cases_dir" >&2; exit 1; fi
    noise_args=()
    if [[ -n $office_noise_snr_db ]]; then noise_args=(--office-noise-snr-db "$office_noise_snr_db"); fi
    for file in "${cases[@]}"; do
        [[ -f $file ]] || { echo "Missing case: $file" >&2; exit 1; }
        dir=${file%/case.json}
        run_step run-live --pilot "$cases_dir" --case "${dir##*/}" --output "$live_dir" \
            "${agent_args[@]}" "${noise_args[@]}" --timeout "$timeout" \
            --trigger-wait "$trigger_wait" --final-wait "$final_wait"
    done
fi

if ((stage <= 4 && stop_stage >= 4)); then
    echo "Stage 4: transcribe playback under $live_dir"
    recordings=("$live_dir"/*/call.wav)
    if [[ -n $case_id ]]; then recordings=("$live_dir/$case_id/call.wav"); fi
    if ((${#recordings[@]} == 0)); then echo "No call.wav recordings under $live_dir" >&2; exit 1; fi
    for file in "${recordings[@]}"; do
        [[ -f $file ]] || { echo "Missing recording: $file" >&2; exit 1; }
        run_step transcribe-playback "${file%/call.wav}"
    done
fi

if ((stage <= 5 && stop_stage >= 5)); then
    ids=()
    if [[ -n $case_id ]]; then ids=(--task-ids "$case_id"); fi
    run_step score --cases "$cases_dir" --live "$live_dir" --output "$scores_dir" \
        --metrics-config "$metrics_config" "${ids[@]}"
fi
