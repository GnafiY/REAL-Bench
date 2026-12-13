# REAL-derived diagnostics in REAL-Bench

For the current metric inventory and the modules selected by the unified
configuration, see [metrics-inventory.md](metrics-inventory.md).

The optional diagnostics suite reports intent fidelity, four execution
scores and unified voice interaction measurements alongside the task's environment
result. State interaction, concise feedback and R03 handoff efficiency are
additional opt-in modules. The execution adapter covers the Gaia2 tasks, including
the 200 request variants in the 1,000-task population, and their three
requests. Agent implementations share the same environment and playback evidence;
only backend-input observation needs an Agent-specific integration.

## Install and run

```bash
UV_FROZEN=1 uv sync --extra gaia2 --extra voice --extra diagnostics --extra dev

realbench run --benchmark none --domain gaia2 --audio-native \
  --audio-native-provider qwen_agent \
  --qwen-agent-config integrations/qwen_audio_agent/config.gaia2.unified.json \
  --saasr-config /path/to/saasr.json \
  --metrics-config examples/real-metrics.unified.yaml --num-tasks 1 --save-to metrics-example
```

Qwen backend observation requires an image containing the updated bridge. Build
it from a clean Qwen checkout:

```bash
python integrations/qwen_audio_agent/build_image.py ../qwen-audio-agent \
  --tag realbench-qwen-agent:local
```

The HPC smoke helper accepts `--metrics-config`. Set diagnostic models in
`config/realbench.env` using the JUDGE role and its diagnostic subroles.

The unified profile also enables R05. After a Qwen voice batch, the runner
uses the selected Qwen image as the base for a fixed ACP backend and measures
result delivery under quiet and caller-speaking conditions. The
`r05` configuration block sets repeats and timing for this batch-level
experiment. Results are stored under `r05` in the run's `results.json` and
are included by `realbench metrics summarize`. See the
[R05 experiment guide](../integrations/qwen_audio_agent/experiments/r05/README.md).

Changing runtime-bound code requires reference verification and sealing through
`realbench gaia2 verify --reference --workers 8 --seal` before a Gaia2 live run.

## Saved runs

```bash
realbench metrics run data/results/metrics-example \
  --config examples/real-metrics.unified.yaml --dry-run
realbench metrics run data/results/metrics-example \
  --config examples/real-metrics.unified.yaml --only intent,execution,voice
realbench metrics summarize data/results/metrics-example
realbench metrics export data/results/metrics-example --output metrics.json
```

`run` resumes successful cached requests and evaluates missing/error results.
`--dry-run`, `summarize` and `export` make no model calls. Concurrency bounds the
number of independently graded saved calls. Request budgets apply per call to
diagnostics other than `state_interaction`. Online and saved-evidence State
interpretation have no request-count cap; their actual requests are still counted.
The unified configuration uses `state_management: grounding` to compute
**Groundedness** from sealed evidence. Text uses delivered messages. Speech uses
played replies grouped from transcript fragments, with evidence limited to what
was available to the speaking component before the reply began. New runs and
saved-evidence rescoring share this path. The forward rate is null in this mode.

A reply scores 1 when all its substantive claims are supported and 0 when a
claim is unsupported or contradicted. `grounding.consistent_rate` averages these
binary scores. Replies without substantive claims are marked not applicable.
Unassessable replies have no score. `grounding.coverage` divides the number of
decided replies by the total of decided and unassessable replies. Both rates
use task-equal averaging across a batch. Historical results retain their
original metric versions and denominators.

Select `state_management: window_graph` to compute both State metrics.
State progressivity uses changes supported by the recorded events. The
interpreter uses the visible dialogue for short replies and returns an empty
interpretation for fragments with no usable state content. A window with no
state change can count as stagnant. Missing required evidence and failed
interpretation requests can still make a window unscorable.
Delivering a concrete answer advances an open communication item. Grounding
compares the reported facts with the visible evidence. Actions such as sending
an email still need the observed result or application state to complete their
action item.
Different configurations/code produce separate content-addressed profiles;
reports group different profiles instead of pooling them. The latest sidecar
is displayed by `realbench view`, including offline evaluations.

Evidence is stored under `artifacts/task_<id>/sim_<id>/diagnostics/evidence/`.
It includes actual user input, backend submissions, original/bound tool arguments,
results, phase-state snapshots and delivered audio timelines. Its manifest checks
file hashes. Scores and model request records are in `evaluations/<profile>/`.
Model response replay validates content hashes; changing input or policy invalidates
its cache. No Agent operation is repeated to obtain a diagnostic score.
State writes scores and evaluation details in `state_interaction.json`.
Groundedness records a verdict and score for each Agent reply. Graph scoring also records
window events and progress. The online worker publishes its progress in `status.json` and
keeps compact judge responses in its request cache. Full events and tool payloads
are available in the evidence directory.

Historical calls lacking this evidence are reported as unavailable. They are not
assigned guessed state snapshots or backend messages.

R03 is enabled by the unified configuration. Each confirmed, noninternal
`prompt` or `steer` is one sample. The Judge labels useful segments in the
actual payload using conversation completed before the handoff and, for
steering, previously delivered payloads in the same backend session. The
`o200k_base` tokenizer counts the full original text and the marked tokens.
New Qwen evidence includes local handoff timestamps. Older runs can recover
them from the saved protocol trace. When context cannot be aligned, the
token count remains available and the usefulness ratio is null.

`r03.json` in the evaluation directory stores per-handoff scores, statuses
and coverage. The batch report averages usefulness ratios over scored
handoffs and token counts over countable handoffs, independently for prompt
and steer. To recompute R03 alone, run:

```bash
realbench metrics run data/results/metrics-example \
  --config examples/real-metrics.unified.yaml --only r03
```

## Score definitions

For staged calls, Intent compares each stage's delivered user requirements
with top-level backend task messages submitted during that stage. The Qwen bridge
records the stage at submission and preserves it when acceptance arrives. Each
stage has its own chronological inputs, independent GT and prediction extraction,
and bidirectional judgments against the opposite raw text. Earlier-stage context
can resolve references in the current messages. The same pipeline scores
unstaged calls as one unit.

Results contain Precision, Recall, F1 and directional item explanations. A staged
call averages the scores of stages with backend submissions and reports the numbers
of scored and unforwarded stages. Confirmed absence of a backend submission leaves
that stage, or an entire call with no submissions, `not_applicable`. Missing stage
evidence or an unreached stage leaves the call score unavailable and preserves the
other stage scores. Stage artifacts are stored under `intent/stages/<stage>/`.
Saved whole-call results keep their original scores. Regrading a staged call
requires evidence recorded with stage tracking.

The benchmark summary exposes one Intent F1
(Macro F1), with Precision and Recall in the diagnostic details. Extraction
records supported requirements at the precision expressed in the source. The
judge checks those requirements against the other text, with unsupported items
counted as missing or extra and altered requirements counted as changed. Batch
Precision/Recall and Macro F1 give each task equal weight after averaging its
trials. Macro F1 averages task F1 values; it is not recomputed from averaged
Precision/Recall. Exact-complete match and micro F1 are retired. Coverage belongs
to evaluation logs.

### Duplicate delegations (intent v2 legacy)

The following section describes the historical `realbench-real-intent/2` pipeline.
Current scoring uses `realbench-real-intent/4`. Historical v2 records retain their
frozen repetition judgments when read.

User extraction merges repeated emphasis while retaining explicitly requested
repetitions. Backend extraction retains independently issued goals even when
their business content is identical. Restated `final_asr`/`objective` fields,
history and supplementary updates do not automatically add an execution request.
Every backend goal, including conditional goals, carries external
`evidence[{path, source_id, quote}]`. These annotations do not add scoring facts.

After the ordinary bidirectional checks, one additional call to the configured
`evaluation` model inspects the complete prediction and both delivered message
streams. It identifies equivalent independent goals, the requested occurrence
count, excess goals and original-source evidence. Object identity, parameters,
conditions, time anchors and dependencies are compared together. Unknown
provenance/counts remain uncertain. No GT JSON or application state is supplied
to this check, and prediction extraction still cannot see user-side evidence.

For confirmed excess goals, matched facts whose **entire** `source_paths` belong
to that goal become `extra`, with reason `duplicate_delegation`. Existing
`extra`, `changed`, `ignored` and `uncertain` judgments retain their status.
Shared entities and cross-goal/global facts keep their original judgments.
Precision uses the final fact counts; Recall retains the original forward check;
F1 is recomputed. No second penalty multiplier is applied. A failed or uncertain
duplicate check leaves final Precision/F1 null while preserving content scores
and any known Recall. Empty predictions require no duplicate model call.

The intent directory additionally stores `evaluation.content.json` (base verdict)
and `repetition.json` (duplicate groups, citations, state and requests).
`evaluation.json` embeds their frozen records and deterministic fact adjustments,
and scoring verifies reconstruction and hashes before accepting a result.
`scores.json` and `realbench view` show both content and final Precision, excess goals,
citations and affected facts. Summaries pool final counts and report duplicate
check coverage. Different intent versions are reported separately.

Inputs, rules, model parameters and versions determine cache identity; retries
reuse completed extraction and content checks. Each nonempty prediction normally
adds one model request, with at most one format repair under the same budget.
Old evaluations remain intact. Regrading requires original backend messages:
goals merged by an older extraction cannot be recovered from its JSON alone.

Run the fixed live judge acceptance cases and optionally a saved whole call:

```bash
UV_FROZEN=1 uv run python scripts/validate_intent_repetition.py \
  --env-file /path/to/private/config.env \
  --saved-evidence /path/to/diagnostics/evidence \
  --duplicate-saved \
  --output data/simulations/intent-repetition-validation
```

This command calls grading models only and never runs the evaluated Agent or
business tools. It keeps evidence copies and semantic acceptance results in the
specified directory. Programmatic frozen-verdict tests remain key-free.
`--duplicate-saved` grades a separate copy with the last accepted prompt repeated
under a new task/session; it never alters the collected source. `--case NAME`
selects individual acceptance cases for recovery or inspection.

Unreleased requests appear in stage coverage. Confirmed absence of backend
submissions and absence of a backend boundary are `not_applicable`. Missing or
unconfirmed messages are `unavailable`.
GT is marked `generated_draft`, with semantic coverage `not_checked` until reviewed.

Delivered scenario requests take their stage from a unique recorded request
event ID when that stage has started. This identity takes precedence over a
group's first tick, which may be leading silence. Feedback applies the same
normalization to historical inputs before inserting management-request windows.
It does not change stage start times, delivery completeness or request text,
and does not manufacture an input for an unreleased request. Unknown IDs retain
their existing timeline-based membership.

Execution evaluates business WRITE attempts. Tool choice is one-to-one F1;
parameters use all reference checker units; order uses projected dependency edges
and actual call-start times; effects use executing app states after each operation.
WRITE attempts are matched across the complete trial. The stage active at call
start is descriptive context, not a restriction on which requirement the call can
satisfy. Later corrections can match earlier requirements; missing or conflicting
stage labels do not invalidate otherwise usable execution evidence. Results record
execution stages separately from matched requirement stages.
Explicit object-ID references can narrow tied optimal assignments when one endpoint
is uniquely matched and its actual recorded receipt identifies the other. This
retains the original maximum-cardinality/parameter-match objective and one-to-one
assignment; it never chooses based on desirable order, effect scores, stage proximity
or a new judge. Conflicting hints retain the baseline candidates and are reported.
Without sufficient object evidence, ambiguous matches remain ambiguous. Calendar
preservation checks use uniquely matched actual source calls even if completed late;
the source request's stage does not constrain the old call's execution stage.
Reference arguments may also bind to actual environment-event receipts sealed from
the same trial journal. Event ID, tool name, success and earlier execution must be
verified; duplicate or absent evidence remains uncertain. A complete observed journal
without the prerequisite means it was not performed. Oracle replay results never
substitute for actual receipts. Saved rescoring can enrich old evidence from its
original matching trajectory without rewriting its manifest.
Parameter comparison applies a tool-specific equivalence allowlist from
`execution/realbench_extensions.json`: omitted/null email attachments mean an empty
list, known mail-folder names are case-insensitive, contact creation defaults
gender/status to `Unknown`, and `rt/wt/at/xt` are explicit spellings of text
file modes. Nullable recipient/CC/attendee collections use their documented
empty-list defaults. A missing reference field still stays unspecified; this
does not equate null and empty values across arbitrary tools. Raw values remain
in checks, with `tool_argument_equivalence` and normalized comparison fields.
Calendar attendee membership uses the shared, reviewed per-event catalog
`domains/gaia2/calendar_attendee_rules.json` for empty/null/omitted oracle lists:
unspecified membership is unconstrained, explicitly empty lists remain empty,
solo/exclusion constraints retain their respective scope, and existing events
preserve the actual identified prior list. Initial restoration uses reviewed
snapshot membership. These checks apply to parameters, stored effects and ENV
goals. Missing prior-event evidence is unavailable. Task request and argument
hashes prevent silent reuse after source edits. Other lists retain complete
unordered membership comparison. Native null/omission still means `[]`; this
technical default by itself does not imply a task requirement.
For Messages/Chats group creation, member comparison also ignores the exact
`current_user_id` recorded in that call's own app before-frame. It preserves
the tool's minimum input length, retains every other member and records the
identity source. Missing identity evidence retains strict comparison; contact
names, other apps and initial/final snapshots do not substitute for it. Explicit
reference ID bindings reuse this rule after resolution. Adding/removing a
participant and group-title/effect checks retain their existing behavior.
Effects also decode known serialized contact enums in copied state values;
serialized enum names are not accepted as new API argument spellings.
Equal call-start timestamps can be ordered by the same trial's serial Gaia2
tool journal. Journal entries must match calls uniquely by ID, tool name and
normalized arguments, with valid increasing sequence numbers. New evidence
seals these numbers; saved-run rescoring can recover them from the matching
trajectory without changing its sealed evidence. Missing timestamps, missing
or ambiguous sequences, and different trial scopes remain unknown. Distinct
timestamps retain priority, and all equally optimal pairings must still agree.
When multiple equally optimal calls can match a reference operation, effects
check every candidate using its own state transition and parameter verdicts.
If all candidates succeed or all fail, the effect is definite. Different
outcomes or unavailable evidence retain an interval; a possible unmatched
operation counts as failure. Candidate checks and their actual call IDs are
saved in the effect unit. This does not choose a pairing for parameter or order
scoring, and duplicate calls still affect tool precision.
Later authorized mutations do not erase a completed intermediate effect. Weights
are 25/35/10/30. N/A dimensions redistribute weights; unknown units retain their
weight as an interval. Pure query tasks use binary whole-task answer effects.
For current Gaia2 runs, necessary spoken feedback is evaluated by
`conciseness.required_coverage` when that module is selected; it is not
automatically part of the environment reward.

Reference data describes one solution path. These execution scores measure the
relation to that path and do not redefine REAL-Bench outcome correctness. The original
reward remains visible even when a different valid trajectory scores differently.

Execution version 2 scores `parameters` with policy `realbench-parameter-fields/1`.
Each existing semantic group expands into its required fields, using the same
independent field verdicts as parameter F1. Hard checks retain their existing
rules; missing operations fail each required field, and unknown evidence keeps
its weight in the score interval. Candidate-specific field judgments are not
reused across ambiguous matches. This adds no model requests and retains the
35% parameter weight. Matching, call EM, effects and parameter F1 keep their own
existing definitions. Summaries separate the old and new parameter policies.

New source-classified recordings report 12 metrics under `voice_interaction`,
using `realbench-voice-interaction/5`: mean/P90 response latency, response rate, mean
yield latency, yield rate, interruption event/turn rates, speech overlap,
on-time rate and three selectivity rates. Ordinary means and rates give tasks
equal weight after averaging their trials. P90 uses task/trial-weighted latency
samples. On-time means response delay < 2.75 seconds, independent of tools;
yield confirmation requires one second of silence without a timeliness deadline.
See [interaction-metrics.md](interaction-metrics.md) for exact definitions.

Scoring reports unavailable when classified media evidence is missing.

`metrics.outcome.mean_user_turns_on_success` measures the formal user turns
in a full successful Gaia2 call. It reads `evaluation_log.counts.formal_turns`
from each trial's Voice result and uses its final environment assertion for
success. The summary averages successful trials with a usable count within
each task, then weights tasks equally. The value is null when no successful
trial has a usable count. `evaluation_log.user_turns` reports how many
successful trials had a count and the total number of successful trials.
Saved Voice results with the count can be summarized directly.

Infrastructure and caller errors retain diagnostic detail but do not enter
headline valid-sample aggregates. A model failure with complete evidence remains
a measured failure. Missing data is explicit; it is never silently zero/full credit.

## Extending Agents and domains

An Agent may implement the optional `DiagnosticEvidenceSource` protocol. Return
`status` (`complete`, `unavailable`, `not_applicable`), a reason and typed
`backend_inputs`. Record actual accepted top-level `prompt`/`steer` messages and
logical `submit`/`update` records separately. Mark internal child delegation as
`internal=true`. Do not generate a new task representation just for evaluation.
Qwen implements this at its original BackendPort/ACP boundaries.

A domain implements `DomainExecutionAdapter`, using the common operation/state
records. It supplies business tool metadata, reference actions/dependencies,
parameter rules and state-effect validators. This version implements Gaia2;
other domains explicitly report the execution adapter as not applicable.

## Offline validation

```bash
realbench metrics coverage --output coverage.json
realbench metrics verify-gaia2 --workers 8 --output /path/to/new-reference-report
UV_FROZEN=1 uv run pytest tests/test_diagnostics
```

The coverage command inventories every referenced business tool, nonempty field
and effect handler. Reference validation uses real native tools and the existing
strict replay verifier, with state capture enabled. It does not call a model;
unresolved semantic checks and timing ties remain unknown. Validation fixtures
and model ability scores are separate.

Source revisions, licenses and upstream file hashes are shipped in
`realbench/diagnostics/SOURCE.json`. The independent metric versions are
`realbench-real-intent/4`, `realbench-real-execution/2`, and, for new source-classified voice
records, `realbench-voice-interaction/5`. Duplicate delegation checking was a legacy
REAL-Bench extension (`realbench-intent-repetition/1`).
The pinned original REAL source provenance remains in `SOURCE.json`.

Implementation test results and the real frontend authentication limitation are
recorded in [validation](real-metrics-validation.md).
