# Compact benchmark

`compact` is a 100-task frame selected from the V2-repair and three-run
intersection. It keeps one task per source family:

- 70 base tasks;
- 8 `mind_change` tasks and 7 `repetition` tasks;
- 8 `addtask`, 4 `modify` and 3 `cancel` tasks.

The Gaia2 release manifest at `data/realbench/domains/gaia2/manifest.json` records
the ordered Compact selection under `presets.compact`. The SAASR scene
bundle uses the same task IDs.

Run the compact frame with:

```bash
realbench run --benchmark compact --agent-llm gpt-4.1 --user-llm gpt-4.1
```

Use `realbench benchmarks list` to inspect the installed Gaia2 and Compact selections.

For Qwen voice runs, the continuous SAASR worker, all 100 scene YAML mappings,
dialogue JSON and used speaker/noise recordings are published under
[`integrations/saasr/`](../integrations/saasr/README.md). Follow that guide to
install the independent worker environment and generate `runtime.local.json`.
Text runs do not need SAASR. Qwen3-TTS model weights are downloaded separately.

## Three-stage experiment

The required single-stage input is included as
[`data/releases/compact-100-stage1.tar.gz`](../data/releases/compact-100-stage1.tar.gz).
Follow the [input installation guide](../data/releases/README.md) to verify and
extract it, install the shared attachments, and build the three-stage dataset.

Use the archived input bundle from the single-stage Compact experiment. Place
its data root under `data/datasets/compact-100-stage1` or set
`COMPACT_STAGE1_DATA_DIR` to its location. The bundle contains the Gaia2
manifest, task files and assets. The builder matches the source task digest
before applying the checked-in three-stage rewrites.

Compact runs in the checkout share Gaia2's English caller pack at
`data/realbench/domains/gaia2/language/en/pack.yaml`. Each dataset supplies its
own task metadata.

~~~bash
COMPACT_STAGE1_DATA_DIR=/path/to/compact-stage1 \
  SAASR_CONFIG=/path/to/runtime.local.json \
  bash scripts/run_compact_three_stage.sh
~~~

The launcher builds the derived bundle on first use and stores it under
`data/datasets/compact-100-three-stage-v4`. Set `REALBENCH_DATA_DIR` to
use a different output directory. To prepare the bundle separately, run
`uv run python scripts/build_compact_three_stage.py --source PATH`.

Revision `compact-100-three-stage-ascii-v4` splits ten replacement tasks from
the opening requests in the Gaia2 release. Their original scenario IDs appear
under `completed_all_three` in [simple_results.json](../simple_results.json).
The [rewrite table](../scripts/compact_three_stage.tsv) assigns each original
request and its reference events to three stages. The two AddTask variants
deliver their independent added action within the final stage. For voice runs
using the bundled SAASR index, the launcher assigns each replacement the
acoustic scene from its slot.

The derived task text and reference answers use ASCII. The builder applies the
same spellings to names and labels in the environment snapshots and to the
searchable title in the news attachment.

For this three-stage release, `ENV_ASSERTION` also requires correct replies
for stages with an authored mandatory query result or limitation. The check
uses the fixed reference answers and the replies delivered in the same stage.
Use this dataset root for both new runs and `realbench evaluate-trajs` so both
use the same answer key. [Fixed answer points](compact-100-feedback-points.md)
