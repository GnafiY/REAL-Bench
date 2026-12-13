"""Standard realbench environment and task loaders for imported Gaia2 scenarios."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from realbench.data_model.tasks import Task
from realbench.domains.gaia2.compact_replies import (
    COMPACT_SUPPORTED_REVISIONS,
    check_replies,
    load_reply_stages,
)
from realbench.domains.gaia2.utils import GAIA2_DATA_DIR, read_snapshot, resolve_assets
from realbench.environment.environment import Environment
from realbench.environment.scenario import ScenarioRuntime

POLICY = """You are the user's personal assistant. Use the available application
tools to carry out the request. Preserve all supplied dates, quantities and
conditions. Ask when needed information is genuinely missing; do not invent it.
The authoritative date and time are supplied by System__get_current_time in UTC,
not the host computer's date. Calendar weeks start on Monday. When monitoring
future updates, use System__wait_for_notification and check application data again.
Read notifications with System__get_notifications. These tools do not pause the
conversation. Ask the user for approval when required by native permissions.
Use the conversation channel to respond directly to the user. Progress updates
must not claim that unfinished operations succeeded.
"""


class Gaia2Environment(Environment):
    """A domain environment; orchestration and evaluation remain shared."""

    supports_qwen_agent = True

    def __init__(
        self,
        task: Task,
        root: Path,
        *,
        semantic_scoring=None,
        stage_control=True,
        runtime_mode="online",
        recorded_simulation=None,
    ):
        from realbench.persistent_tasks.availability import reject_retired_task

        reject_retired_task(task)
        from realbench.domains.gaia2.tools import Gaia2Tools

        self.task = task
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        spec = task.scenario
        if spec is None:
            raise ValueError("Gaia2 task has no scenario configuration")
        if runtime_mode not in {"online", "reference", "replay"}:
            raise ValueError("Unknown Gaia2 runtime mode")
        self.runtime_mode = runtime_mode
        reply_stages = (
            load_reply_stages(task, self.root, manifest)
            if recorded_simulation is not None
            and runtime_mode == "replay"
            and manifest.get("revision") in COMPACT_SUPPORTED_REVISIONS
            else ()
        )
        self.stage_control = stage_control and not task.id.startswith("hidden_")
        managed = set()
        from realbench.domains.gaia2.interaction_variants import variant_for

        variant = variant_for(task)
        if variant is not None:
            managed.add(variant.request_id())
        if stage_control and len(spec.stages) > 1:
            from realbench.orchestrator.scenario_stages import stage_requests

            managed |= {event.id for event in stage_requests(spec)[1:]}
        self.scenario_runtime = ScenarioRuntime(
            spec, self._environment_operation, managed_user_events=managed
        )
        tools = Gaia2Tools(
            read_snapshot(spec.snapshot, self.root, verify_digest=False),
            assets=resolve_assets(self.root, manifest),
            clock=self.scenario_runtime,
        )
        tools.semantic_scoring = semantic_scoring
        if reply_stages:
            tools.reply_assertion = partial(
                check_replies, recorded_simulation, reply_stages, semantic_scoring
            )
        tools.calendar_attendee_task = task
        from realbench.domains.gaia2.tools import location_aliases, normalize_arguments

        aliases = location_aliases(tools.source_snapshot)
        self.scenario_runtime.argument_normalizer = (
            lambda name, arguments: normalize_arguments(name, arguments, aliases)
        )
        if semantic_scoring is not None and semantic_scoring.scorer.value == "semantic":
            from realbench.data_model.message import AssistantMessage
            from realbench.evaluator.evaluator_communicate import CommunicateEvaluator

            def match_text(actual, expected):
                checks = CommunicateEvaluator.evaluate_communicate_info(
                    [AssistantMessage(role="assistant", content=actual)],
                    [expected],
                    scoring=semantic_scoring,
                )
                return checks[0].met

            self.scenario_runtime.semantic_matcher = match_text
        if runtime_mode == "online":
            from realbench.domains.gaia2.replies import ActualMailReplies
            from realbench.domains.gaia2.tools import json_value

            def lookup_mail(identifier):
                for folder in tools.apps["Emails"].folders.values():
                    try:
                        return json_value(folder.get_email_by_id(identifier))
                    except (KeyError, ValueError, IndexError):
                        continue
                raise ValueError(
                    "Successful outgoing email is missing from application state"
                )

            runtime = self.scenario_runtime
            runtime.event_triggers = ActualMailReplies(runtime, lookup_mail)
            # Only retain oracle speech matching for events that still need it.
            runtime._needed_anchors = {
                p
                for e in spec.events
                if e.kind != "reference"
                and e.id not in managed
                and e.id not in runtime.event_triggers.managed
                for p in e.dependencies
            }
            for _ in spec.events:
                before = set(runtime._needed_anchors)
                runtime._needed_anchors.update(
                    p for e in spec.events if e.id in before for p in e.dependencies
                )
                if before == runtime._needed_anchors:
                    break
        date = datetime.fromtimestamp(spec.start_time, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S %A UTC"
        )
        super().__init__(
            "gaia2",
            POLICY
            + f"\nThe scenario starts at {date}. Interpret relative dates against this scenario clock.\n",
            tools=tools,
        )

    def _environment_operation(self, name, arguments):
        return self.tools.execute(name, arguments)

    def close(self):
        """Release the trial's scheduler and owned filesystem."""
        super().close()
        self.tools.close()

    def evaluation_kwargs(self):
        """Replay the same task, resource root and semantic scoring profile."""
        return {
            "task": self.task,
            "root": self.root,
            "semantic_scoring": self.tools.semantic_scoring,
            "stage_control": self.stage_control,
            "runtime_mode": "replay",
        }


def get_environment(
    db=None,
    user_db=None,
    solo_mode=False,
    *,
    task=None,
    root=GAIA2_DATA_DIR,
    semantic_scoring=None,
    allow_unverified=False,
    allow_stale_runtime=False,
    stage_control=True,
    runtime_mode="online",
    recorded_simulation=None,
):
    """Construct one isolated environment through the normal domain registry.

    The legacy allow_unverified and allow_stale_runtime arguments are accepted
    for callers using the previous interface.
    """
    if solo_mode:
        raise ValueError("Solo mode not supported for gaia2")
    if db is not None or user_db is not None:
        raise ValueError("Gaia2 initial state is selected by its pinned task snapshot")
    if task is None:
        task = get_tasks(root=root)[0]
    return Gaia2Environment(
        task,
        Path(root),
        semantic_scoring=semantic_scoring,
        stage_control=stage_control,
        runtime_mode=runtime_mode,
        recorded_simulation=recorded_simulation,
    )


def get_tasks(
    task_split_name=None, *, root=GAIA2_DATA_DIR, include_interaction_variants=True
) -> list[Task]:
    """Load converted native tasks; no Parquet dependency is needed at runtime."""
    path = Path(root) / "tasks.json"
    if not path.exists():
        raise FileNotFoundError("Import Gaia2 first with 'realbench gaia2 import'")
    tasks = [Task.model_validate(value) for value in json.loads(path.read_text())]
    from realbench.persistent_tasks.availability import reject_retired_task

    for task in tasks:
        reject_retired_task(task)
    variants_path = Path(root) / "interaction_variants.json"
    if include_interaction_variants and variants_path.exists():
        variants = json.loads(variants_path.read_text())
        if not isinstance(variants, list):
            raise ValueError("Gaia2 interaction_variants.json must contain a list")
        base = {task.id: task for task in tasks}
        for raw in variants:
            source_id = raw.get("source_task_id")
            source = base.get(source_id)
            if source is None:
                raise ValueError(
                    f"Unknown interaction variant source task: {source_id}"
                )
            from realbench.domains.gaia2.interaction_variants import (
                InteractionVariant,
                apply_variant,
            )

            tasks.append(apply_variant(source, InteractionVariant.model_validate(raw)))
        if len({task.id for task in tasks}) != len(tasks):
            raise ValueError("Duplicate Gaia2 interaction variant task ID")
    if task_split_name is None:
        return tasks
    splits = get_tasks_split(
        root=root, include_interaction_variants=include_interaction_variants
    )
    if task_split_name not in splits:
        raise ValueError(f"Unknown Gaia2 split {task_split_name}")
    selected = set(splits[task_split_name])
    return [task for task in tasks if task.id in selected]


def get_tasks_split(*, root=GAIA2_DATA_DIR, include_interaction_variants=True):
    """Expose base and five capability subsets through standard task selection."""
    result = json.loads((Path(root) / "split_tasks.json").read_text())
    variants_path = Path(root) / "interaction_variants.json"
    if include_interaction_variants and variants_path.exists():
        variants = json.loads(variants_path.read_text())
        for kind in ("addtask", "modify", "cancel"):
            result[kind] = [
                row["id"] for row in variants if row.get("variant_type") == kind
            ]
        result["all"] = result.get("all", []) + [row["id"] for row in variants]
    return result
