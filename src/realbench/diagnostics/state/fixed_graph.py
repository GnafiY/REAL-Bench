"""Load pre-authored State graphs for the exact task reference in use."""

import json
from functools import lru_cache
from pathlib import Path

from realbench.diagnostics.intent.io import digest
from realbench.diagnostics.state.models import StateModel
from realbench.utils.utils import DATA_DIR, DEFAULT_DATA_DIR

INDEX_VERSION = "realbench-state-graphs/1"
INDEX_DIRECTORY = Path("realbench/state_graphs")
INDEX_FILES = (
    "gaia2.json",
    "gaia2-compact-stage1.json",
    "gaia2-compact-three-stage.json",
    "gaia2-compact-three-stage-v4.json",
    "gaia2-hidden.json",
)


class FixedGraph(StateModel):
    """A graph snapshot and the request that makes each group of nodes active."""

    graph: dict
    activate_on: dict[str, list[str]]


def reference_key(task):
    """Distinguish identically named tasks with different reference answers."""
    return digest(
        [
            task.scenario.model_dump(
                mode="json", include={"events", "stages", "async_interaction"}
            ),
            task.evaluation_criteria.model_dump(mode="json")
            if task.evaluation_criteria is not None
            else None,
        ]
    )


@lru_cache(maxsize=8)
def _load_index(path, size, modified_ns):
    raw = json.loads(path.read_bytes())
    if raw["version"] != INDEX_VERSION:
        raise ValueError(f"Unsupported State graph index version in {path}")
    return raw["tasks"]


def has_staged_reference(task):
    """Select the fixed graph pipeline for staged Gaia2 tasks."""
    scenario = getattr(task, "scenario", None)
    return getattr(scenario, "version", None) == "scenario-v1" and bool(scenario.stages)


def load_fixed_graph(task):
    """Find an offline graph by reference identity, including for saved runs."""
    if not has_staged_reference(task):
        return None, None
    key = reference_key(task)
    for root in dict.fromkeys([DATA_DIR, DEFAULT_DATA_DIR]):
        for filename in INDEX_FILES:
            path = root / INDEX_DIRECTORY / filename
            if not path.is_file():
                continue
            stat = path.stat()
            row = _load_index(path, stat.st_size, stat.st_mtime_ns).get(task.id)
            if row and row["reference_key"] == key:
                definition = row["definition"]
                return digest(definition), FixedGraph.model_validate(definition)
    return None, None


def delivered_request_id(event):
    """Use the capture layer's completed request marker for graph activation."""
    if event.kind == "user_turn" and not event.metadata.get("incomplete"):
        return event.metadata.get("scenario_input_id")
    return None
