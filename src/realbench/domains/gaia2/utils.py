"""Content-addressed Gaia2 inputs and isolated runtime resource locations."""

import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from realbench.utils.utils import DATA_DIR

GAIA2_DATA_DIR = Path(DATA_DIR) / "realbench" / "domains" / "gaia2"
GAIA2_TASKS_PATH = GAIA2_DATA_DIR / "tasks.json"
GAIA2_VERSION = "gaia2-realbench-v1"


def resolve_assets(root: Path, manifest: dict) -> Path:
    """Resolve release assets relative to the dataset and read old absolute paths."""
    return (root / manifest["assets"]).resolve()


@lru_cache(maxsize=8)
def _task_artifact_index(path: str, size: int, modified_ns: int, expected: str):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Gaia2 task artifact differs from its sealed manifest")
    payload = json.loads(raw)
    records = {task["id"]: task for task in payload}
    if len(records) != len(payload):
        raise ValueError("Duplicate Gaia2 task identifiers in sealed artifact")
    digests = {
        task_id: hashlib.sha256(canonical_json(task)).hexdigest()
        for task_id, task in records.items()
    }
    return digests, records


@lru_cache(maxsize=8)
def _interaction_variant_index(
    path: str, size: int, modified_ns: int, expected: str | None
):
    """Cache published interaction records for repeated derived-task checks."""
    raw = Path(path).read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Gaia2 interaction variants differ from the release manifest")
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("Gaia2 interaction_variants.json must contain a list")
    return {canonical_json(row): row for row in payload}


def verify_task_artifact(root: Path, task=None) -> None:
    """Check task bytes and optional task identity for authoring or archive validation."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    files = manifest.get("files", {})
    path = (root / "tasks.json").resolve()
    stat = path.stat()
    digests, records = _task_artifact_index(
        str(path),
        stat.st_size,
        stat.st_mtime_ns,
        files.get("tasks.json") or manifest["tasks_sha256"],
    )
    if task is not None:
        from realbench.domains.gaia2.interaction_variants import (
            apply_variant,
            variant_for,
        )

        variant = variant_for(task)
        # A derived release can seal the complete variant directly in tasks.json.
        if variant is not None and task.id not in records:
            from realbench.data_model.tasks import Task

            variants_path = root / "interaction_variants.json"
            variants_stat = variants_path.stat()
            published = _interaction_variant_index(
                str(variants_path.resolve()),
                variants_stat.st_size,
                variants_stat.st_mtime_ns,
                files.get("interaction_variants.json"),
            )
            if canonical_json(task.scenario.async_interaction) not in published:
                raise ValueError("Interaction variant is absent from its delta dataset")

            source = records.get(variant.source_task_id)
            if source is None:
                raise ValueError(
                    f"Interaction variant source is absent from sealed task artifact: "
                    f"{variant.source_task_id}"
                )
            if not files and variant.source_sha256 is not None:
                from realbench.diagnostics.intent.io import digest

                if (
                    digest(Task.model_validate(source).model_dump(mode="json"))
                    != variant.source_sha256
                ):
                    raise ValueError(
                        f"Interaction variant source changed: {variant.id}"
                    )
            expected = apply_variant(Task.model_validate(source), variant)
            if expected != task:
                raise ValueError("Interaction variant differs from its source view")
            return
    if (
        task is not None
        and digests.get(task.id)
        != hashlib.sha256(canonical_json(task.model_dump(mode="json"))).hexdigest()
    ):
        raise ValueError("Gaia2 task differs from the sealed task definition")


def runtime_digest() -> str:
    """Pin the imported applications and shared execution/scoring semantics."""
    package = Path(__file__).resolve().parents[2]
    paths = list(Path(__file__).parent.rglob("*.py"))
    paths.append(Path(__file__).with_name("calendar_attendee_rules.json"))
    paths.extend(
        package / relative
        for relative in [
            "data_model/scenario.py",
            "data_model/dynamic_followup.py",
            "data_model/diagnostics.py",
            "diagnostics/collect.py",
            "diagnostics/conciseness/fixed.py",
            "diagnostics/state/fixed_graph.py",
            "agent/discrete_time_audio_native_agent.py",
            "voice/audio_native/audio_converter.py",
            "voice/audio_native/async_loop.py",
            "voice/audio_native/tick_result.py",
            "utils/transcript/live.py",
            "utils/transcript/views.py",
            "utils/transcript/audio_text.py",
            "data_model/transcript.py",
            "data_model/tasks.py",
            "data_model/message.py",
            "data_model/simulation.py",
            "runner/simulation.py",
            "persistent_tasks/core/models.py",
            "persistent_tasks/core/observation.py",
            "environment/environment.py",
            "environment/scenario.py",
            "environment/replay.py",
            "environment/execution.py",
            "orchestrator/scenario_stages.py",
            "evaluator/scenario_series.py",
            "evaluator/outcome.py",
            "orchestrator/orchestrator.py",
            "orchestrator/full_duplex_orchestrator.py",
            "evaluator/evaluator.py",
            "evaluator/evaluator_base.py",
            "evaluator/evaluator_communicate.py",
            "user/user_simulator.py",
            "user/user_simulator_streaming.py",
            "user/dynamic_followup.py",
            "user/grounding.py",
            "voice/qwen_asr.py",
            "data_model/asr.py",
            "user/asr_hotwords.py",
        ]
    )
    # Include extracted modules and provider contracts, not just their callers.
    for relative in (
        "persistent_tasks/core",
        "persistent_tasks/adapters",
    ):
        paths.extend((package / relative).glob("*.py"))
    paths.extend(
        package / relative
        for relative in (
            "persistent_tasks/availability.py",
            "utils/transcript/generated.py",
        )
    )
    paths.extend(
        path
        for path in (package / "adapters").rglob("*.py")
        if not path.name.startswith("test_")
    )
    paths.append(package / "data_model/user_simulation.py")
    digest = hashlib.sha256(GAIA2_VERSION.encode())
    from realbench.config import (
        DEFAULT_QWEN_AGENT_BACKEND_EVENT_QUEUE_SIZE,
        DEFAULT_SCENARIO_DRAIN_SECONDS,
        DEFAULT_SCENARIO_EVIDENCE_CHARS,
        DEFAULT_SCENARIO_NOTIFICATION_WAIT_SECONDS,
        DEFAULT_SCENARIO_POLL_SECONDS,
        DEFAULT_SCENARIO_STATE_MATCH_LIMIT,
        DEFAULT_USER_CANDIDATE_RETRIES,
    )

    digest.update(
        canonical_json(
            [
                DEFAULT_SCENARIO_POLL_SECONDS,
                DEFAULT_SCENARIO_DRAIN_SECONDS,
                DEFAULT_SCENARIO_NOTIFICATION_WAIT_SECONDS,
                DEFAULT_SCENARIO_EVIDENCE_CHARS,
                DEFAULT_SCENARIO_STATE_MATCH_LIMIT,
                DEFAULT_USER_CANDIDATE_RETRIES,
                DEFAULT_QWEN_AGENT_BACKEND_EVENT_QUEUE_SIZE,
            ]
        )
    )
    for path in sorted(set(paths)):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical_json(value) -> bytes:
    """Serialize source artifacts reproducibly, independent of key order."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def read_snapshot(
    digest: str, root: Path = GAIA2_DATA_DIR, *, verify_digest: bool = True
) -> list[dict]:
    """Load a snapshot by its identifier, with optional content verification."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid Gaia2 snapshot digest")
    raw = gzip.decompress((root / "snapshots" / f"{digest}.json.gz").read_bytes())
    if verify_digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Gaia2 snapshot content differs from its recorded hash")
    return json.loads(raw)
