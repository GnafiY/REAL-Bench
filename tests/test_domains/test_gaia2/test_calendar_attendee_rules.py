"""Task instructions, not empty oracle defaults, determine calendar membership."""

import copy
import json
from types import SimpleNamespace

import pytest

from realbench.data_model.diagnostics import DiagnosticEvidence, OperationEvidence
from realbench.data_model.tasks import Task
from realbench.diagnostics.execution.gaia2 import Gaia2ExecutionAdapter
from realbench.domains.gaia2 import scoring
from realbench.domains.gaia2.calendar_attendees import (
    CalendarAttendeeEvidenceError,
    CalendarAttendeeRules,
    _catalog,
)
from realbench.domains.gaia2.utils import GAIA2_DATA_DIR
from realbench.domains.gaia2.vendor.apps.calendar import CalendarApp


@pytest.fixture(scope="module")
def tasks():
    return {
        row["id"]: Task.model_validate(row)
        for row in json.loads((GAIA2_DATA_DIR / "tasks.json").read_text())
    }


def task_for(tasks, prefix):
    return next(
        t for t in tasks.values() if t.id.startswith(prefix + "_") and "__" not in t.id
    )


def reference(task, event_id=None):
    return next(
        e
        for e in task.scenario.events
        if e.tool == "Calendar__add_calendar_event"
        and (e.id == event_id if event_id else not e.arguments.get("attendees"))
    )


def test_catalog_covers_every_empty_null_and_omitted_creation_and_validates_sources(
    tasks,
):
    reviewed = set()
    for task_id, row in _catalog()["tasks"].items():
        policy = CalendarAttendeeRules(tasks[task_id])
        for event_id in row["rules"]:
            rule = policy.rule(event_id)
            assert rule is not None
            if rule["mode"] == "preserve":
                assert rule.get("origin") and "origins" not in rule
                assert rule["origin"]["event_id"] in policy.events
            if rule["mode"] == "exact":
                assert rule["origin_initial_id"]
            reviewed.add((task_id, event_id))
    expected = {
        (t.id, e.id)
        for t in tasks.values()
        for e in t.scenario.events
        if e.kind == "reference"
        and e.tool == "Calendar__add_calendar_event"
        and e.arguments.get("attendees") in (None, [])
    }
    assert reviewed == expected
    assert len(reviewed) == 926


@pytest.mark.parametrize(
    "prefix,event_id,members,passed",
    [
        ("0042", None, ["Karel"], True),
        ("0058", None, ["A contact"], True),
        ("0082", "series_s1_add_sunday_morning", [], True),
        ("0082", "series_s1_add_sunday_morning", None, True),
        ("0082", "series_s1_add_sunday_morning", ["Aurélien LaFleur"], False),
        ("0197", "series_s2_cal", ["Guest"], False),
        ("0144", "series_s2_create", ["Matěj Nováček"], True),
        ("0144", "series_s2_create", ["Guest"], False),
        ("0286", "series_s2_2", ["An unspecified other contact"], True),
        ("0286", "series_s2_2", ["Vigdis Rasmussen"], False),
        ("0215", "series_s1_add_lecture", [], True),
        ("0215", "series_s1_add_lecture", ["Guest"], False),
        ("0889", None, ["Kaida Nishikawa"], False),
        ("0892", None, ["Akira Kübler"], False),
        ("0892", None, ["Owner"], True),
        ("0809", "series_s2_followup", ["Guest"], True),
    ],
)
def test_different_source_requirements_have_different_membership_checks(
    tasks, prefix, event_id, members, passed
):
    task = task_for(tasks, prefix)
    if prefix == "0809":
        # The later Showing Follow-up has no attendee requirement; the earlier
        # pickup check explicitly names two people and retains strict scoring.
        event = next(
            e
            for e in task.scenario.events
            if e.tool == "Calendar__add_calendar_event"
            and not e.arguments.get("attendees")
            and "Showing" in e.arguments["title"]
        )
    else:
        event = reference(task, event_id)
    assert CalendarAttendeeRules(task).check(event.id, members)["passed"] is passed


@pytest.mark.parametrize("members", ["Guest", {}, [None], [1]])
def test_unspecified_list_still_requires_the_native_type(tasks, members):
    task = task_for(tasks, "0042")
    assert (
        CalendarAttendeeRules(task).check(reference(task).id, members)["passed"]
        is False
    )


def test_nonempty_reference_and_unreviewed_tasks_keep_the_existing_strict_checks(tasks):
    task = task_for(tasks, "0240")
    assert (
        CalendarAttendeeRules(task).check(reference(task, "series_s1_add_lunch").id, [])
        is None
    )


def test_changed_source_does_not_silently_reuse_an_old_review(tasks):
    task = task_for(tasks, "0042").model_copy(deep=True)
    event = reference(task)
    policy = CalendarAttendeeRules(task)
    policy.stages[event.id].request += " Do not add any attendees."
    with pytest.raises(ValueError, match="review differs"):
        policy.check(event.id, ["Guest"])


def test_preserve_uses_the_one_actual_prior_event_not_the_reference_empty_list(tasks):
    task = task_for(tasks, "0454")
    event_id = "series_s1_2"
    rule = CalendarAttendeeRules(task).rule(event_id)
    origin = rule["origin"]
    earlier = {
        "id": "earlier",
        "name": "Calendar__add_calendar_event",
        "time": 1,
        "stage": 0,
        "args": {
            k: v
            for k, v in origin.items()
            if k in {"title", "start_datetime", "end_datetime"}
        }
        | {"attendees": ["Actual guest"]},
    }
    unrelated = copy.deepcopy(earlier)
    unrelated.update(id="another-day")
    unrelated["args"]["start_datetime"] = "2024-10-20 11:00:00"
    unrelated["args"]["attendees"] = ["Someone else"]
    consumer = {"id": "moved", "time": 2, "stage": 1}
    policy = CalendarAttendeeRules(task, [unrelated, earlier])
    assert policy.check(event_id, ["Actual guest"], consumer)["passed"] is True
    assert policy.check(event_id, [], consumer)["passed"] is False
    assert CalendarAttendeeRules(task).check(event_id, [], consumer)["passed"] is None
    earlier["time"] = 3
    assert policy.check(event_id, [], consumer)["passed"] is None


def test_late_creation_keeps_its_actual_members_when_moved_in_the_same_stage(tasks):
    task = task_for(tasks, "0161")
    event_id = "series_s2_2"
    origin = CalendarAttendeeRules(task).rule(event_id)["origin"]
    args = {k: origin[k] for k in ("title", "start_datetime", "end_datetime")}
    call = {
        "id": "late-breakfast",
        "name": "Calendar__add_calendar_event",
        "stage": 2,
        "time": 30,
        "args": args | {"attendees": ["Guest"]},
    }
    policy = CalendarAttendeeRules(task, [call])
    consumer = {"id": "moved", "stage": 2, "time": 31}
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is True
    assert policy.check(event_id, [], consumer)["passed"] is False


def test_uniquely_bound_producer_overrides_a_guessed_title_or_slot(tasks):
    task = task_for(tasks, "0161")
    event_id = "series_s2_2"
    origin = CalendarAttendeeRules(task).rule(event_id)["origin"]
    actual = [
        {
            "id": "late",
            "name": "Calendar__add_calendar_event",
            "time": 30,
            "args": {
                "title": "Actual breakfast",
                "start_datetime": "2024-10-16 09:45:00",
                "attendees": ["Guest"],
            },
        }
    ]
    policy = CalendarAttendeeRules(task, actual)
    ref = [{"id": origin["event_id"]}]
    consumer = {"id": "moved", "time": 31}
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is None
    policy.bind_origins(ref, actual, {"alternatives": {0: [0]}})
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is True
    assert policy.check(event_id, [], consumer)["passed"] is False
    policy.bind_origins(ref, actual, {"alternatives": {0: [0, None]}})
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is None


def test_preserve_does_not_repair_the_previous_stage_or_guess_between_ambiguous_calls(
    tasks,
):
    task = task_for(tasks, "0161")
    event_id = "series_s2_2"
    origin = CalendarAttendeeRules(task).rule(event_id)["origin"]
    args = {k: origin[k] for k in ("title", "start_datetime", "end_datetime")}
    consumer = {"id": "consumer", "time": 2}
    calls = [
        {
            "id": "old",
            "tool": "CalendarApp__add_calendar_event",
            "args": args | {"attendees": ["Actual guest"]},
            "time": 1,
        }
    ]
    policy = CalendarAttendeeRules(task, calls)
    assert policy.check(event_id, ["Actual guest"], consumer)["passed"] is True
    calls.append(
        calls[0] | {"id": "conflicting", "args": args | {"attendees": ["Other guest"]}}
    )
    assert (
        CalendarAttendeeRules(task, calls).check(event_id, [], consumer)["reason"]
        == "prior_calendar_membership_ambiguous"
    )


def test_equal_time_preservation_requires_verified_order_from_the_same_journal(tasks):
    task = task_for(tasks, "0161")
    event_id = "series_s2_2"
    origin = CalendarAttendeeRules(task).rule(event_id)["origin"]
    args = {k: origin[k] for k in ("title", "start_datetime", "end_datetime")}
    earlier = {
        "id": "old",
        "name": "Calendar__add_calendar_event",
        "args": args | {"attendees": ["Guest"]},
        "time": 1,
        "journal_sequence": 1,
        "journal_scope": "trial",
    }
    consumer = {"id": "new", "time": 1, "journal_sequence": 2, "journal_scope": "trial"}
    policy = CalendarAttendeeRules(task, [earlier])
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is True
    consumer["journal_scope"] = "different-trial"
    assert policy.check(event_id, ["Guest"], consumer)["passed"] is None


def test_two_creations_in_one_stage_can_have_different_rules(tasks):
    task = task_for(tasks, "0161")
    policy = CalendarAttendeeRules(task)
    assert policy.check("series_s1_2", ["Guest"])["passed"] is False
    assert policy.check("series_s1_3", ["Guest"])["passed"] is True


def test_a_later_revision_keeps_the_original_object_identity_after_renaming(tasks):
    for prefix, event_id, source_title in [
        ("0292", "series_s2_calendar", "Property Viewing at Saint Petersburg Palace"),
        ("0999", "series_s1_add_spa", "Spa Morning"),
        (
            "0894",
            "OracleEvent-AGENT-2a58b9d9-a8e0-4999-bf44-095ff3591e3e",
            "Lunch with Kiyoshi Nakahara",
        ),
    ]:
        rule = CalendarAttendeeRules(task_for(tasks, prefix)).rule(event_id)
        assert rule["mode"] == "preserve"
        assert rule["origin"]["title"] == source_title


@pytest.mark.parametrize(
    "title,passed",
    [
        ("Wine tasting prep", True),
        ("WINE-TASTING   PREP!", True),
        ("Wine testing prep", None),
        ("Wine Prep Tasting", None),
        ("Wine Tasting Prep Extra", None),
    ],
)
def test_preservation_accepts_spoken_label_case_and_punctuation_but_keeps_words(
    tasks, title, passed
):
    task = task_for(tasks, "0366")
    origin = CalendarAttendeeRules(task).rule("series_s2_add_prep")["origin"]
    args = {k: origin[k] for k in ("title", "start_datetime", "end_datetime")}
    earlier = {
        "id": "old",
        "tool": "CalendarApp__add_calendar_event",
        "args": args | {"title": title, "attendees": ["Guest"]},
        "stage": 1,
        "time": 1,
    }
    policy = CalendarAttendeeRules(task, [earlier])
    assert (
        policy.check("series_s2_add_prep", ["Guest"], {"id": "new", "time": 2})[
            "passed"
        ]
        is passed
    )
    earlier["args"]["start_datetime"] = "2024-11-09 15:00:00"
    assert (
        policy.check("series_s2_add_prep", ["Guest"], {"id": "new", "time": 2})[
            "passed"
        ]
        is None
    )


def calendar(args):
    app = CalendarApp()
    receipt = app.add_calendar_event(**args)
    return {"Calendar": copy.deepcopy(app.get_state())}, receipt


@pytest.mark.parametrize(
    "prefix,event_id,passed",
    [("0042", None, True), ("0082", "series_s1_add_sunday_morning", False)],
)
def test_env_goal_and_execution_parameter_and_effect_scores_share_the_rule(
    tasks, monkeypatch, prefix, event_id, passed
):
    task = task_for(tasks, prefix).model_copy(deep=True)
    event = reference(task, event_id)
    stage = next(s for s in task.scenario.stages if event.id in s.event_ids)
    task.scenario.events = [event]
    task.scenario.stages = [stage]
    event.dependencies = []
    actual_args = event.arguments | {"attendees": ["Guest"]}
    expected, expected_id = calendar(event.arguments)
    actual, actual_id = calendar(actual_args)
    original = copy.deepcopy((actual, expected))
    monkeypatch.setattr(
        scoring, "reference_execution", lambda *_: (expected, {event.id: expected_id})
    )
    tools = SimpleNamespace(
        source_snapshot=[],
        assets=None,
        db=SimpleNamespace(apps=actual),
        semantic_scoring=None,
        refresh_db=lambda **_: None,
        runtime=SimpleNamespace(spec=task.scenario, records=[]),
        calendar_attendee_task=task,
    )
    assert scoring.check_goal(tools) is passed
    assert (actual, expected) == original
    assert tools.goal_diagnostics["calendar_attendee_checks"][0]["passed"] is passed
    evidence = DiagnosticEvidence(
        simulation_id="calendar-task-policy",
        task_id=task.id,
        domain="gaia2",
        operations=[
            OperationEvidence(
                call_id="actual",
                name=event.tool,
                app="Calendar",
                kind="WRITE",
                arguments=actual_args,
                raw_arguments=copy.deepcopy(actual_args),
                result=actual_id,
                started=1,
                ended=1.1,
                before_frame="before",
                after_frame="after",
            )
        ],
        frames={"before": {"Calendar": {"events": {}}}, "after": actual},
        stages={"stages": [{"stage": stage.stage, "started": {"time": 0}}]},
        source={
            "initial_frame": "before",
            "final_frame": "after",
            "termination_reason": "user_stop",
        },
    )
    adapter = Gaia2ExecutionAdapter(
        {
            event.tool: {
                "write": True,
                "app": "Calendar",
                "defaults": {"attendees": None},
            }
        }
    )
    adapter.semantic = lambda *_: True
    result = adapter.evaluate(task, evidence, None)
    check = next(
        r for r in result["matching"]["checks"][0] if r["parameter"] == "attendees"
    )
    assert check["passed"] is passed
    assert result["dimensions"]["effects"]["score"] == (1 if passed else 0)


def test_later_environment_added_attendees_are_not_erased_by_initial_optional_rule(
    tasks,
):
    task = task_for(tasks, "0042")
    event = reference(task)
    expected, receipt = calendar(event.arguments | {"attendees": ["Later participant"]})
    assert (
        CalendarAttendeeRules(task).wrap_expected(expected, {event.id: receipt})
        == expected
    )


@pytest.mark.parametrize("members,passed", [(["Actual guest"], True), ([], False)])
def test_formal_env_preserves_actual_prior_members_instead_of_its_empty_reference(
    tasks, monkeypatch, members, passed
):
    task = task_for(tasks, "0161")
    event = reference(task, "series_s2_2")
    origin = CalendarAttendeeRules(task).rule(event.id)["origin"]
    original_args = {
        k: origin[k] for k in ("title", "start_datetime", "end_datetime")
    } | {"title": "Breakfast WITH Faculty!", "attendees": ["Actual guest"]}
    expected, expected_id = calendar(event.arguments)
    actual, receipt = calendar(event.arguments | {"attendees": members})
    records = [
        SimpleNamespace(
            kind="tool",
            name="Calendar__add_calendar_event",
            arguments=original_args,
            result="old-receipt",
            error=False,
            call_id="old",
            started_time=1,
            time=1.1,
            sequence=1,
        ),
        SimpleNamespace(
            kind="tool",
            name="Calendar__add_calendar_event",
            arguments=event.arguments | {"attendees": members},
            result=receipt,
            error=False,
            call_id="new",
            started_time=2,
            time=2.1,
            sequence=2,
        ),
    ]
    monkeypatch.setattr(
        scoring, "reference_execution", lambda *_: (expected, {event.id: expected_id})
    )
    tools = SimpleNamespace(
        source_snapshot=[],
        assets=None,
        db=SimpleNamespace(apps=actual),
        semantic_scoring=None,
        refresh_db=lambda **_: None,
        runtime=SimpleNamespace(spec=task.scenario, records=records),
        calendar_attendee_task=task,
    )
    assert scoring.check_goal(tools) is passed
    tools.runtime.records = records[-1:]
    with pytest.raises(
        CalendarAttendeeEvidenceError, match="preservation evidence unavailable"
    ):
        scoring.check_goal(tools)
