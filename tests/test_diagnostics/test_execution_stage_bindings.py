"""Descriptive stages never prevent late work or replace object provenance."""

import copy
from types import SimpleNamespace

import pytest

from realbench.data_model.diagnostics import DiagnosticEvidence, OperationEvidence
from realbench.diagnostics.collect import EvidenceRecorder
from realbench.diagnostics.execution.bindings import ReferenceBindings
from realbench.diagnostics.execution.gaia2 import Gaia2ExecutionAdapter
from realbench.diagnostics.execution.matching import match_operations
from realbench.diagnostics.execution.provenance import (
    observed_environment_bindings,
    operation_stage,
    stage_at_time,
    with_execution_provenance,
)
from realbench.domains.gaia2.vendor.apps.email_client import EmailClientV2

TASK_ID = "0054_1dgwdp6aym08vzmbkpfwdk0mo6bc2mn8"


def timeline():
    return [
        {"stage": 0, "started": {"time": 0}, "stops": [{"time": 8}]},
        {"stage": 1, "queued": {"time": 8}, "started": {"time": 10}},
        {"stage": 2, "queued": {"time": 18}, "started": {"time": 20}},
    ]


def mail(text="Notification"):
    return {
        "recipients": ["marie@gaia2mail.com"],
        "subject": text,
        "content": text,
        "attachment_paths": [],
        "cc": [],
    }


def trial(references, calls, env=None):
    """Capture real email state transitions and grade them through the adapter."""
    events = [
        SimpleNamespace(
            id=identity,
            kind="reference",
            channel="tool",
            tool=tool,
            arguments=copy.deepcopy(args),
            dependencies=parents,
        )
        for stage, identity, tool, args, parents in references
    ]
    if env:
        events.append(
            SimpleNamespace(
                id="incoming",
                kind="environment",
                channel="tool",
                tool="Emails__create_and_add_email",
                arguments={},
                dependencies=[],
            )
        )
    task = SimpleNamespace(
        id=TASK_ID,
        scenario=SimpleNamespace(
            events=events,
            stages=[
                SimpleNamespace(
                    stage=i,
                    event_ids=[row[1] for row in references if row[0] == i],
                    request="Send the requested email.",
                )
                for i in range(3)
            ],
        ),
    )
    app = EmailClientV2(user_email="owner@gaia2mail.com")
    receipt = None
    trace = []
    if env:
        receipt = app.create_and_add_email(
            sender="marie@gaia2mail.com",
            recipients=[app.user_email],
            subject="Question",
            content="Please reply.",
            folder_name="INBOX",
        )
        trace.append(
            {
                "kind": "environment",
                "event_id": "incoming",
                "sequence": 0,
                "name": "Emails__create_and_add_email",
                "result": receipt,
                "time": env.get("time", 5),
                "error": env.get("error", False),
            }
        )
    frames = {"initial": {"Emails": copy.deepcopy(app.get_state())}}
    operations = []
    for index, (when, name, values) in enumerate(calls):
        args = copy.deepcopy(values)
        if args.get("email_id") == "ACTUAL_RECEIPT":
            args["email_id"] = receipt
        before, after = f"before-{index}", f"after-{index}"
        frames[before] = {"Emails": copy.deepcopy(app.get_state())}
        result = getattr(app, name.split("__", 1)[1])(**args)
        frames[after] = {"Emails": copy.deepcopy(app.get_state())}
        if name.endswith("__send_email"):
            receipt = result
        operations.append(
            OperationEvidence(
                call_id=f"call-{index}",
                name=name,
                app="Emails",
                kind="WRITE",
                arguments=args,
                raw_arguments=copy.deepcopy(args),
                started=when,
                ended=when + 0.1,
                result=result,
                before_frame=before,
                after_frame=after,
                journal_sequence=len(trace),
            )
        )
        trace.append(
            {
                "kind": "tool",
                "call_id": f"call-{index}",
                "name": name,
                "arguments": args,
                "sequence": len(trace),
            }
        )
    frames["final"] = {"Emails": copy.deepcopy(app.get_state())}
    evidence = DiagnosticEvidence(
        simulation_id="trial-stage-bindings",
        task_id=TASK_ID,
        domain="gaia2",
        operations=operations,
        frames=frames,
        stages={"stages": timeline()},
        source={
            "initial_frame": "initial",
            "final_frame": "final",
            "termination_reason": "user_stop",
        },
    )
    simulation = SimpleNamespace(
        id=evidence.simulation_id, task_id=evidence.task_id, environment_trace=trace
    )
    evidence = with_execution_provenance(evidence, simulation)
    adapter = Gaia2ExecutionAdapter(
        {
            name: {"write": True, "app": "Emails", "defaults": {}}
            for name in (
                "Emails__send_email",
                "Emails__delete_email",
                "Emails__reply_to_email",
            )
        }
    )
    adapter.semantic = lambda *_: True
    return adapter, task, evidence, simulation


@pytest.mark.parametrize(
    "when,expected", [(-1, None), (0, 0), (9, 0), (10, 1), (19, 1), (20, 2), (30, 2)]
)
def test_only_actual_delivery_starts_switch_the_stage(when, expected):
    assert stage_at_time(timeline(), when)[0] == expected


def test_unreleased_or_ambiguous_stages_are_never_guessed():
    rows = timeline()
    rows[1]["started"] = rows[2]["started"] = None
    assert stage_at_time(rows, 100)[0] == 0
    rows[1]["started"] = {"time": 0}
    assert stage_at_time(rows, 100) == (None, "stage_start_ambiguous")
    assert stage_at_time(timeline(), float("nan"))[0] is None


def test_later_call_can_satisfy_earlier_requirement_without_a_stage_penalty():
    adapter, task, evidence, _ = trial(
        [(0, "notification", "Emails__send_email", mail(), [])],
        [(21, "Emails__send_email", mail())],
    )
    result = adapter.evaluate(task, evidence, None)
    assert result["matching"]["pairs"] == {0: 0}
    assert result["dimensions"]["tools"]["recall"] == 1
    assert result["total"]["score"] == 100
    assert result["parameter_f1"]["f1"] == 1
    assert result["operation_stages"][0]["stage"] == 2
    assert result["requirement_assignments"][0] == {
        "reference_id": "notification",
        "requirement_stage": 0,
        "actual_candidates": [{"actual_id": "call-0", "execution_stage": 2}],
    }


def test_optional_review_is_applied_before_existing_scores(monkeypatch, tmp_path):
    import json

    from realbench.diagnostics.config import MetricsConfig, ModelProfile
    from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget

    refs = [
        (0, "first", "Emails__send_email", mail(), []),
        (2, "later", "Emails__send_email", mail(), ["first"]),
    ]
    adapter, task, evidence, _ = trial(
        refs,
        [
            (5, "Emails__send_email", mail() | {"content": "Later purpose"}),
            (21, "Emails__send_email", mail() | {"content": "First purpose"}),
        ],
    )
    task.scenario.start_time = 0
    baseline = adapter.evaluate(task, evidence, None)
    config = MetricsConfig(
        model=ModelProfile(model="test", args={}),
        execution_correspondence={"enabled": True},
    )
    judge = DiagnosticJsonModel(config, "execution", tmp_path, RequestBudget(2))

    def complete(self, prompt, schema, **kwargs):
        assert "First purpose" in prompt
        value = {
            "confirmed_matches": [
                {
                    "reference_id": "R0",
                    "actual_id": "A1",
                    "evidence_ids": ["A1", "S0"],
                    "reason": "The first purpose is performed later.",
                    "purpose_link": {
                        "source_id": "A1",
                        "quote": "First purpose",
                        "link": "The intended purpose is explicit in the body.",
                    },
                    "repeat_preference": None,
                }
            ],
            "unresolved": [],
            "joint_alternatives": [],
            "notes": [],
        }
        raw = json.dumps(value)
        kwargs["validate"](raw)
        return raw

    monkeypatch.setattr(DiagnosticJsonModel, "complete_bounded_sync", complete)
    result = adapter.evaluate(task, evidence, judge)
    assert baseline["matching"]["alternatives"] == {0: [0, 1], 1: [0, 1]}
    assert result["llm_correspondence"]["status"] == "applied"
    assert result["matching"]["alternatives"] == {0: [1], 1: [0]}
    assert result["dimensions"]["order"]["score"] == 0
    assert result["dimensions"]["tools"] == baseline["dimensions"]["tools"]
    assert result["weights"] == baseline["weights"]
    assert (
        result["requirement_assignments"][0]["actual_candidates"][0]["execution_stage"]
        == 2
    )


def test_stage_alone_cannot_break_a_tie_or_invent_an_order_verdict():
    refs = [
        (0, "first", "Emails__send_email", mail(), []),
        (2, "later", "Emails__send_email", mail(), ["first"]),
    ]
    adapter, task, evidence, _ = trial(
        refs, [(5, "Emails__send_email", mail()), (21, "Emails__send_email", mail())]
    )
    result = adapter.evaluate(task, evidence, None)
    assert result["matching"]["alternatives"] == {0: [0, 1], 1: [0, 1]}
    assert result["dimensions"]["order"]["score"] is None
    assert result["total"]["lower"] < result["total"]["upper"]


def test_cross_stage_created_object_receipt_still_binds_for_parameters_and_effects():
    refs = [
        (0, "create", "Emails__send_email", mail(), []),
        (
            2,
            "remove",
            "Emails__delete_email",
            {"email_id": "{{create}}", "folder_name": "SENT"},
            ["create"],
        ),
    ]
    adapter, task, evidence, _ = trial(
        refs,
        [
            (5, "Emails__send_email", mail()),
            (
                21,
                "Emails__delete_email",
                {"email_id": "ACTUAL_RECEIPT", "folder_name": "SENT"},
            ),
        ],
    )
    result = adapter.evaluate(task, evidence, None)
    assert result["dimensions"]["parameters"]["score"] == 1
    assert result["dimensions"]["effects"]["score"] == 1
    assert result["dimensions"]["order"]["score"] == 1
    row = result["matching"]["checks"][1][0]
    assert row["expected"] == evidence.operations[0].result
    assert row["reference_expected"] == "{{create}}"


def test_actual_environment_receipt_is_used_without_adding_an_assistant_call():
    refs = [
        (
            1,
            "reply",
            "Emails__reply_to_email",
            {
                "email_id": "{{incoming}}",
                "folder_name": "INBOX",
                "content": "Thank you.",
                "attachment_paths": [],
            },
            [],
        )
    ]
    adapter, task, evidence, _ = trial(
        refs,
        [
            (
                15,
                "Emails__reply_to_email",
                {
                    "email_id": "ACTUAL_RECEIPT",
                    "folder_name": "INBOX",
                    "content": "Thank you.",
                    "attachment_paths": [],
                },
            )
        ],
        env={"time": 5},
    )
    result = adapter.evaluate(task, evidence, None)
    assert result["actual_count"] == 1
    assert result["dimensions"]["parameters"]["score"] == 1
    assert result["dimensions"]["effects"]["score"] == 1


@pytest.mark.parametrize(
    "issue", ["missing", "wrong_trial", "wrong_tool", "duplicate", "late", "failed"]
)
def test_environment_receipt_requires_complete_unique_earlier_actual_evidence(issue):
    refs = [
        (
            1,
            "reply",
            "Emails__reply_to_email",
            {
                "email_id": "{{incoming}}",
                "folder_name": "INBOX",
                "content": "Thank you.",
                "attachment_paths": [],
            },
            [],
        )
    ]
    adapter, task, evidence, _ = trial(
        refs,
        [
            (
                15,
                "Emails__reply_to_email",
                {
                    "email_id": "ACTUAL_RECEIPT",
                    "folder_name": "INBOX",
                    "content": "Thank you.",
                    "attachment_paths": [],
                },
            )
        ],
        env={"time": 5},
    )
    source = evidence.source["execution_environment_receipts"]
    if issue == "missing":
        evidence.source.pop("execution_environment_receipts")
    elif issue == "wrong_trial":
        source["simulation_id"] = "other"
    elif issue == "wrong_tool":
        source["records"][0]["name"] = "Emails__send_email"
    elif issue == "duplicate":
        source["records"].append(copy.deepcopy(source["records"][0]))
    elif issue == "late":
        source["records"][0]["time"] = 20
    else:
        source["records"][0]["error"] = True
    result = adapter.evaluate(task, evidence, None)
    row = next(
        row for row in result["matching"]["checks"][0] if row["parameter"] == "email_id"
    )
    assert row["passed"] is not True
    assert result["dimensions"]["effects"]["score"] != 1


def test_unperformed_environment_event_is_a_known_missing_prerequisite():
    adapter, task, evidence, _ = trial(
        [
            (
                1,
                "reply",
                "Emails__reply_to_email",
                {"email_id": "{{incoming}}", "content": "Thanks"},
                [],
            )
        ],
        [],
        env={"time": 5},
    )
    evidence.source["execution_environment_receipts"]["records"] = []
    bindings = observed_environment_bindings(task, evidence)
    row = ReferenceBindings([], [], {}, bindings).token(
        "incoming", {"time": 20}, "email_id"
    )
    assert row == (None, False, "reference_prerequisite_not_performed")


def test_offline_enrichment_copies_and_rejects_mismatched_or_invalid_journals():
    _, _, evidence, simulation = trial(
        [(0, "notification", "Emails__send_email", mail(), [])],
        [(5, "Emails__send_email", mail())],
    )
    original = evidence.model_dump()
    evidence.operations[0].stage = None
    enriched = with_execution_provenance(evidence, simulation)
    assert evidence.operations[0].stage is None
    assert enriched.operations[0].stage == 0
    simulation.task_id = "wrong"
    with pytest.raises(ValueError, match="identity"):
        with_execution_provenance(evidence, simulation)
    simulation.task_id = evidence.task_id
    simulation.environment_trace.append(simulation.environment_trace[0])
    evidence.source.pop("execution_environment_receipts")
    assert (
        with_execution_provenance(evidence, simulation).source[
            "execution_environment_receipts"
        ]["available"]
        is False
    )
    assert original["operations"][0]["stage"] == 0


def test_call_stage_is_captured_before_a_stage_transition_not_on_return():
    recorder = object.__new__(EvidenceRecorder)
    recorder.environment = SimpleNamespace(
        tools=SimpleNamespace(tools={}, _operations={})
    )
    recorder.operations = []
    recorder.capture = lambda *_: None
    recorder.state_event = lambda *_args, **_kwargs: None
    recorder.stage_tracker = SimpleNamespace(rows=timeline())
    recorder.now = lambda: 5
    message = SimpleNamespace(
        name="System__get_current_time", id="call", requestor="assistant", arguments={}
    )
    token = recorder.before(message, {})
    recorder.now = lambda: 15
    recorder.after(token, message, {}, SimpleNamespace(content='"ok"', error=False))
    op = recorder.operations[0]
    assert op.started == 5 and op.ended == 15 and op.stage == 0
    assert operation_stage(op, timeline())[0] == 0
    op.stage = 1
    assert operation_stage(op, timeline()) == (
        None,
        "recorded_stage_conflicts_with_timeline",
    )


def test_ineligible_stage_candidates_do_not_make_semantic_requests():
    reference = [
        {"id": "ref", "tool": "EmailClientApp__send_email", "stage": 0, "args": mail()}
    ]
    actual = [
        {"id": "call", "tool": "EmailClientApp__send_email", "stage": 1, "args": mail()}
    ]
    result = match_operations(
        reference,
        actual,
        comparator=lambda *_: pytest.fail("must not compare"),
        eligibility=lambda ref, call: ref["stage"] == call["stage"],
    )
    assert result["pairs"] == {}


def test_sealed_environment_receipts_survive_lightweight_saved_trajectories():
    _, _, evidence, simulation = trial([], [], env={"time": 5})
    original = copy.deepcopy(evidence.source["execution_environment_receipts"])
    simulation.environment_trace = []
    assert (
        with_execution_provenance(evidence, simulation).source[
            "execution_environment_receipts"
        ]
        == original
    )


@pytest.mark.parametrize("issue", ["missing", "tied", "conflicting_call"])
def test_missing_or_conflicting_stage_does_not_make_execution_unavailable(issue):
    adapter, task, evidence, _ = trial(
        [(0, "notification", "Emails__send_email", mail(), [])],
        [(5, "Emails__send_email", mail())],
    )
    if issue == "missing":
        evidence.stages = {}
    elif issue == "tied":
        evidence.stages["stages"][1]["started"]["time"] = 0
    else:
        evidence.operations[0].stage = 2
    result = adapter.evaluate(task, evidence, None)
    assert result["status"] == "measured"
    assert result["total"]["score"] == 100
    assert result["unknown_stage_calls"] == ["call-0"]


def test_reference_binding_uses_verified_journal_order_for_equal_timestamps():
    reference = [{"id": "create", "args": {}}]
    actual = [
        {
            "time": 5,
            "journal_scope": "trial",
            "journal_sequence": 1,
            "succeeded": True,
            "return_value": "actual-id",
        }
    ]
    bindings = ReferenceBindings(reference, actual, {"alternatives": {0: [0]}})
    consumer = {"time": 5, "journal_scope": "trial", "journal_sequence": 2}
    assert bindings.token("create", consumer, "event_id")[:2] == ("actual-id", True)
    consumer["journal_scope"] = "other-trial"
    assert bindings.token("create", consumer, "event_id")[1] is None
