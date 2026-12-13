"""Project fixed-benchmark text traces and run the repository diagnostic suite."""

from realbench.data_model.diagnostics import (
    DiagnosticEvidence,
    OperationEvidence,
    UserInput,
)
from realbench.data_model.tasks import Task
from realbench.diagnostics.execution.scoring import aggregate, dimension
from realbench.diagnostics.intent.io import write_json
from realbench.diagnostics.suite import evaluate_evidence

from .crud import WRITE_TOOLS
from .evidence import checksum
from .office_tools import office_tools


def text_evidence(case, trace, db, run_name):
    case_id = case["case_id"]
    events = trace["events"]
    state = []
    users = []
    operations = []
    starts = {}
    for index, event in sorted(
        enumerate(events), key=lambda pair: (pair[1]["at"], pair[0])
    ):
        timestamp = event["at"] / 1000
        kind = event["kind"]
        metadata = {}
        visible_to = ["agent"]
        if kind in ("assistant", "user"):
            is_user = kind == "user"
            role = "user" if is_user else "agent"
            event_kind = role + "_turn"
            event_id = (
                "user-" + str(event["step"]) if is_user else "reply-" + str(index)
            )
            body = event["text"]
            visible_to = ["agent", "user"]
            purpose = (
                "stage_request"
                if is_user and event["step"] == 1
                else "followup"
                if is_user
                else None
            )
            if is_user and event["step"] == 2 and case["factor"] == "同句改口":
                purpose = "correction"
            users.append(
                UserInput(
                    id=event_id,
                    event_id=event_id,
                    role="user" if is_user else "assistant_context",
                    stage=0,
                    text=body,
                    started=timestamp,
                    ended=timestamp,
                    source="text_trace",
                    purpose=purpose,
                )
            )
            metadata = {"interval": [timestamp, timestamp], "incomplete": False}
            if is_user:
                metadata["scenario_input_id"] = event_id
        elif kind in ("tool_start", "tool_end"):
            role = "agent"
            call_id = event["id"]
            name = event["name"]
            if kind == "tool_start":
                starts[call_id] = event
                event_id = "request:" + call_id
                event_kind = "tool_requested"
                body = dict(name=name, arguments=event["args"], call_id=call_id)
            else:
                request = starts[call_id]
                result = event["result"]
                error = not result.get("ok")
                event_id = "result:" + call_id
                event_kind = "tool_delivered"
                body = dict(
                    name=name,
                    arguments=request["args"],
                    call_id=call_id,
                    result=result,
                    error=error,
                )
                operations.append(
                    OperationEvidence(
                        call_id=call_id,
                        name=name,
                        app="office",
                        stage=0,
                        kind="WRITE" if name in WRITE_TOOLS else "READ",
                        raw_arguments=request["args"],
                        arguments=request["args"],
                        started=request["at"] / 1000,
                        ended=timestamp,
                        result=result,
                        error=error,
                    )
                )
        else:
            raise ValueError(f"Unsupported text event {kind}")
        state.append(
            dict(
                event_id=event_id,
                kind=event_kind,
                role=role,
                content=body,
                timestamp=timestamp,
                visible_to=visible_to,
                source="office_text_trial",
                metadata=metadata,
                sequence=len(state),
            )
        )
    stage = dict(
        stage=0,
        event_id="user-1",
        started={"time": users[0].started},
        completed=trace["delivered_turns"] == len(case["user_script"]),
    )
    tools = office_tools(db)
    evidence = DiagnosticEvidence(
        task_id=case_id,
        simulation_id=run_name + ":" + case_id,
        domain="office_pilot",
        user_inputs=users,
        operations=operations,
        state_events=state,
        stages={"stages": [stage]},
        complete=True,
        source=dict(
            language="zh",
            state_capabilities={
                k: tools[k].openai_schema["function"] for k in case["backend_hooks"]
            },
            task_set_name="office_pilot",
        ),
    )
    return evidence


def diagnose(case, ev, result, frozen, dest, config, speech):
    cid = case["case_id"]
    task = Task(
        id=cid,
        user_scenario={
            "instructions": "\n".join(row["utterance"] for row in case["user_script"])
        },
    )

    def execution(task, evidence):
        ops = [
            o
            for o in evidence.operations
            if not o.error and o.result and o.result.get("ok")
        ]
        writes = [a for a in frozen if a["tool"] in WRITE_TOOLS]
        checks = result["checks"]
        # Queries permit equivalent lookups and local filtering, as in the outcome scorer.
        tools = [dict(kind="successful_write_multiset", passed=checks["write_calls"])]
        if not writes:
            tools.append(dict(kind="successful_lookup", passed=checks["looked_up"]))
        params = []
        for a in writes:
            args = {
                k: v
                for k, v in a["args"].items()
                if k not in ("body", "summary", "text", "subject")
            }
            if args:

                def match(op):
                    return op.name == a["tool"] and all(
                        sorted(op.arguments.get(k, [])) == sorted(v)
                        if isinstance(v, list) and isinstance(op.arguments.get(k), list)
                        else op.arguments.get(k) == v
                        for k, v in args.items()
                    )

                params.append(
                    dict(
                        tool=a["tool"],
                        arguments=args,
                        passed=any(match(op) for op in ops),
                    )
                )
        edges = (
            [
                dict(
                    before="save_note",
                    after="delete_email_draft",
                    passed=checks["order"],
                )
            ]
            if cid == "M24"
            else []
        )
        ds = dict(
            tools=dimension(tools),
            parameters=dimension(params, "no_structured_write_arguments"),
            order=dimension(edges, "no_authored_order_edges"),
            effects=dimension(
                [
                    dict(
                        kind="state_and_content",
                        passed=checks["terminal_state"] and checks["written_content"],
                    ),
                    dict(kind="answer", passed=checks["answer"]),
                ]
            ),
        )
        total = aggregate(ds)
        return dict(
            version="office50-execution/1",
            status="measured" if total["score"] is not None else "evidence_incomplete",
            dimensions=ds,
            total=total,
        )

    package = dest / "evidence"
    write_json(package / "evidence.json", ev.model_dump(mode="json"))
    write_json(
        package / "manifest.json",
        {"files": {"evidence.json": checksum(package / "evidence.json")}},
    )
    diag = evaluate_evidence(
        task,
        ev,
        package,
        config,
        only=None
        if speech
        else ["execution", "conciseness", "state_interaction", "persistent_task"],
        execution_adapter=execution,
    )
    row = dict(task_id=cid, env_assertion=result["reward"], **diag)
    write_json(dest / "report.json", row)
    return row
