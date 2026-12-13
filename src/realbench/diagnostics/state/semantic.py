"""One prefix-only interpretation per speech/action event, with existing cache."""

import json
from pathlib import Path

from pydantic import ValidationError

from realbench.diagnostics.intent.io import canonical, escape
from realbench.diagnostics.state.models import (
    AgentTurnInterpretation,
    Interpretation,
    ToolRequestInterpretation,
    UserTurnInterpretation,
)
from realbench.diagnostics.state.response_normalization import (
    normalize_fixed_choice_strings,
)

INTERPRETATION_PROTOCOL_VERSION = "realbench-state-interpretation/10"
_INLINE_TOOL_VALUE_CHARACTERS = 512
_RECENT_RESULT_CHARACTERS = 4096
_MATCHED_RESULT_CHARACTERS = 2048


def _json_leaves(value, path=""):
    if isinstance(value, dict):
        children = value.items()
    elif isinstance(value, list):
        children = enumerate(value)
    else:
        yield path, value
        return
    for key, child in children:
        yield from _json_leaves(child, f"{path}/{escape(str(key))}")


def _tool_history(operations, arguments):
    """Send concise operation records and exact matches for current arguments."""
    wanted = {
        value
        for _, value in _json_leaves(arguments)
        if isinstance(value, str) and value.strip()
    }
    recent_budget = _RECENT_RESULT_CHARACTERS
    match_budget = _MATCHED_RESULT_CHARACTERS
    history = {}
    for operation_id, operation in reversed(list(operations.items())):
        value = operation["value"]
        summary = history[operation_id] = {
            "key": operation["key"],
            "status": operation["status"],
            "source_refs": operation["source_refs"],
            "has_result": "result" in value,
            "value": {},
        }
        args = value.get("arguments", {})
        if len(canonical(args)) <= _INLINE_TOOL_VALUE_CHARACTERS:
            summary["value"]["arguments"] = args
        if "result" not in value:
            continue
        result = value["result"]
        if recent_budget:
            length = len(canonical(result))
            if length <= min(_INLINE_TOOL_VALUE_CHARACTERS, recent_budget):
                summary["value"]["result"] = result
                recent_budget -= length
                continue
        if not wanted or not match_budget:
            continue
        matches = []
        for path, leaf in _json_leaves(result, "/result"):
            if not isinstance(leaf, str) or leaf not in wanted:
                continue
            match = {"path": path, "value": leaf}
            length = len(canonical(match)) + 1
            if length <= match_budget:
                matches.append(match)
                match_budget -= length
                wanted.remove(leaf)
                if not wanted or not match_budget:
                    break
        if matches:
            summary["result_matches"] = matches
    return history


class InterpretationFormatError(ValueError):
    """A model response cannot cross the State semantic response boundary."""

    def __init__(self, code, *, path=None, error_type=None, message=None):
        self.diagnostic = {
            "format_code": code,
            "path": path,
            "error_type": error_type,
        }
        self.diagnostic = {
            key: value for key, value in self.diagnostic.items() if value is not None
        }
        super().__init__(message or code)


def decode_interpretation(raw, response_type=ToolRequestInterpretation):
    """Decode only the State wire contract; never search arbitrary wrappers."""
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError) as exc:
        raise InterpretationFormatError(
            "json_decode_error", message="State interpretation is not JSON"
        ) from exc
    if not isinstance(value, dict):
        raise InterpretationFormatError("root_not_object")
    if value.get("type") == "json_object":
        value = {key: item for key, item in value.items() if key != "type"}
    # Responses written before path_scope existed used one ambiguous `path`.
    # Normalize that historical wire shape once at the transport boundary.
    uses = value.get("uses")
    if response_type is ToolRequestInterpretation and isinstance(uses, list):
        value = dict(value)
        value["uses"] = [
            (
                dict(use)
                | {
                    "path_scope": (
                        use.get("path_scope")
                        or (
                            "operation" if use.get("mode") == "tool_action" else "state"
                        )
                    )
                }
            )
            if isinstance(use, dict)
            else use
            for use in uses
        ]
    value = normalize_fixed_choice_strings(value, response_type)
    try:
        response = response_type.model_validate(value)
        return Interpretation.model_validate(response.model_dump())
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        path = ".".join(str(part) for part in first.get("loc", ())) or None
        raise InterpretationFormatError(
            "schema_error",
            path=path,
            error_type=first.get("type"),
            message="State interpretation does not match its response schema",
        ) from exc


class SemanticInterpreter:
    """Use the configured model; never provide future events or private answers."""

    def __init__(self, model, capabilities):
        self.model, self.capabilities = model, capabilities
        rubric = Path(__file__).with_name("semantic_prompt.md").read_text()
        common, user, agent, tool = rubric.split("\n<!-- event kind -->\n")
        self.contracts = {
            "user_turn": (UserTurnInterpretation, common + user),
            "agent_turn": (AgentTurnInterpretation, common + agent),
            "tool_requested": (ToolRequestInterpretation, common + tool),
        }

    def interpret(self, event, visible):
        response_type, rubric = self.contracts[event.kind]
        if event.kind == "tool_requested" and visible.get("operations"):
            visible = {
                **visible,
                "operations": _tool_history(
                    visible["operations"], event.content.get("arguments", {})
                ),
            }
        payload = dict(
            event=event.model_dump(mode="json"),
            visible_state=visible,
            capabilities=self.capabilities,
        )
        raw = self.model.complete_sync(
            rubric + "\nRecorded prefix:\n" + canonical(payload),
            response_type.model_json_schema(),
            validate=lambda value: decode_interpretation(value, response_type),
        )
        return decode_interpretation(raw, response_type)
