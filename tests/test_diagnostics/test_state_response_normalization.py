"""Fixed-choice compatibility is confined to the LLM output boundary."""

from copy import deepcopy
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ValidationError

from realbench.diagnostics.state.response_normalization import (
    normalize_fixed_choice_strings,
)
from realbench.diagnostics.state.window_graph import FixedWindowUpdate


class ChildResponse(BaseModel):
    status: Literal["consistent", "uncertain"] | None
    required: Literal[True]


class Response(BaseModel):
    children: list[ChildResponse]
    by_id: dict[str, ChildResponse]
    number: Literal[1, 2]
    text: str | None
    opaque: Any
    choice: Literal["true", True]


def test_nested_fixed_choices_preserve_free_text_and_original_payload():
    value = {
        "children": [{"status": "null", "required": "true"}],
        "by_id": {"first": {"status": "uncertain", "required": "true"}},
        "number": "2",
        "text": "null",
        "opaque": {"status": "null", "flag": "false"},
        "choice": "true",
    }
    original = deepcopy(value)

    result = normalize_fixed_choice_strings(value, Response)

    assert value == original
    assert result["children"] == [{"status": None, "required": True}]
    assert result["by_id"]["first"]["required"] is True
    assert result["number"] == 2
    assert result["text"] == "null"
    assert result["opaque"] == original["opaque"]
    assert result["choice"] == "true"
    assert Response.model_validate(result).children[0].status is None


@pytest.mark.parametrize("status", ["unknown", "NULL", " null "])
def test_unknown_or_noncanonical_choice_is_not_invented(status):
    value = {"changes": [], "grounding": status}
    normalized = normalize_fixed_choice_strings(value, FixedWindowUpdate)

    assert normalized == value
    with pytest.raises(ValidationError):
        FixedWindowUpdate.model_validate(normalized)


def test_single_boolean_choice_does_not_allow_the_opposite_choice():
    value = {"status": "consistent", "required": "false"}

    assert normalize_fixed_choice_strings(value, ChildResponse) == value


def test_direct_model_validation_does_not_gain_llm_output_compatibility():
    value = {"changes": [], "grounding": "null"}

    with pytest.raises(ValidationError):
        FixedWindowUpdate.model_validate(value)
    normalized = normalize_fixed_choice_strings(value, FixedWindowUpdate)
    assert FixedWindowUpdate.model_validate(normalized).grounding is None
