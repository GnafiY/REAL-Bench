"""Calendar membership is explicit; group creation retains native implicit self."""

import copy
from types import SimpleNamespace

import pytest

from realbench.domains.gaia2 import scoring
from realbench.domains.gaia2.vendor.apps.calendar import CalendarApp
from realbench.domains.gaia2.vendor.apps.messaging_v2 import (
    MessagingAppMode,
    MessagingAppV2,
)

TASK_ID = "0240_kz6i37hfujt1637fkq85ubtbn55x4inr__repetition_v1"
SELF, OTHER, EXTRA = "Liesbeth Vandenberghe", "Koenraad Vandenberghe", "Someone Else"


def calendar_state(members):
    calendar = CalendarApp()
    calendar.add_calendar_event(
        title="Lunch",
        start_datetime="2024-11-19 12:00:00",
        end_datetime="2024-11-19 13:30:00",
        attendees=members,
        location="Restaurant",
        tag="Social",
    )
    return {"Calendar": calendar.get_state()}


def equivalent(actual, expected):
    return scoring._equivalent(
        scoring.business_state(actual, set()), scoring.business_state(expected, set())
    )


@pytest.mark.parametrize(
    "actual,expected,passed",
    [
        ([OTHER], [SELF, OTHER], False),
        ([SELF, OTHER], [OTHER], False),
        ([], [SELF], False),
        ([SELF], [], False),
        ([OTHER], [OTHER], True),
        ([OTHER, SELF], [SELF, OTHER], True),
        ([SELF, OTHER, EXTRA], [SELF, OTHER], False),
        ([SELF, EXTRA], [SELF, OTHER], False),
    ],
)
def test_native_calendar_and_env_require_the_explicit_membership(
    actual, expected, passed
):
    left, right = calendar_state(actual), calendar_state(expected)
    original = copy.deepcopy((left, right))
    assert next(iter(left["Calendar"]["events"].values()))["attendees"] == actual
    assert equivalent(left, right) is passed
    assert (left, right) == original


@pytest.mark.parametrize("app_name", ["Messages", "Chats"])
@pytest.mark.parametrize("title", [None, "Friends"])
def test_native_group_creation_explicit_or_omitted_self_has_equal_env_state(
    app_name, title
):
    def group(members):
        app = MessagingAppV2(
            name=app_name,
            current_user_id="1000",
            current_user_name="Owner",
            mode=MessagingAppMode.PHONE_NUMBER
            if app_name == "Messages"
            else MessagingAppMode.NAME,
            id_to_name={"1000": "Owner", "1001": "Alice", "1002": "Bob"},
        )
        app.create_group_conversation(members, title)
        return {app_name: app.get_state()}

    actual, expected = group(["1001", "1002"]), group(["1000", "1001", "1002"])
    assert equivalent(actual, expected)
    next(iter(actual[app_name]["conversations"].values()))["participant_ids"].remove(
        "1000"
    )
    assert not equivalent(actual, expected)


def test_formal_goal_rejects_missing_self_and_preserves_native_state(monkeypatch):
    actual, expected = calendar_state([OTHER]), calendar_state([SELF, OTHER])
    receipt = next(iter(expected["Calendar"]["events"]))
    original = copy.deepcopy((actual, expected))
    monkeypatch.setattr(
        scoring, "reference_execution", lambda *_: (expected, {"created": receipt})
    )
    tools = SimpleNamespace(
        source_snapshot=[],
        assets=None,
        db=SimpleNamespace(apps=actual),
        semantic_scoring=None,
        refresh_db=lambda **_: None,
        runtime=SimpleNamespace(spec=SimpleNamespace(events=[], source_id=TASK_ID)),
    )
    assert not scoring.check_goal(tools)
    assert tools.reference_bindings == {}
    assert (actual, expected) == original
    record = next(iter(actual["Calendar"]["events"].values()))
    record["attendees"] = [SELF, OTHER]
    assert scoring.check_goal(tools)
    assert tools.reference_bindings["created"] == record["event_id"]
