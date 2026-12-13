"""Parameter equivalence must follow the executing tool, not Python truthiness."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from realbench.diagnostics.execution.checks import compare_args, hard_check
from realbench.diagnostics.execution.effects import EffectEvaluator
from realbench.diagnostics.execution.matching import match_operations
from realbench.domains.gaia2.vendor.apps.calendar import CalendarApp
from realbench.domains.gaia2.vendor.apps.contacts import ContactsApp
from realbench.domains.gaia2.vendor.apps.email_client import (
    Email,
    EmailClientV2,
    EmailFolderName,
)
from realbench.domains.gaia2.vendor.apps.messaging_v2 import MessagingAppV2
from realbench.domains.gaia2.vendor.apps.sandbox_file_system import (
    SandboxLocalFileSystem,
)


def checked(tool, field, actual, expected, *, provided=True):
    rows = compare_args(tool, {field: actual} if provided else {}, {field: expected})
    return next(row for row in rows if row["parameter"] == field)


@pytest.mark.parametrize(
    "tool", ["EmailClientApp__send_email", "EmailClientApp__reply_to_email"]
)
@pytest.mark.parametrize("actual,provided", [(None, True), (None, False), ([], True)])
@pytest.mark.parametrize("expected", [None, []])
def test_optional_email_attachments_share_the_same_no_attachment_meaning(
    tool, actual, provided, expected
):
    row = checked(tool, "attachment_paths", actual, expected, provided=provided)
    assert row["passed"] is True
    assert row["actual"] == actual and row["expected"] == expected
    if not provided or actual is None or expected is None:
        assert row["reason"] == "tool_argument_equivalence"
        assert row["comparison_actual"] == row["comparison_expected"] == []
        assert row["actual_provided"] is provided


@pytest.mark.parametrize(
    "actual,expected",
    [
        (None, ["report.pdf"]),
        ([], ["report.pdf"]),
        (["extra.pdf"], []),
        (["wrong.pdf"], ["report.pdf"]),
    ],
)
def test_missing_extra_or_wrong_attachments_still_fail(actual, expected):
    assert (
        checked("EmailClientApp__send_email", "attachment_paths", actual, expected)[
            "passed"
        ]
        is False
    )


@pytest.mark.parametrize("actual", ["", False, 0, {}])
def test_invalid_empty_values_are_not_treated_as_no_attachment(actual):
    row = checked("EmailClientApp__reply_to_email", "attachment_paths", actual, [])
    assert "equivalence_rule" not in row
    assert row["passed"] is False


def test_generic_path_list_checker_and_missing_reference_remain_unchanged():
    assert hard_check("unordered_path_list_checker", None, []) is False
    rows = compare_args(
        "EmailClientApp__reply_to_email", {"attachment_paths": None}, {}
    )
    attachment = next(row for row in rows if row["parameter"] == "attachment_paths")
    assert attachment["passed"] is None
    assert attachment["reason"] == "missing_reference_parameter"


@pytest.mark.parametrize(
    "tool,field",
    [
        ("EmailClientApp__send_email", "cc"),
        ("EmailClientApp__send_email", "recipients"),
        ("EmailClientApp__forward_email", "recipients"),
        ("CalendarApp__add_calendar_event", "attendees"),
    ],
)
def test_proven_nullable_collections_are_explicitly_recorded(tool, field):
    row = checked(tool, field, None, [])
    assert row["passed"] is True
    assert row["comparison_actual"] == []
    assert checked(tool, field, None, [], provided=False)["passed"] is True


@pytest.mark.parametrize(
    "tool,field",
    [
        ("EmailClientApp__reply_to_email", "folder_name"),
        ("EmailClientApp__forward_email", "folder_name"),
        ("EmailClientApp__delete_email", "folder_name"),
        ("EmailClientApp__download_attachments", "folder_name"),
        ("EmailClientApp__move_email", "source_folder_name"),
        ("EmailClientApp__move_email", "dest_folder_name"),
    ],
)
def test_mail_folder_case_follows_enum_lookup(tool, field):
    row = checked(tool, field, "tRaSh", "TRASH")
    assert row["passed"] is True and row["reason"] == "tool_argument_equivalence"
    assert row["actual"] == "tRaSh" and row["comparison_actual"] == "TRASH"
    assert checked(tool, field, "inbox", "TRASH")["passed"] is False
    assert checked(tool, field, None, "INBOX")["passed"] is False
    assert checked(tool, field, "not-a-folder", "INBOX")["passed"] is False


@pytest.mark.parametrize("field", ["gender", "status"])
def test_new_contact_uses_unknown_as_the_default_enum(field):
    row = checked("ContactsApp__add_new_contact", field, None, "Unknown")
    assert row["passed"] is True and row["comparison_actual"] == "Unknown"
    assert (
        checked("ContactsApp__add_new_contact", field, None, "Unknown", provided=False)[
            "passed"
        ]
        is True
    )
    assert (
        checked(
            "ContactsApp__add_new_contact",
            field,
            None,
            "Male" if field == "gender" else "Retired",
        )["passed"]
        is False
    )


def test_message_attachment_empty_string_is_not_equivalent_to_null():
    row = checked("MessagingAppV2__send_message", "attachment_path", "", None)
    assert row["passed"] is False and "equivalence_rule" not in row
    app = MessagingAppV2()
    app.current_user_id = "owner"
    assert not hasattr(app._create_message("owner", "Text.", None), "attachment_name")
    with pytest.raises(ValueError, match="does not exist"):
        app._create_message("owner", "Text.", "")


@pytest.mark.parametrize(
    "actual,expected,passed",
    [
        (["Koenraad"], ["Self", "Koenraad"], False),
        (["Self", "Koenraad"], ["Koenraad"], False),
        ([], ["Self"], False),
        (["Self"], [], False),
        (["Wrong"], [], False),
        (["Self", "Wrong"], ["Self"], False),
        (["Koenraad", "Self"], ["Self", "Koenraad"], True),
        (None, [], True),
        ([], None, True),
    ],
)
def test_calendar_attendees_match_full_reference_without_implicit_self(
    actual, expected, passed
):
    rows = compare_args(
        "CalendarApp__add_calendar_event",
        {"attendees": actual},
        {"attendees": expected},
        user_name="Self",
    )
    row = next(row for row in rows if row["parameter"] == "attendees")
    assert row["checker"] == "unordered_list_checker"
    assert row["passed"] is passed


def test_calendar_attendee_policy_does_not_need_a_guessed_user_identity():
    assert (
        checked(
            "CalendarApp__add_calendar_event", "attendees", ["Other"], ["Self", "Other"]
        )["passed"]
        is False
    )


@pytest.mark.parametrize("method", ["send_email", "reply_to_email"])
def test_actual_mail_tool_normalizes_null_omitted_and_empty_list(method):
    states = []
    for attachment_args in [{}, {"attachment_paths": None}, {"attachment_paths": []}]:
        app = EmailClientV2(user_email="owner@gaia2mail.com")
        app.folders[EmailFolderName.INBOX].add_email(
            Email(
                email_id="incoming",
                sender="marie@gaia2mail.com",
                recipients=[app.user_email],
                subject="Agenda",
                content="Please reply.",
            )
        )
        args = {"content": "No attachments."} | attachment_args
        if method == "send_email":
            args.update(recipients=["marie@gaia2mail.com"], subject="Agenda")
        else:
            args.update(email_id="incoming", folder_name="inbox")
        identity = getattr(app, method)(**args)
        sent = app.folders[EmailFolderName.SENT].get_email_by_id(identity)
        states.append((sent.recipients, sent.content, sent.attachments))
    assert states[0] == states[1] == states[2]
    assert states[0][2] == {}


def test_actual_contact_and_calendar_defaults_support_the_new_rules():
    for optional in [
        {},
        {"gender": None, "status": None},
        {"gender": "Unknown", "status": "Unknown"},
    ]:
        app = ContactsApp()
        identity = app.add_new_contact(
            first_name="Marie", last_name="Dubois", **optional
        )
        assert app.contacts[identity].gender.value == "Unknown"
        assert app.contacts[identity].status.value == "Unknown"
    for optional in [{}, {"attendees": None}, {"attendees": []}]:
        calendar = CalendarApp()
        identity = calendar.add_calendar_event(
            title="Meeting",
            start_datetime="2024-10-19 14:00:00",
            end_datetime="2024-10-19 15:00:00",
            **optional,
        )
        assert calendar.events[identity].attendees == []


@pytest.mark.parametrize(
    "method",
    [
        "reply_to_email",
        "forward_email",
        "delete_email",
        "download_attachments",
        "move_email",
    ],
)
def test_real_mail_operations_accept_folder_case_variations(method):
    results = []
    for folder in ["INBOX", "inbox", "InBoX"]:
        app = EmailClientV2(user_email="owner@gaia2mail.com")
        app.folders[EmailFolderName.INBOX].add_email(
            Email(
                email_id="incoming",
                sender="marie@gaia2mail.com",
                recipients=[app.user_email],
                subject="Agenda",
                content="Original.",
            )
        )
        kwargs = {"email_id": "incoming", "folder_name": folder}
        if method == "reply_to_email":
            kwargs["content"] = "Reply."
        elif method == "forward_email":
            kwargs["recipients"] = ["lucas@gaia2mail.com"]
        elif method == "move_email":
            kwargs = {
                "email_id": "incoming",
                "source_folder_name": folder,
                "dest_folder_name": "tRaSh",
            }
        getattr(app, method)(**kwargs)
        results.append(
            {
                name.value: [
                    (m.sender, m.recipients, m.subject, m.content, m.attachments)
                    for m in data.emails
                ]
                for name, data in app.folders.items()
            }
        )
    assert results[0] == results[1] == results[2]


def test_equivalence_is_used_during_matching_and_keeps_original_dictionaries():
    reference = [
        {
            "id": "ref",
            "tool": "EmailClientApp__reply_to_email",
            "args": {"email_id": "incoming", "attachment_paths": []},
        }
    ]
    actual = [
        {
            "id": "call",
            "tool": "EmailClientApp__reply_to_email",
            "args": {"email_id": "incoming", "attachment_paths": None},
        }
    ]
    original = deepcopy((reference, actual))
    match = match_operations(reference, actual)
    assert match["pairs"] == {0: 0}
    row = next(c for c in match["checks"][0] if c["parameter"] == "attachment_paths")
    assert row["passed"] is True and row["actual"] is None
    assert (reference, actual) == original


@pytest.mark.parametrize("mode", ["r", "w", "a", "x"])
def test_files_open_explicit_text_flag_is_equivalent(mode, tmp_path):
    fs = SandboxLocalFileSystem(sandbox_dir=str(tmp_path))
    results = []
    try:
        for value in [mode, mode + "t"]:
            path = f"mode-{value}.txt"
            if mode in {"r", "a"}:
                with fs.open(path, "w") as handle:
                    handle.write("existing")
            with fs.open(path, value) as handle:
                assert isinstance(
                    handle.read() if mode == "r" else handle.write("text"),
                    str if mode == "r" else int,
                )
            with fs.open(path, "r") as handle:
                results.append(handle.read())
        assert results[0] == results[1]
        row = checked("SandboxLocalFileSystem__open", "mode", mode + "t", mode)
        assert row["passed"] is True and row["reason"] == "tool_argument_equivalence"
    finally:
        fs.local_fs.rm(fs.tmpdir, recursive=True)


@pytest.mark.parametrize(
    "actual,expected", [("rb", "r"), ("w", "a"), ("w+", "w"), ("x", "w"), (None, "rb")]
)
def test_distinct_file_modes_are_not_collapsed(actual, expected):
    assert (
        checked("SandboxLocalFileSystem__open", "mode", actual, expected)["passed"]
        is False
    )


def test_contact_state_enum_serialization_is_not_treated_as_a_different_value():
    evaluator = object.__new__(EffectEvaluator)
    evaluator.grader = SimpleNamespace(user_name="")
    expected = {"gender": "Unknown", "status": "Retired"}
    record = {"gender": "Gender.UNKNOWN", "status": "Status.RETIRED"}
    before = deepcopy(record)
    context = {
        "operation": {"tool": "ContactsApp__add_new_contact"},
        "args": expected,
        "parameter_checks": [],
        "call": {"args": {"gender": None, "status": "Retired"}},
    }
    result = evaluator.record_checks(context, record)
    assert all(row["passed"] for row in result)
    assert (
        next(row for row in result if row["field"] == "status")["reason"]
        == "stored_enum_representation"
    )
    assert record == before
    # A serialized state value is not a valid API argument spelling.
    assert (
        checked("ContactsApp__add_new_contact", "gender", "Gender.UNKNOWN", "Unknown")[
            "passed"
        ]
        is False
    )
