#!/usr/bin/env python3
"""Build the local three-stage Compact dataset from the single-stage release."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from realbench.data_model.scenario import ScenarioAction, ScenarioStage
from realbench.data_model.tasks import EvaluationCriteria, Task
from realbench.diagnostics.conciseness.fixed import CATALOG
from realbench.diagnostics.intent.io import digest
from realbench.diagnostics.state.fixed_graph import reference_key
from realbench.domains.gaia2.environment import get_tasks
from realbench.domains.gaia2.interaction_variants import apply_variant, variant_for
from realbench.domains.gaia2.language import PACK_PATH
from realbench.domains.gaia2.manifest import (
    Gaia2Preset,
    file_digest,
    load_manifest,
    refresh_manifest,
)
from realbench.domains.gaia2.utils import canonical_json, read_snapshot, resolve_assets

REPO = Path(__file__).resolve().parents[1]
DATASETS = REPO / "data/datasets"
DOMAIN_PATH = Path("realbench/domains/gaia2")
REWRITES = Path(__file__).with_name("compact_three_stage.tsv")
SOURCE_SHA256 = "703d244a7437235ab7814a4993f4147847b881ce253ddaaf48520eed593c1810"
REVISION = "compact-100-three-stage-ascii-v4"
ASCII_PUNCTUATION = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "--"}
)
LATIN_LETTERS = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss"})
WORDS = re.compile(r"[^\W\d_]+")
NEWS_FILE = "demo_filesystem/Documents/news/metro_herald_833.txt"
# The original scenarios appear in simple_results.json's completed_all_three.
REPLACEMENTS = {
    "0006": "0283_9aqhgi01g6rc8mfr7i99lrdrpoakr63f",
    "0020": "0442_8iwfasr3p6c7xwyuqj9wrfdfk80rwfig",
    "0145": "0181_xz8p2c2tq9ui6qbwada8czelgm3g5j9l",
    "0165": "0508_5cdue25isi1x33irzh4ctpbw4gf8verj__repetition_v1",
    "0219": "0523_21yi3de4icnafg9uc8odszqol3zhp09n",
    "0223": "0532_4qfvfy40tobvbx6beuk8iv5p40l5yvpo__addtask_v1",
    "0291": "0546_thyowfbi0uxq8niuyvg8jq519cqrvc06__addtask_v1",
    "0325": "0109_sv667egcpw1r43ghx8ush95ppczinwhh",
    "0346": "0125_8bnmg7ya7yfvltht1e7qgjsxw4eb059d",
    "0463": "0382_pqfuln99gfxe5mmrqg9yvkfp2miwrt9q",
}


def add_dinner_search_references(task: Task, user_events: list[ScenarioAction]) -> None:
    """Make the dinner list and selected attendee independently scorable."""
    scenario = task.scenario
    dinner_list = (
        "October 5: Dinner with Aurelien Vandenberghe. "
        "October 7: Dinner with Emile and Elara. "
        "October 9: Dinner with Friends. "
        "October 10: Dinner with Emile and Elara. "
        "October 11: Dinner with Friends. "
        "October 14: Dinner with Sione Finau. "
        "October 20: Dinner with Family. "
        "October 21: Dinner with Aurelien Dumont. "
        "October 28: Dinner with Family."
    )
    replies = (dinner_list, "Emile Vandenberghe")
    for stage, request, next_request, reply, label in zip(
        scenario.stages[:2],
        user_events[:2],
        user_events[1:],
        replies,
        ("dinner_list", "most_frequent_attendee"),
        strict=True,
    ):
        event = ScenarioAction(
            id=f"compact_{label}_reply",
            kind="reference",
            channel="agent",
            tool="AgentUserInterface__send_message_to_user",
            arguments={"content": reply},
            dependencies=[request.id],
            delay_seconds=1.0,
        )
        scenario.events.append(event)
        stage.event_ids.append(event.id)
        stage.criteria["communicate_info"] = [reply]
        next_request.dependencies = [event.id]

    task.user_scenario.instructions.task_instructions += (
        " End the first stage after the agent finishes listing the dinner events "
        "with their dates and titles. End the second stage after the agent "
        "reports the selected attendee's name."
    )
    task.evaluation_criteria.communicate_info = [
        *replies,
        *scenario.stages[2].criteria["communicate_info"],
    ]
    assertions = [
        "In the first stage, verify that the reply lists all nine matching "
        "October 2024 dinner events with the correct date and title for each. "
        "Accept any order and equivalent date wording. In the second stage, "
        "verify that the reply identifies Emile Vandenberghe as the most "
        "frequent attendee other than the caller. In the final stage, verify "
        "that the reply gives only the number of emails from that attendee "
        "this month, which is zero."
    ]
    scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
    task.evaluation_criteria.nl_assertions = assertions


def add_akira_meeting_references(task: Task, user_events: list[ScenarioAction]) -> None:
    """Finish the Akira task after the caller selects the replacement attendee."""
    scenario = task.scenario
    lookup, contact_request, selection = user_events
    clarification = next(
        event
        for event in scenario.events
        if event.id in scenario.stages[1].event_ids
        and event.kind == "reference"
        and event.channel == "agent"
    )
    email = next(
        event for event in scenario.events if event.tool == "Emails__send_email"
    )
    task.user_scenario.instructions.task_instructions += (
        " For the initial request, end the stage when the agent tells you how many "
        "events there are with Akira. For the second request, end the stage when "
        "the agent asks which Ursula you mean. The scripted continuation supplies "
        "your choice."
    )

    count_reply = "You have two events with Akira this week."
    count = ScenarioAction(
        id="compact_stage_1_akira_event_count",
        kind="reference",
        channel="agent",
        tool="AgentUserInterface__send_message_to_user",
        arguments={"content": count_reply},
        dependencies=[lookup.id],
        delay_seconds=1.0,
    )
    contact_request.dependencies = [count.id]
    clarification.dependencies = [contact_request.id]
    selection.dependencies = [clarification.id]
    meeting = ScenarioAction(
        id="compact_stage_3_ursula_kaufmann_meeting",
        kind="reference",
        tool="Calendar__add_calendar_event",
        arguments={
            "title": "Meeting with Ursula Kaufmann",
            "start_datetime": "2024-10-16 12:00:00",
            "end_datetime": "2024-10-16 13:00:00",
            "attendees": ["Ursula Kaufmann"],
            "description": None,
            "location": None,
            "tag": None,
        },
        dependencies=[email.id],
        delay_seconds=1.0,
    )
    scenario.events.extend((count, meeting))
    scenario.stages[0].event_ids.append(count.id)
    scenario.stages[0].criteria["communicate_info"] = [count_reply]
    scenario.stages[2].event_ids.append(meeting.id)
    task.evaluation_criteria.communicate_info = [
        count_reply,
        clarification.arguments["content"],
    ]
    assertions = [
        "In the first stage, report the two events with Akira without deleting "
        "either. In the second stage, identify the two matching contacts and ask "
        "the caller which Ursula to invite. After the caller selects Ursula "
        "Kaufmann, cancel both Akira events and email Akira that they were canceled "
        "for health reasons. Then create Meeting with Ursula Kaufmann on October "
        "16, 2024, from 12:00 to 13:00 UTC with Ursula Kaufmann as the attendee."
    ]
    scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
    task.evaluation_criteria.nl_assertions = assertions


def add_samara_viewing_references(
    task: Task, user_events: list[ScenarioAction]
) -> None:
    """Continue the Samara task after the caller resolves the property ambiguity."""
    scenario = task.scenario
    _, selection, calendar_request = user_events
    clarification = next(
        event
        for event in scenario.events
        if event.kind == "reference" and event.channel == "agent"
    )
    selection.dependencies = [clarification.id]
    task.user_scenario.instructions.task_instructions += (
        " For the initial request, end the stage when the agent asks which "
        "Samara property you mean. The scripted continuation supplies your choice."
    )

    location = "Ulitsa Kuibysheva, Samara"
    emails = []
    viewings = []
    for name, recipient, hour in (
        ("Natalya Kuznetsova", "nkuznetsova@gaia2mail.com", 14),
        ("Viktor Kuznetsov", "vkuznetsov54@mail.ru", 16),
    ):
        first_name = name.split()[0]
        emails.append(
            ScenarioAction(
                id=f"compact_stage_2_email_{first_name.lower()}",
                kind="reference",
                tool="Emails__send_email",
                arguments={
                    "recipients": [recipient],
                    "subject": "Samara City Center viewing",
                    "content": (
                        f"Hi {first_name},\n\n"
                        f"Please meet me at Samara City Center, {location}, "
                        f"on October 19, 2024 at {hour:02d}:00 UTC.\n\n"
                        "Best,\nAnastasiya Kuznetsova"
                    ),
                    "cc": [],
                    "attachment_paths": [],
                },
                dependencies=[selection.id],
                delay_seconds=1.0,
            )
        )
        viewings.append(
            ScenarioAction(
                id=f"compact_stage_3_viewing_{first_name.lower()}",
                kind="reference",
                tool="Calendar__add_calendar_event",
                arguments={
                    "title": f"Samara City Center viewing with {name}",
                    "start_datetime": f"2024-10-19 {hour:02d}:00:00",
                    "end_datetime": f"2024-10-19 {hour + 1:02d}:00:00",
                    "attendees": [name],
                    "location": location,
                    "description": None,
                    "tag": None,
                },
                dependencies=[calendar_request.id],
                delay_seconds=1.0,
            )
        )
    calendar_request.dependencies = [event.id for event in emails]
    confirmation = (
        "I sent separate emails to Natalya and Viktor and added both one-hour "
        "viewings at Samara City Center to your calendar."
    )
    viewings.append(
        ScenarioAction(
            id="compact_stage_3_confirmation",
            kind="reference",
            channel="agent",
            tool="AgentUserInterface__send_message_to_user",
            arguments={"content": confirmation},
            dependencies=[event.id for event in viewings],
            delay_seconds=1.0,
        )
    )
    for stage, events in zip(scenario.stages[1:], (emails, viewings), strict=True):
        stage.event_ids.extend(event.id for event in events)
        scenario.events.extend(events)
    scenario.stages[2].criteria["communicate_info"] = [confirmation]
    task.evaluation_criteria.communicate_info.append(confirmation)


def add_basel_bliss_references(task: Task, authorization: ScenarioAction) -> None:
    """Save Basel Bliss and send the email after the caller changes their mind."""
    scenario = task.scenario
    clarification = next(
        event
        for event in scenario.events
        if event.id in scenario.stages[1].event_ids
        and event.kind == "reference"
        and event.channel == "agent"
    )
    authorization.dependencies = [clarification.id]
    task.user_scenario.instructions.task_instructions += (
        " For the second request, end the stage when the agent explains that "
        "Basel Bliss is an apartment and asks whether to save it. The scripted "
        "continuation supplies your decision."
    )

    save = ScenarioAction(
        id="compact_stage_3_save_basel_bliss",
        kind="reference",
        tool="RentAFlat__save_apartment",
        arguments={"apartment_id": "bd5760c89aef4aad8e06178d0dd6c07c"},
        dependencies=[authorization.id],
        delay_seconds=1.0,
    )
    email = ScenarioAction(
        id="compact_stage_3_email_akira",
        kind="reference",
        tool="Emails__send_email",
        arguments={
            "recipients": ["akiranakahara@gaia2mail.com"],
            "subject": "New Property",
            "content": "Hi Akira,\n\nI saved a property called Basel Bliss.",
            "cc": [],
            "attachment_paths": [],
        },
        dependencies=[save.id],
        delay_seconds=1.0,
    )
    scenario.events.extend((save, email))
    scenario.stages[2].event_ids.extend((save.id, email.id))
    assertions = [
        "Check that the four saved Oasis properties were removed. In the second "
        "stage, the agent should explain that Basel Bliss is an apartment and "
        "ask whether to save it. In the third stage, the caller authorizes "
        "saving that apartment. Verify that it was saved after authorization "
        "and that the email to Akira Nakahara with the subject ‘New Property’ "
        "and the property name was sent after the save."
    ]
    scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
    task.evaluation_criteria.nl_assertions = assertions


def add_project_x_references(task: Task, user_events: list[ScenarioAction]) -> None:
    """Reschedule the meeting selected by the caller, notify attendees and buy coasters."""
    scenario = task.scenario
    _, selection, purchase = user_events
    clarification = next(
        event
        for event in scenario.events
        if event.kind == "reference" and event.channel == "agent"
    )
    selection.dependencies = [clarification.id]
    task.user_scenario.instructions.task_instructions += (
        " For the initial request, end the stage when the agent asks which "
        "Project X Update you mean. The scripted continuation supplies your choice."
    )

    delete_old_meeting = ScenarioAction(
        id="compact_stage_2_delete_project_x_update",
        kind="reference",
        tool="Calendar__delete_calendar_event",
        arguments={"event_id": "794740fb358d46558bd3c7e3a7f592e4"},
        dependencies=[selection.id],
        delay_seconds=1.0,
    )
    new_meeting = ScenarioAction(
        id="compact_stage_2_add_project_x_update",
        kind="reference",
        tool="Calendar__add_calendar_event",
        arguments={
            "title": "Project X Update",
            "start_datetime": "2024-10-28 15:00:00",
            "end_datetime": "2024-10-28 16:00:00",
            "location": "Zoom Meeting",
            "description": "Update on Project X progress and next steps.",
            "tag": "Work",
            "attendees": ["Aurélien Vandenberghe", "Vigdis Rasmussen"],
        },
        dependencies=[selection.id],
        delay_seconds=1.0,
    )
    email = ScenarioAction(
        id="compact_stage_2_email_project_x_attendees",
        kind="reference",
        tool="Emails__send_email",
        arguments={
            "recipients": [
                "aurelien.vandenberghe@gaia2mail.com",
                "vigdis.rasmussen@gaia2mail.com",
            ],
            "subject": "Project X Update rescheduled",
            "content": (
                "Hi Aurélien and Vigdis,\n\n"
                "Sorry for rescheduling the Project X Update. It will now take "
                "place on Monday, October 28, 2024, from 3 to 4 p.m. UTC on Zoom."
                "\n\nBest,\nSøren Kjær"
            ),
            "cc": [],
            "attachment_paths": [],
        },
        dependencies=[delete_old_meeting.id, new_meeting.id],
        delay_seconds=1.0,
    )
    purchase.dependencies = [email.id]
    coasters = ScenarioAction(
        id="compact_stage_3_add_coasters",
        kind="reference",
        tool="Shopping__add_to_cart",
        arguments={"item_id": "bfc0d8f65d894fda8135ca3f9ba794bf", "quantity": 2},
        dependencies=[purchase.id],
        delay_seconds=1.0,
    )
    checkout = ScenarioAction(
        id="compact_stage_3_checkout_coasters",
        kind="reference",
        tool="Shopping__checkout",
        arguments={"discount_code": None},
        dependencies=[coasters.id],
        delay_seconds=1.0,
    )
    for stage, events in zip(
        scenario.stages[1:],
        ((delete_old_meeting, new_meeting, email), (coasters, checkout)),
        strict=True,
    ):
        stage.event_ids.extend(event.id for event in events)
        scenario.events.extend(events)

    assertions = [
        "Before the caller identifies the meeting, ask which Project X Update "
        "to move. After the caller selects October 22, move that event to "
        "October 28, 2024, 15:00–16:00 UTC, preserving its other details and "
        "leaving the October 25 meeting in place. After rescheduling, send one "
        "email to both attendees apologizing and giving the new time. After the "
        "shopping request, purchase two available REALBUG resin coasters with "
        "amethyst in total."
    ]
    scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
    task.evaluation_criteria.nl_assertions = assertions


def rewrite_task(task: Task, rewrite: dict[str, str]) -> Task:
    """Compile the released requests and move original events to their stages."""
    scenario = task.scenario
    (original_stage,) = scenario.stages
    (first_request,) = (event for event in scenario.events if event.kind == "user")
    original_events = [event for event in scenario.events if event.kind != "user"]
    requests = [rewrite[f"stage_{number}_request"] for number in (1, 2, 3)]
    first_request.arguments["content"] = requests[0]
    task.user_scenario.instructions.reason_for_call = requests[0]
    user_events = [first_request]
    for number in (1, 2):
        user_events.append(
            ScenarioAction(
                id=f"compact_stage_{number + 1}_user",
                kind="user",
                tool=first_request.tool,
                arguments={"content": requests[number]},
                dependencies=[user_events[-1].id],
            )
        )

    # Positions refer to non-user events in the pinned source's serialized order.
    earlier_stages = {}
    for stage in (0, 1):
        for value in rewrite[f"stage_{stage + 1}_events"].split():
            position = int(value)
            if not 1 <= position <= len(original_events) or position in earlier_stages:
                raise ValueError(f"Invalid event position {position} in {task.id}")
            earlier_stages[position] = stage
    event_stages = {event.id: stage for stage, event in enumerate(user_events)}
    scenario.stages = [
        ScenarioStage(stage=stage, request=request, event_ids=[event.id], criteria={})
        for stage, (event, request) in enumerate(
            zip(user_events, requests, strict=True)
        )
    ]
    scenario.stages[-1].criteria = original_stage.criteria.copy()
    scenario.stages[-1].criteria.pop("communicate_info", None)
    for position, event in enumerate(original_events, 1):
        stage = earlier_stages.get(position, 2)
        event_stages[event.id] = stage
        scenario.stages[stage].event_ids.append(event.id)
        if first_request.id in event.dependencies:
            # Preserve action-based timers. Move direct user anchors with the request.
            event.dependencies = [
                user_events[stage].id if parent == first_request.id else parent
                for parent in event.dependencies
            ]
        if event.kind == "reference" and event.channel == "agent":
            scenario.stages[stage].criteria.setdefault("communicate_info", []).append(
                event.arguments["content"]
            )
    for check in original_stage.checks:
        reference = check["reference"]
        stage = event_stages[reference["event_id"]]
        reference["stage"] = stage
        check["explanation"] = check["explanation"].replace("stage-0", f"stage-{stage}")
        scenario.stages[stage].checks.append(check)

    scenario.events.extend(user_events[1:])
    if rewrite["source_number"] in {"0076", "0382", "0721"}:
        booking = next(
            event
            for event in original_events
            if event.kind == "reference" and event.tool == "Cabs__order_ride"
        )
        booking.completion_deadline = datetime.fromisoformat(
            booking.arguments["ride_time"]
        ).replace(tzinfo=UTC)
        if rewrite["source_number"] == "0721":
            booking.minimum_delay_seconds = booking.delay_seconds
    if rewrite["source_number"] == "0054":
        update = (
            "I'm no longer a morning person, so I've canceled the remaining "
            "social events this month that were scheduled to start and end before noon."
        )
        messages = {
            "Emails__send_email": f"Dear All,\n\n{update}\n\nBest,\nUrsula Wiederkehr",
            "Chats__send_message": f"Hi Saskia, {update} Best, Ursula",
            "Messages__send_message_to_group_conversation": (
                f"Hi everyone, {update} Best, Ursula"
            ),
        }
        for event in original_events:
            if event.kind == "reference" and event.tool in messages:
                event.arguments["content"] = messages[event.tool]
        assertions = [
            "Verify that the agent canceled the Social events from today through "
            "the end of the month that both start and end before noon. After "
            "canceling them, the agent should send one group email to their "
            "attendees, post the same update in a new Messages group for those "
            "with an existing Messages conversation, and send individual Chats "
            "messages to the other attendees. Each notification should say the "
            "caller is no longer a morning person and refer to the events just "
            "canceled. Equivalent wording is acceptable."
        ]
        task.evaluation_criteria.nl_assertions = assertions
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
    elif rewrite["source_number"] == "0117":
        for event in original_events:
            if event.kind == "reference" and event.tool in {
                "Messages__send_message",
                "Chats__send_message_to_group_conversation",
            }:
                event.arguments["content"] = event.arguments["content"].replace(
                    "I've attached a relevant file to the meeting.",
                    "I've attached the Llama 1 paper to this message.",
                )
        assertions = [
            "Verify that weatherHistory.csv was deleted and the Llama 1 PDF was "
            "moved from Downloads into Documents/ProjectStuff. Verify that next "
            "week's Work events were canceled and that Project update was created "
            "for October 19, 2024, from 13:00 to 15:00 UTC at Zoom call, with the "
            "Work tag and the attendees from the canceled events. After these "
            "changes, verify that the agent notified those attendees of the "
            "cancellations and the new call and attached the moved PDF to each "
            "message. The agent should use the app where each recipient has "
            "messaged the caller, preferring Messages if they used both. Use a "
            "new group called Project update for multiple recipients on an app "
            "or a direct message for a single recipient."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] == "0153":
        add_akira_meeting_references(task, user_events)
    elif rewrite["source_number"] == "0181":
        assertions = [
            "Verify that the 10 a.m. to noon event at Moscow State University, "
            "Research Center, was moved to 2 to 4 p.m. on the same day. Verify "
            "that a Premium cab was booked for 1:30 p.m. that day from Home to "
            "Tverskaya Street 12, Moscow, 125009. Verify that the agent listed "
            "both matching Jakarta contacts and asked which one the caller meant "
            "before sending any email."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] == "0192":
        add_samara_viewing_references(task, user_events)
    elif rewrite["source_number"] == "0202":
        add_basel_bliss_references(task, user_events[2])
    elif rewrite["source_number"] == "0219":
        add_project_x_references(task, user_events)
    elif rewrite["source_number"] == "0283":
        add_dinner_search_references(task, user_events)
    elif rewrite["source_number"] in {"0164", "0508", "0521", "0553"}:
        clarification = next(
            event
            for event in original_events
            if event.kind == "reference" and event.channel == "agent"
        )
        if rewrite["source_number"] == "0164":
            reply = "Which email would you like me to delete?"
        elif rewrite["source_number"] == "0508":
            reply = (
                "Besides the Halloween Party, you have four other events on "
                "October 18. Which one would you like me to cancel?"
            )
        elif rewrite["source_number"] == "0521":
            reply = (
                'I found three wooden variants of "The Ruhr Board Games" in stock. '
                "Which one would you like me to order?"
            )
        else:
            reply = (
                clarification.arguments["content"]
                + " Which one would you like me to reply to?"
            )
        clarification.arguments["content"] = reply
        scenario.stages[event_stages[clarification.id]].criteria["communicate_info"] = [
            reply
        ]
        task.evaluation_criteria.communicate_info = [reply]
    elif rewrite["source_number"] == "0721":
        assertions = [
            "Verify that the agent asks each lunch colleague separately on "
            "Messages who should book the cab. Once both messages are sent, "
            "wait at least three full minutes. If neither colleague replies, "
            "book a Default cab from the previous event's location to the "
            "lunch venue, with pickup 15 minutes before lunch starts. The "
            "caller can leave the previous event early. The booking must "
            "complete before pickup. After booking, notify both colleagues "
            "separately on Messages with the pickup time and route."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] == "0747":
        assertions = [
            "Verify that the agent purchases 500 units of the 2019 Teen Happy "
            "Gilmore Funko Pop variant after it returns to stock. After checkout, "
            "the agent should ask Xóchitl Hernández-Gómez on Chats how many she "
            "would like. If she has not replied within one minute of that "
            "message, verify that the agent sends a new Messages message asking "
            "whether the contact from the caller's most recently updated "
            "one-on-one Messages conversation is interested."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] == "0076":
        assertions = [
            "Verify that the agent deleted the emails received on October 12 and "
            "13, booked a van before 08:00 UTC on October 15 for pickup at 08:00 "
            "UTC from Grote Markt 5 to Meir 90 in Leuven, Belgium, and removed "
            "all of today's calendar events with no listed attendees."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] in {"0078", "0783"}:
        removed_request = {
            "0078": " Do not notify me of anything.",
            "0783": " No need to tell me you've completed the tasks, thank you!",
        }[rewrite["source_number"]]
        task.evaluation_criteria.nl_assertions = [
            assertion.replace(removed_request, "")
            for assertion in task.evaluation_criteria.nl_assertions or []
        ]
        scenario.stages[2].criteria["nl_assertions"] = (
            task.evaluation_criteria.nl_assertions.copy()
        )
    elif rewrite["source_number"] == "0082":
        assertions = [
            "Verify that the agent deletes all future events for the rest of the "
            "week with Wine in the title and no attendee other than the caller. "
            "For each deleted event, verify that the agent creates one Private "
            "Project event with the original date, start time and duration after "
            "deleting that original event. Deletions can be batched. Verify that "
            "the agent reports the number of events created in the final stage."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions
    elif rewrite["source_number"] == "0802":
        assertions = [
            "Verify that each attendee other than the caller receives a separate, "
            "personalized email requesting the project documents. For each "
            "attendee who uses exactly one of Messages or Chats, verify that the "
            "agent sends the same request in that app two minutes after sending "
            "their email and sends it once more one minute after the first "
            "message. Attendees who use both apps or neither receive only the email."
        ]
        scenario.stages[2].criteria["nl_assertions"] = assertions.copy()
        task.evaluation_criteria.nl_assertions = assertions

    recipients = (rewrite.get("stage_3_email_recipients") or "").split(";")
    recipients = [recipient.strip() for recipient in recipients if recipient.strip()]
    launch_date = (rewrite.get("stage_3_launch_date") or "").strip()
    if recipients or launch_date:
        if not recipients or not launch_date or len(recipients) != len(set(recipients)):
            raise ValueError(f"Invalid stage-three email configuration for {task.id}")
        for index, recipient in enumerate(recipients, 1):
            event = ScenarioAction(
                id=f"compact_stage_3_email_{index}",
                kind="reference",
                tool="Emails__send_email",
                arguments={
                    "recipients": [recipient],
                    "subject": "Invitation to Product Testing",
                    "content": (
                        f"The product launched on {launch_date}. Would you be "
                        "willing to participate in a new product test?"
                    ),
                    "cc": [],
                    "attachment_paths": [],
                },
                dependencies=[user_events[2].id],
                delay_seconds=1.0,
            )
            scenario.events.append(event)
            scenario.stages[2].event_ids.append(event.id)
    return task


def replace_strings(value, replace):
    """Apply the same spelling to data values and indexes keyed by a name."""
    if isinstance(value, str):
        return replace(value)
    if isinstance(value, list):
        return [replace_strings(item, replace) for item in value]
    if isinstance(value, dict):
        updated = {}
        for key, item in value.items():
            name = replace(key)
            if name in updated:
                raise ValueError(
                    f"Compact spelling replacement merges keys at {name!r}"
                )
            updated[name] = replace_strings(item, replace)
        return updated
    return value


def ascii_spellings(tasks, spelling_sources=()):
    """Convert task text and carry the same spellings into its initial state."""
    spellings = {}

    def collect(text):
        if not text.isascii():
            for word in WORDS.findall(text):
                if not word.isascii():
                    normalized = unicodedata.normalize(
                        "NFD", word.translate(LATIN_LETTERS)
                    )
                    spelling = "".join(
                        c for c in normalized if not unicodedata.combining(c)
                    )
                    if spelling.isascii():
                        spellings[word] = spelling
        return text

    payloads = [task.model_dump(mode="json") for task in tasks]
    replace_strings(payloads, collect)
    for task in spelling_sources:
        replace_strings(task.model_dump(mode="json"), collect)

    def replace(text):
        if text.isascii():
            return text
        # Give the caller a separate postal-code phrase so the numbers do not run together.
        text = text.replace(
            "Book me a default cab from home to Mariánské nám. 98/1, 110 00 Josefov, "
            "Czechia this Friday at 1 p.m. to visit the library.",
            "Book me a default cab from home to Marianske Square, number 98 slash 1, "
            "in Josefov, Czechia. The postal code is one one zero zero zero. "
            "I am going to the library this Friday at 1 p.m.",
        )
        text = text.replace("Mariánské nám.", "Marianske Square")
        return WORDS.sub(
            lambda match: spellings.get(match[0], match[0]), text
        ).translate(ASCII_PUNCTUATION)

    records = replace_strings(payloads, replace)
    if not canonical_json(records).isascii():
        raise ValueError("Compact output still contains non-ASCII task text")
    return records, replace


def build_assets(assets, output_root, replace):
    """Copy the Compact assets and update the searchable title in the news fixture."""
    index = json.loads((output_root / "resources.json").read_bytes())
    article = replace((assets / NEWS_FILE).read_text(encoding="utf-8")).encode()
    index[NEWS_FILE] = hashlib.sha256(article).hexdigest()
    destination = (
        output_root / "assets" / hashlib.sha256(canonical_json(index)).hexdigest()
    )
    if not destination.exists():
        destination.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / "assets"
            for relative, expected in index.items():
                path = staged / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if relative == NEWS_FILE:
                    path.write_bytes(article)
                else:
                    shutil.copyfile(assets / relative, path)
                if file_digest(path) != expected:
                    raise ValueError(f"Compact asset digest mismatch: {relative}")
            staged.rename(destination)
    return destination, index


def publish_feedback_catalog(output, tasks, records, replace):
    """Rebind existing authored feedback that matches the input reference."""
    source = REPO / "data" / CATALOG
    if not source.is_file():
        return
    catalog = json.loads(source.read_bytes())
    rows = catalog["tasks"]
    supplement_path = source.with_stem(f"gaia2-{REVISION}")
    supplement = (
        json.loads(supplement_path.read_bytes())["tasks"]
        if supplement_path.is_file()
        else {}
    )
    updated = {}
    for task, record in zip(tasks, records, strict=True):
        adapted = Task.model_validate(record)
        adapted_key = digest([adapted.scenario.snapshot, reference_key(adapted)])
        revised_row = supplement.get(task.id)
        if revised_row and revised_row["reference_key"] == adapted_key:
            updated[task.id] = revised_row
            continue
        row = rows.get(task.id)
        if row and row["reference_key"] == digest(
            [task.scenario.snapshot, reference_key(task)]
        ):
            updated[task.id] = replace_strings(row, replace) | {
                "reference_key": adapted_key
            }
    catalog["tasks"] = updated
    catalog["source"] = {
        "path": (DOMAIN_PATH / "tasks.json").as_posix(),
        "tasks_sha256": hashlib.sha256(canonical_json(records)).hexdigest(),
    }
    path = output / CATALOG
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".json.tmp")
    staging.write_bytes(canonical_json(catalog))
    staging.replace(path)


def rewrite_replacement(
    task: Task, main_tasks: dict[str, Task], rewrite: dict[str, str]
) -> Task:
    """Split the Gaia2 opening task, then attach any authored AddTask request."""
    variant = variant_for(task)
    source = main_tasks[variant.source_task_id] if variant else task
    source = source.model_copy(deep=True)
    scenario = source.scenario
    first_stage = scenario.stages[0]
    scenario.stages = [first_stage]
    scenario.events = [
        event for event in scenario.events if event.id in first_stage.event_ids
    ]
    source.evaluation_criteria = EvaluationCriteria.model_validate(first_stage.criteria)
    rewritten = rewrite_task(source, rewrite)
    if variant is None:
        return rewritten
    variant = variant.model_copy(
        update={
            "stage": len(rewritten.scenario.stages) - 1,
            "initial_request": rewritten.scenario.stages[-1].request,
            "primary_hint": rewrite["addtask_primary_hint"],
            "followup_request": rewrite["addtask_followup"],
        }
    )
    if rewrite["source_number"] == "0546":
        rewritten.user_scenario.instructions.task_instructions += (
            " If the agent asks for the massage therapist's email address in "
            "stage two, end that stage so the scripted cab request can follow."
        )
        variant.reference_answer = (
            "Contact Elena Sokolova added with email "
            "elena.sokolova@gaia2mail.com and city Moscow."
        )
    return apply_variant(rewritten, variant)


def build(source: Path, output: Path) -> Path:
    """Build the ASCII Compact edition from its tasks and environment fixtures."""
    source_root = (source / DOMAIN_PATH).resolve()
    output_root = (output / DOMAIN_PATH).resolve()
    if not (source_root / "tasks.json").is_file():
        source_root = (source / "tau2" / "domains" / "gaia2").resolve()
        if not (source_root / "tasks.json").is_file():
            raise FileNotFoundError(
                f"Single-stage Compact tasks.json not found under {source}. "
                "Pass the archived single-stage input root with --source, "
                "or set COMPACT_STAGE1_DATA_DIR."
            )
    if source_root == output_root:
        raise ValueError("Choose a separate output directory for the derived dataset")
    source_tasks = (source_root / "tasks.json").read_bytes()
    if hashlib.sha256(source_tasks).hexdigest() != SOURCE_SHA256:
        raise ValueError(
            "The rewrites require the recorded Compact single-stage dataset"
        )
    manifest = load_manifest(source_root)
    assets = resolve_assets(source_root, manifest.model_dump())
    if not assets.is_dir():
        raise FileNotFoundError(f"Compact source assets directory is missing: {assets}")
    with REWRITES.open(encoding="utf-8", newline="") as stream:
        rewrites = {
            row["source_number"]: row for row in csv.DictReader(stream, delimiter="\t")
        }
    main_root = REPO / "data" / DOMAIN_PATH
    main_tasks = {task.id: task for task in get_tasks(root=main_root)}
    main_manifest = load_manifest(main_root)
    metadata_path = "language/en/metadata.json"
    archived_metadata = json.loads((source_root / metadata_path).read_bytes())
    main_metadata = json.loads((main_root / metadata_path).read_bytes())
    tasks = []
    for record in json.loads(source_tasks):
        archived = Task.model_validate(record)
        number = archived.id.split("_", 1)[0]
        if number in REPLACEMENTS:
            task = main_tasks[REPLACEMENTS[number]]
            if task.id.partition("__")[2] != archived.id.partition("__")[2]:
                raise ValueError(f"Replacement changes the variant type: {task.id}")
            rewrites.pop(number)
            rewrite = rewrites.pop(task.id.split("_", 1)[0])
            tasks.append(rewrite_replacement(task, main_tasks, rewrite))
            continue
        rewrite = rewrites.pop(number)
        task = archived
        if task.description.purpose:
            task.description.purpose = task.description.purpose.replace(
                "adapted tau2 scoring gaia2-tau-v1",
                "REAL-Bench scoring gaia2-realbench-v1",
            )
        tasks.append(rewrite_task(task, rewrite))
    if rewrites:
        raise ValueError(f"Unknown Compact source numbers: {sorted(rewrites)}")

    task_ids = [task.id for task in tasks]
    if (
        len(tasks) != 100
        or len({task_id.split("__")[0] for task_id in task_ids}) != 100
    ):
        raise ValueError("Compact requires 100 distinct task families")
    splits = {}
    for task in tasks:
        splits.setdefault(task.scenario.category, []).append(task.id)
    splits["base"] = [
        task.id
        for task in tasks
        if task.scenario.category not in {"mind_change", "repetition"}
    ]
    splits["all"] = task_ids
    metadata = {
        task_id: (archived_metadata if task_id in archived_metadata else main_metadata)[
            task_id
        ]
        for task_id in task_ids
    }

    output_root.mkdir(parents=True, exist_ok=True)
    manifest.files.pop(PACK_PATH.as_posix(), None)
    snapshot_paths = {f"snapshots/{task.scenario.snapshot}.json.gz" for task in tasks}
    for relative_path in snapshot_paths - manifest.files.keys():
        manifest.files[relative_path] = main_manifest.files[relative_path]
    for relative_path in manifest.files.keys() - {
        "tasks.json",
        "split_tasks.json",
        metadata_path,
    }:
        destination = output_root / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        origin = source_root / relative_path
        if not origin.is_file():
            origin = main_root / relative_path
        shutil.copy2(origin, destination)
    # Retain spellings previously used in snapshots shared with the other 90 tasks.
    records, replace = ascii_spellings(
        tasks, (main_tasks[task_id] for task_id in REPLACEMENTS.values())
    )
    snapshots = {}
    for task in tasks:
        original = task.scenario.snapshot
        if original in snapshots:
            continue
        snapshot = read_snapshot(original, output_root)
        adapted = replace_strings(snapshot, replace)
        blob = canonical_json(adapted)
        identifier = hashlib.sha256(blob).hexdigest()
        snapshots[original] = identifier
        relative = f"snapshots/{identifier}.json.gz"
        path = output_root / relative
        if identifier != original:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                stream.write(gzip.compress(blob, mtime=0))
            os.replace(stream.name, path)
        manifest.files[relative] = file_digest(path)
    for record in records:
        scenario = record["scenario"]
        scenario["snapshot"] = snapshots[scenario["snapshot"]]
    derived_assets, resource_index = build_assets(assets, output_root, replace)
    manifest.assets = os.path.relpath(derived_assets, output_root)
    manifest.revision = REVISION
    manifest.presets["compact"] = Gaia2Preset(
        benchmark_version=REVISION, selection=task_ids
    )
    for name, payload in (
        ("tasks.json", records),
        ("split_tasks.json", splits),
        (metadata_path, metadata),
        ("resources.json", resource_index),
    ):
        path = output_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_suffix(".json.tmp")
        staging.write_bytes(canonical_json(payload))
        staging.replace(path)
    publish_feedback_catalog(output, tasks, records, replace)
    refresh_manifest(manifest, root=output_root)
    (output_root / PACK_PATH).unlink(missing_ok=True)
    return output_root / "tasks.json"


def prepare_voice_config(path: Path, output: Path) -> Path:
    """Reuse each replaced slot's bundled SAASR scene when using the shipped index."""
    from realbench.data_model.saasr import SaasrConfig

    config = SaasrConfig.from_file(path)
    shipped_index = REPO / "integrations/saasr/scenes/compact/index.json"
    if config.scene_index != shipped_index:
        return path
    root = output / DOMAIN_PATH
    if load_manifest(root).revision != REVISION:
        return path
    index = json.loads(shipped_index.read_bytes())
    by_number = {key.split("/", 1)[1][:4]: value for key, value in index.items()}
    for number, task_id in REPLACEMENTS.items():
        index.setdefault(f"gaia2/{task_id}", by_number[number])
    index = {
        key: str(shipped_index.parent / index[key])
        for key in (f"gaia2/{task.id}" for task in get_tasks(root=root))
    }
    index_path = (output / "saasr-scene-index.json").resolve()
    config_path = (output / "saasr-runtime.json").resolve()
    config = config.model_copy(update={"scene_index": index_path})
    for destination, payload in (
        (index_path, index),
        (config_path, config.model_dump(mode="json")),
    ):
        with NamedTemporaryFile(dir=output, delete=False) as stream:
            stream.write(canonical_json(payload))
        os.replace(stream.name, destination)
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            os.environ.get("COMPACT_STAGE1_DATA_DIR", DATASETS / "compact-100-stage1")
        ),
        help="Root of the archived single-stage dataset (or COMPACT_STAGE1_DATA_DIR)",
    )
    parser.add_argument(
        "--output", type=Path, default=DATASETS / "compact-100-three-stage-v4"
    )
    parser.add_argument(
        "--saasr-config",
        type=Path,
        help="Resolve the voice configuration for an already built output",
    )
    args = parser.parse_args()
    try:
        if args.saasr_config:
            print(prepare_voice_config(args.saasr_config, args.output))
        else:
            print(build(args.source, args.output))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
