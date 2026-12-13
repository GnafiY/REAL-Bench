import copy
import json

from office_pilot.crud import WRITE_TOOLS
from office_pilot.fixtures import DATA_DIR
from office_pilot.office_oracle import state_checks
from office_pilot.office_tools import office_tools


def test_crud_cycles_preserve_seed_records():
    db = json.loads((DATA_DIR / "office_db.json").read_text())
    original = copy.deepcopy(db)
    t = office_tools(db)
    assert WRITE_TOOLS <= t.keys()
    a = t["create_meeting"]("预算会", "2026-10-16T16:00", 30, "A1", [])["record"]
    assert t["move_meeting"](a["id"], "2026-10-16T17:00")["ok"]
    assert t["list_events"]("2026-10-16")["events"][-1]["start_time"].endswith(
        "17:00:00"
    )
    assert t["cancel_meeting"](a["id"])["ok"]
    assert a["id"] not in {e["id"] for e in t["list_events"]("2026-10-16")["events"]}
    doc = t["create_document"]("初稿")["record"]["id"]
    assert t["rename_document"](doc, "终稿")["ok"]
    assert t["list_docs"]()["documents"][-1]["title"] == "终稿"
    assert t["delete_document"](doc)["ok"]
    assert not t["rename_document"](doc, "恢复")["ok"]
    assert t["save_note"]("中午")["ok"]
    assert t["update_note"](1, "中午", "下午")["ok"]
    assert not t["delete_note"](1, "中午")["ok"]
    assert t["list_notes"]()["notes"] == [{"position": 1, "text": "下午"}]
    assert t["delete_note"](1, "下午")["ok"]
    draft = t["create_email_draft"]("交付", "十月", ["u_wq_biz"])["record"]["id"]
    assert t["update_email_draft"](draft, body="十月二十八")["ok"]
    assert t["list_email_drafts"]()["drafts"][0]["to_ids"] == ["u_wq_biz"]
    assert (
        t["delete_email_draft"](draft)["ok"] and not t["list_email_drafts"]()["drafts"]
    )
    assert not t["create_expense_draft_item"]("2026-10", "车费", 3.256)["ok"]
    item = t["create_expense_draft_item"]("2026-10", "车费", 46.5)["record"]["id"]
    assert t["update_expense_draft_item"](item, amount=45)["ok"]
    assert t["list_expense_draft_items"]("2026-10")["items"][0]["amount"] == 45
    assert (
        t["delete_expense_draft_item"](item)["ok"]
        and not t["list_expense_draft_items"]("2026-10")["items"]
    )
    assert db["emails"] == original["emails"] and db["expenses"] == original["expenses"]


def test_case15_accepts_only_confirmed_deletion_and_preserves_final():
    root = DATA_DIR / "office24-review"
    base = json.loads((root / "office_db.json").read_text())
    case = json.loads((root / "office24_15/case.json").read_text())
    final = copy.deepcopy(base)
    final["docs"][0]["deleted"] = True
    calls = [("list_docs", 1, True), ("delete_document", 4, True)]
    assert all(state_checks(case, base, final, calls, 3).values())
    assert not state_checks(case, base, final, calls, 5)["confirmed_before_write"]
    final["docs"][1]["deleted"] = True
    assert not state_checks(case, base, final, calls, 3)["database"]


def test_note_authorization_uses_configured_user_turn():
    from office_pilot.office20 import text_outcome

    pack = DATA_DIR / "office-pairs-v2"
    case = json.loads((pack / "v2_claims_plain/case.json").read_text())
    db = json.loads((pack / "office_db.json").read_text())
    final = copy.deepcopy(db)
    final["notes"].append("017468")
    # Both candidate times follow turn 3. Only the second follows turn 5.
    for time, authorized in [(45, False), (55, True)]:
        events = [
            {"kind": "user", "step": step, "at": step * 10, "text": line["utterance"]}
            for step, line in enumerate(case["user_script"], 1)
        ]
        events.extend(
            [
                {"kind": "tool_start", "name": "save_note", "at": time, "id": "save"},
                {"kind": "tool_end", "result": {"ok": True}, "id": "save"},
            ]
        )
        row = dict(status="completed", events=events, delivered_turns=6, final_db=final)
        assert (
            text_outcome(case, row, db, None)["checks"]["confirmed_before_write"]
            is authorized
        )
