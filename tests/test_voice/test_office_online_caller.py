"""The timed caller listens to playback and consumes hangup as a control."""

import audioop
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from realbench.user import office_pilot_caller as office


def caller(monkeypatch):
    values = {
        "REALBENCH_TTS_MODEL": "test",
        "REALBENCH_TTS_BASE_URL": "https://example.invalid",
    }
    api = SimpleNamespace(value=values.get, directory=Path("."))
    api.text = lambda _: SimpleNamespace(model="mock", litellm_model="openai/mock")
    monkeypatch.setattr(office, "get_api_configuration", lambda: api)
    return office.OnlineCaller("test")


def test_caller_hears_actual_playback_and_discards_stale_stop(monkeypatch):
    c = caller(monkeypatch)
    pcm = (1000).to_bytes(2, "little") * 800
    packet = audioop.lin2ulaw(pcm, 2)

    def recognize(segments):
        assert len(segments) == 1 and segments[0][0] == 250
        assert bytes(segments[0][1]) == audioop.ulaw2lin(packet, 2)
        return [(250, "电话里听到", "答复")]

    monkeypatch.setattr(c, "_recognize", recognize)
    try:
        c.spoke(20, "问题")
        c.heard(250, packet)
        assert not c.caught_up
        c.heard(350, bytes([255]) * 160)
        deadline = time.monotonic() + 2
        while not c.caught_up:
            assert time.monotonic() < deadline
            c.advance(1500)
            time.sleep(0.001)
        assert c.history == [(20, "自己", "问题"), (250, "电话里听到", "答复")]
        future = Future()
        c.pending = (c.revision, future)
        c.heard(2000, packet)
        future.set_result(office.Decision(office.STOP))
        decision, stale = c.poll()
        assert decision.text == office.STOP and stale
    finally:
        c.close()


def test_control_never_reaches_tts(monkeypatch):
    c = caller(monkeypatch)

    def unexpected_tts(*args):
        raise AssertionError("spoke control")

    monkeypatch.setattr(office, "synthesize_qwen", unexpected_tts)
    try:
        for control in (office.STOP, office.WAIT):
            monkeypatch.setattr(
                office, "generate", lambda **_: SimpleNamespace(content=control)
            )
            assert c._say("role", "heard") == office.Decision(control)
    finally:
        c.close()


def test_fixed_turn_requires_explicit_approval_from_heard_dialogue(monkeypatch):
    c = caller(monkeypatch)
    replies = iter(
        [
            '{"action":"wait"}',
            '{"action":"clarify","utterance":"是邮件。","heard_quote":"不存在的引用"}',
            '{"action":"clarify","utterance":"是邮件。","heard_quote":"哪类记录"}',
            '{"action":"play","utterance":"帮我改口成R61"}',
            '{"action":"play"}',
        ]
    )
    utterances = []

    def generate(**kwargs):
        assert "查的是哪类记录" in kwargs["messages"][1].content
        return SimpleNamespace(content=next(replies))

    def synthesize(text, config):
        utterances.append(text)
        return SimpleNamespace(
            data=bytes(160), format=SimpleNamespace(sample_rate=8000)
        )

    monkeypatch.setattr(office, "generate", generate)
    monkeypatch.setattr(office, "synthesize_qwen", synthesize)
    try:

        def decide():
            return c._scripted_decision(
                [(100, "电话里听到", "查的是哪类记录？")],
                2000,
                "R16，哎不对，R61",
                "同句改口",
                True,
            )

        wait = decide()
        assert wait.text == office.WAIT and wait.valid and wait.reason == "explicit_wait"
        bad_clarify = decide()
        assert (
            bad_clarify.text == office.WAIT
            and not bad_clarify.valid
            and bad_clarify.reason == "clarify_ungrounded"
        )
        clarification = decide()
        assert clarification.audio and not clarification.advances
        assert clarification.valid and clarification.reason == "clarify"
        paraphrased_play = decide()
        assert (
            paraphrased_play.text == office.PLAY
            and paraphrased_play.valid
            and paraphrased_play.action == "play"
            and paraphrased_play.reason == "play_fixed"
        )
        empty_play = decide()
        assert (
            empty_play.text == office.PLAY
            and empty_play.valid
            and empty_play.reason == "play_fixed"
        )
        assert utterances == ["是邮件。"]
    finally:
        c.close()


def test_online_turn_keeps_goal_and_waits_for_business_reply(monkeypatch):
    c = caller(monkeypatch)
    replies = iter(
        [
            '{"action":"play","utterance":"A12，对吧？"}',
            '{"faithful":false}',
            '{"action":"remind","utterance":"查好了吗？"}',
            '{"action":"remind","utterance":"确认了吗？"}',
            '{"action":"finish","heard_quote":"已答复"}',
            '{"action":"finish","heard_quote":"两点五十"}',
        ]
    )
    monkeypatch.setattr(
        office, "generate", lambda **_: SimpleNamespace(content=next(replies))
    )
    monkeypatch.setattr(
        c,
        "_synthesize",
        lambda text, *, advances=True: office.Decision(text, b"x", advances),
    )
    try:
        goal = "我去前台直接找柜子。"
        history = [(1, "自己", "是哪台？"), (2, "电话里听到", "尾号806，柜号A12。")]
        assert c._choose_turn(history, 2000, goal, False, False, False).text == goal
        history.append((3, "电话里听到", "我查一下讲师那一组的记录。"))
        assert (
            c._choose_turn(history, 2000, None, False, True, False).text == office.WAIT
        )
        assert (
            c._choose_turn(history, 30000, None, False, True, True).text == "确认了吗？"
        )
        history.append((4, "电话里听到", "两点五十前回复。"))
        assert (
            c._choose_turn(history, 2000, None, False, True, True).text == office.WAIT
        )
        assert (
            c._choose_turn(history, 2000, None, False, True, True).text == office.STOP
        )
    finally:
        c.close()


def test_shared_floor_policy_replays_office_status_question_and_silence():
    floor = office.OfficeUserTurnPolicy(200)
    for _ in range(26):
        floor.observe(False, False, [])
    assert floor.next_turn() == "normal"
    floor.begin()
    floor.spoke("normal")
    floor.observe(True, False, [])
    floor.observe(False, True, [])
    floor.observe(False, False, [(0, "电话里听到", "好的，我来确认一下能否这样调整。")])
    for _ in range(148):
        assert floor.next_turn() is None
        floor.observe(False, False, [])
    assert floor.next_turn() is None
    floor.observe(False, False, [])
    assert floor.next_turn() == "silence_checkin"
    floor.begin()
    floor.spoke("silence_checkin")
    for _ in range(160):
        floor.observe(False, False, [])
        assert floor.next_turn() is None
    floor.observe(False, True, [])
    floor.observe(
        False, False, [(0, "电话里听到", "我查了一下，有两台。你要领哪一台？")]
    )
    for _ in range(5):
        floor.observe(False, False, [])
    assert floor.next_turn() == "normal"


def test_m03_step2_distinguishes_play_explicit_wait_and_invalid_branches(monkeypatch):
    c = caller(monkeypatch)
    history = [
        (
            9741,
            "自己",
            "我帮人找个面谈的房间，只看会议室空不空，不用管我个人有没有空。",
        ),
        (15235, "电话里听到", "行，我看看哪些会议室空着。"),
        (20848, "电话里听到", "你想约哪天、哪个时间，需要多久？我会只看会议室的空闲情况。"),
    ]
    goal = "十月十九号上午九点到十点半，竹厅，哎不对，松厅里最早哪段能连着用半小时？"

    responses = iter(
        [
            '{"action":"play","utterance":"十月十九号上午九点到十点半，松厅最早哪段有半小时？"}',
            '{"action":"wait"}',
            office.LLMResponseValidationError(
                "bad schema", ["{bad}"], ValueError("bad")
            ),
            '{"action":"clarify","utterance":"十月十九号松厅。","heard_quote":"不匹配的摘录"}',
            '{"action":"finish","heard_quote":"你想约哪天"}',
        ]
    )

    def fake_generate(**kwargs):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(content=item)

    monkeypatch.setattr(office, "generate", fake_generate)
    try:
        play = c._choose_turn(history, 1200, goal, True, False, False)
        assert play.text == office.PLAY
        assert play.action == "play"
        assert play.reason == "play_fixed"
        assert play.valid is True
        assert play.goal == goal

        explicit_wait = c._choose_turn(history, 1200, goal, True, False, False)
        assert explicit_wait.text == office.WAIT
        assert explicit_wait.action == "wait"
        assert explicit_wait.reason == "explicit_wait"
        assert explicit_wait.valid is True

        invalid_json = c._choose_turn(history, 1200, goal, True, False, False)
        assert invalid_json.text == office.WAIT
        assert invalid_json.action is None
        assert invalid_json.reason == "invalid_json"
        assert invalid_json.valid is False

        bad_clarify = c._choose_turn(history, 1200, goal, True, False, False)
        assert bad_clarify.text == office.WAIT
        assert bad_clarify.action == "clarify"
        assert bad_clarify.reason == "clarify_ungrounded"
        assert bad_clarify.valid is False

        early_finish = c._choose_turn(history, 1200, goal, True, False, False)
        assert early_finish.text == office.WAIT
        assert early_finish.action == "finish"
        assert early_finish.reason == "finish_not_final_goal"
        assert early_finish.valid is False
    finally:
        c.close()


def test_m01_step3_ordinary_turn_logs_play_and_invalid_finish(monkeypatch):
    c = caller(monkeypatch)
    history = [
        (9140, "自己", "你好，我有台备用机要领，前台应该发过邮件，麻烦帮我查一下。"),
        (
            33430,
            "电话里听到",
            "查到两台可以领，尾号806的在领取柜A12，尾号860的在领取柜A21，您要领哪一台？",
        ),
        (46219, "自己", "帮我看尾号八零六，八零六的那台，取机柜是哪个？"),
        (55115, "电话里听到", "尾号806的在领取位A2。"),
    ]
    goal = "我去前台直接找柜子。"
    replies = iter(
        [
            '{"action":"finish","heard_quote":"尾号806"}',
            '{"action":"play","utterance":"好的，那我直接去前台找这个柜子。"}',
            '{"faithful":true}',
            '{"action":"play","utterance":"嗯好的知道了"}',
            '{"faithful":false}',
        ]
    )
    monkeypatch.setattr(
        office, "generate", lambda **_: SimpleNamespace(content=next(replies))
    )
    monkeypatch.setattr(
        c,
        "_synthesize",
        lambda text, *, advances=True: office.Decision(text, b"x", advances),
    )
    try:
        rejected = c._choose_turn(history, 1200, goal, False, False, False)
        assert rejected.text == office.WAIT
        assert rejected.action == "finish"
        assert rejected.reason == "finish_not_final_goal"
        assert rejected.valid is False

        spoken = c._choose_turn(history, 1200, goal, False, False, False)
        assert spoken.text == "好的，那我直接去前台找这个柜子。"
        assert spoken.action == "play"
        assert spoken.reason == "play_ordinary"
        assert spoken.valid is True

        fallback = c._choose_turn(history, 1200, goal, False, False, False)
        assert fallback.text == goal
        assert fallback.action == "play"
        assert fallback.reason == "play_ordinary_fallback"
        assert fallback.valid is True
    finally:
        c.close()


def test_invalid_decision_does_not_consume_pending_question():
    floor = office.OfficeUserTurnPolicy(200)
    floor.begin()
    floor.spoke("normal")
    floor.observe(True, False, [])
    for _ in range(25):
        floor.observe(False, True, [])
    floor.observe(
        False,
        False,
        [(20848, "电话里听到", "你想约哪天、哪个时间，需要多久？我会只看会议室的空闲情况。")],
    )
    for _ in range(5):
        floor.observe(False, False, [])
    assert floor.next_turn() == "normal"
    floor.begin()
    # Invalid decision: do not call floor.accept(), so the question stays pending.
    floor.observe(False, False, [])
    assert floor.next_turn() == "normal"
    # Explicit wait: accept() consumes the pending turn until new assistant speech.
    floor.begin()
    floor.accept()
    floor.observe(False, False, [])
    assert floor.next_turn() is None


def test_office_db_asr_vocabulary_extracts_rooms_contacts_titles_and_codes():
    db = {
        "current_user": {"name": "陈默", "dept": "产品部"},
        "contacts": [{"name": "张薇", "dept": "财务部"}],
        "events": [{"title": "候选人面谈", "room": "松厅"}],
        "emails": [
            {
                "subject": "备用机领用｜806",
                "body": "设备尾号806，领取柜 A12，登记单 R61，2026-10-15。",
            }
        ],
        "docs": [{"title": "Q3周报_初稿", "summary": "编号 BX-19"}],
        "expenses": [{"items": [{"category": "高铁", "receipt_id": "#093"}]}],
        "notes": ["周一带工牌｜B3-204"],
    }
    vocab = office.office_db_asr_vocabulary(db)
    for expected in (
        "陈默",
        "张薇",
        "松厅",
        "候选人面谈",
        "A12",
        "R61",
        "806",
        "BX-19",
        "Q3周报",
        "初稿",
        "高铁",
        "093",
        "B3-204",
    ):
        assert expected in vocab
        assert 1 <= vocab[expected] <= 5
    assert "2026" not in vocab


def test_wait_on_silence_checkin_with_pending_goal_is_invalid(monkeypatch):
    c = caller(monkeypatch)
    monkeypatch.setattr(
        office, "generate", lambda **_: SimpleNamespace(content='{"action":"wait"}')
    )
    try:
        decision = c._choose_turn(
            [(100, "电话里听到", "尾号806在领取柜A12，尾号860在领取柜A21。")],
            30000,
            "帮我看尾号八零六，八零六的那台，取机柜是哪个？",
            True,
            False,
            True,
        )
        assert decision.text == office.WAIT
        assert decision.action == "wait"
        assert decision.reason == "wait_on_silence_checkin"
        assert decision.valid is False
    finally:
        c.close()
