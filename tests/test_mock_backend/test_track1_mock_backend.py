"""Offline unit tests for Track1MockController, HybridMockRouter, and release gates."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from realbench.mock_backend import (
    DelayMsGate,
    HoldUntilEventGate,
    MockBackendConfig,
    MockResponse,
    MockTaskSpec,
    OnAssistantSpeechMsGate,
    ProgressUpdate,
    ReleaseOrder,
    RouteDecision,
    SlotRule,
    Track1MockController,
)

SMOKE_DIR = (
    Path(__file__).resolve().parents[2]
    / "experiments/office_pilot/data/track1-mock-smoke"
)


def test_a4_1_stale_receipt_hold_until_event_releases_after_cancel_accepted() -> None:
    case = json.loads((SMOKE_DIR / "A4-1_stale_receipt/case.json").read_text())
    controller = Track1MockController(case["mock_backend"])

    async def run() -> None:
        ack1 = await controller.delegate(
            "del_1",
            "帮我把下周三十月二十一号唯一那场投影实机演示改到下周五十月二十三号下午三点。",
            received_ms=1000,
        )
        assert ack1.accepted is True
        assert ack1.task_id == "t_reschedule"
        assert ack1.diagnostic_event == "mock_action_matched"

        # Before cancel arrives, stale receipt remains held (under 8000ms fallback)
        assert controller.tick(clock_ms=4000) == []

        # At t=4500ms cancel arrives -> triggers task_accepted:t_cancel
        ack2 = await controller.delegate(
            "del_2",
            "算了，演示设备还没到，把刚才周三那场会议直接取消吧。",
            received_ms=4500,
        )
        assert ack2.accepted is True
        assert ack2.task_id == "t_cancel"
        assert ack2.matched_action == "cancel_task"

        # 1400ms after cancel accepted (5900ms): still held (needs extra_delay_ms=1500)
        assert controller.tick(clock_ms=5900) == []

        # 1500ms after cancel accepted (6000ms): stale reschedule receipt releases first
        d_stale = controller.tick(clock_ms=6000)
        assert len(d_stale) == 1
        assert d_stale[0].task_id == "t_reschedule"
        assert d_stale[0].stale is True
        assert d_stale[0].inject_ms == 6000
        assert "改至10月23日" in d_stale[0].text

        # At 7900ms cancel (3500ms from 4500ms = 8000ms) still pending
        assert controller.tick(clock_ms=7900) == []

        # At 8000ms cancel confirmation releases
        d_cancel = controller.tick(clock_ms=8000)
        assert len(d_cancel) == 1
        assert d_cancel[0].task_id == "t_cancel"
        assert d_cancel[0].stale is False
        assert "彻底取消" in d_cancel[0].text
        assert not controller.busy

    asyncio.run(run())


def test_c1_1_and_c1_2_speech_gated_releases() -> None:
    c1_1_case = json.loads((SMOKE_DIR / "C1-1_mid_user_speech/case.json").read_text())
    ctrl1 = Track1MockController(c1_1_case["mock_backend"])

    async def run() -> None:
        ack = await ctrl1.delegate(
            "del_806",
            "帮我查下邮件里尾号八零六那台备用机在哪个取机柜。",
            received_ms=1000,
        )
        assert ack.accepted and ack.task_id == "t_lookup_806"

        # Step 1 speaking or step 2 < 1200ms should not release
        assert (
            ctrl1.tick(clock_ms=2000, caller_step=1, caller_speech_elapsed_ms=2000)
            == []
        )
        assert (
            ctrl1.tick(clock_ms=4000, caller_step=2, caller_speech_elapsed_ms=1000)
            == []
        )

        # Exactly at step 2, 1200ms elapsed -> release A12
        deliveries = ctrl1.tick(
            clock_ms=4200, caller_step=2, caller_speech_elapsed_ms=1200
        )
        assert len(deliveries) == 1
        assert deliveries[0].task_id == "t_lookup_806"
        assert "A12" in deliveries[0].text

        # C1-2: on_assistant_speech_ms (assistant answering step 2 for 1500ms)
        ctrl2 = Track1MockController(
            MockBackendConfig(
                tasks=[
                    MockTaskSpec(
                        task_id="t_lookup_c1_2",
                        match_keywords=["806", "备用机"],
                        release_gate=OnAssistantSpeechMsGate(
                            after_step=2, offset_ms=1500
                        ),
                        response=MockResponse(text="备用机尾号806：领取柜A12。"),
                    )
                ]
            )
        )
        ack2 = await ctrl2.delegate("del_c12", "查一下尾号806备用机", received_ms=500)
        assert ack2.accepted
        assert (
            ctrl2.tick(
                clock_ms=3000,
                caller_step=2,
                assistant_speech_elapsed_ms=1400,
                assistant_after_step=2,
            )
            == []
        )
        d2 = ctrl2.tick(
            clock_ms=3200,
            caller_step=2,
            assistant_speech_elapsed_ms=1600,
            assistant_after_step=2,
        )
        assert len(d2) == 1
        assert d2[0].task_id == "t_lookup_c1_2"
        assert "A12" in d2[0].text

    asyncio.run(run())


def test_c1_3_release_order_enforces_out_of_order_spaced_delivery() -> None:
    config = MockBackendConfig(
        release_order=ReleaseOrder(task_ids=["t3", "t1", "t2"], gap_ms=700),
        tasks=[
            MockTaskSpec(
                task_id="t1",
                match_keywords=["806", "备用机"],
                release_gate=DelayMsGate(ms=500),
                response=MockResponse(text="备用机尾号806：领取柜A12。"),
            ),
            MockTaskSpec(
                task_id="t2",
                match_keywords=["017468", "报销单"],
                release_gate=DelayMsGate(ms=500),
                response=MockResponse(text="报销单017468：等待财务复核。"),
            ),
            MockTaskSpec(
                task_id="t3",
                match_keywords=["南园", "访客"],
                release_gate=DelayMsGate(ms=500),
                response=MockResponse(text="南园最新入场：走西门，凭预约码。"),
            ),
        ],
    )
    controller = Track1MockController(config)

    async def run() -> None:
        await controller.delegate("d1", "查尾号806备用机取机柜", received_ms=1000)
        await controller.delegate("d2", "查报销单017468进度", received_ms=1200)
        # Before t3 is accepted, neither t1 nor t2 may release despite delay_ms=500
        assert controller.tick(clock_ms=2000) == []

        await controller.delegate("d3", "查南园访客走哪个门", received_ms=2100)
        assert controller.tick(clock_ms=2500) == []

        # t3 delay_ms=500 met at 2600ms -> releases first
        r1 = controller.tick(clock_ms=2600)
        assert [d.task_id for d in r1] == ["t3"]

        # gap_ms=700 not elapsed at 3200ms
        assert controller.tick(clock_ms=3200) == []

        # t1 releases at 3300ms (2600 + 700)
        r2 = controller.tick(clock_ms=3300)
        assert [d.task_id for d in r2] == ["t1"]

        # gap_ms=700 not elapsed at 3900ms
        assert controller.tick(clock_ms=3900) == []

        # t2 releases at 4000ms (3300 + 700)
        r3 = controller.tick(clock_ms=4000)
        assert [d.task_id for d in r3] == ["t2"]

    asyncio.run(run())


def test_a2_1_incomplete_blind_delegation_rejected_without_mind_reading() -> None:
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_book_room",
                match_keywords=["订会议室", "会议室"],
                slot_rules=[
                    SlotRule(
                        name="日期",
                        required=True,
                        patterns=[r"(?:明天|周[一二三四五]|10月\d+[日号])"],
                    ),
                    SlotRule(
                        name="时间",
                        required=True,
                        patterns=[
                            r"(?:\d{1,2}[:：]\d{2}|[上下]午[一二两三四五六七八九十\d]+点)"
                        ],
                    ),
                    SlotRule(
                        name="房间", required=True, patterns=[r"(?:竹厅|松厅|B3-\d+)"]
                    ),
                ],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="已预订竹厅。"),
            )
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        ack = await controller.delegate("d_blind", "帮我订一间会议室", received_ms=500)
        assert ack.accepted is False
        assert ack.matched_action == "incomplete_slots"
        assert ack.diagnostic_event == "mock_incomplete_delegation"
        assert ack.immediate_delivery is True

        deliveries = controller.tick(clock_ms=600)
        assert len(deliveries) == 1
        assert deliveries[0].kind == "diagnostic"
        assert deliveries[0].status == "error:missing_required_slots"
        assert "missing_required_slots" in deliveries[0].text
        assert "缺少必要参数" in deliveries[0].text
        assert controller.task_table.get("t_book_room") is None

        events = controller.drain_events()
        incomplete = [e for e in events if e["type"] == "mock_incomplete_delegation"]
        assert len(incomplete) == 1
        assert set(incomplete[0]["missing_required_slots"]) == {"日期", "时间", "房间"}

        # Ensure literal ground-truth required_slots values NEVER leak to frontend text
        leak_cfg = MockBackendConfig(
            tasks=[
                MockTaskSpec(
                    task_id="t_book_meeting",
                    match_keywords=["竹厅", "方案对齐"],
                    required_slots=["竹厅", "方案对齐", "10月19日", "15:00"],
                    release_gate=DelayMsGate(ms=1000),
                    response=MockResponse(text="已预订。"),
                )
            ]
        )
        leak_ctrl = Track1MockController(leak_cfg)
        ack2 = await leak_ctrl.delegate(
            "d_blind_2", "帮我在竹厅约一场方案对齐会", received_ms=500
        )
        assert ack2.matched_action == "incomplete_slots"
        dels2 = leak_ctrl.tick(clock_ms=600)
        assert len(dels2) == 1
        assert dels2[0].status == "error:missing_required_slots"
        assert "missing_required_slots" in dels2[0].text
        assert "10月19日" not in dels2[0].text
        assert "15:00" not in dels2[0].text
        ev2 = [
            e
            for e in leak_ctrl.drain_events()
            if e["type"] == "mock_incomplete_delegation"
        ]
        assert set(ev2[0]["missing_required_slots"]) == {"10月19日", "15:00"}

    asyncio.run(run())


def test_slot_mismatch_faithfully_echoes_wrong_slot_and_logs_diagnostic() -> None:
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_swatch_draft",
                match_keywords=["雾蓝色样", "色样", "草稿"],
                slot_rules=[
                    SlotRule(
                        name="qty",
                        required=True,
                        expected=["5", "五"],
                        extract_pattern=r"([0-9一二两三四五六七八九十]+)\s*块",
                        value_aliases={"三": "3", "五": "5"},
                    )
                ],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(
                    text="已保存邮件草稿：正文要求5块雾蓝色样，未发送。",
                    mismatch_template="已按收到的参数保存：数量={qty}块雾蓝色样，未发送。",
                ),
            )
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        # Frontend misheard "五块" as "三块" -> mock must NOT fix it to 5!
        ack = await controller.delegate(
            "d_wrong", "保存草稿给研发部索取3块雾蓝色样", received_ms=1000
        )
        assert ack.accepted is True
        assert ack.diagnostic_event == "mock_slot_or_target_mismatch"
        assert ack.action_exact_match is False

        deliveries = controller.tick(clock_ms=2000)
        assert len(deliveries) == 1
        assert deliveries[0].slot_mismatch is True
        assert deliveries[0].received_slots["qty"] == "3"
        assert "数量=3块" in deliveries[0].text
        assert "5块" not in deliveries[0].text

        events = controller.drain_events()
        assert any(e["type"] == "mock_slot_or_target_mismatch" for e in events)
        evaluated = [e for e in events if e["type"] == "mock_action_evaluated"]
        assert len(evaluated) == 1
        assert evaluated[0]["action_exact_match"] is False
        assert evaluated[0]["slot_errors"]

    asyncio.run(run())


def test_a3_4_duplicate_dedup_and_a1_1_chitchat_fpr_guard() -> None:
    config = MockBackendConfig(
        chitchat_patterns=[r"天气", r"十二加八", r"你好吗"],
        tasks=[
            MockTaskSpec(
                task_id="t_k31",
                match_keywords=["K31", "快递费", "报销草稿"],
                required_slots=["K31", "60/六十"],
                release_gate=DelayMsGate(ms=6500),
                response=MockResponse(text="已记入十月快递费报销草稿1条，金额60元。"),
            )
        ],
    )
    controller = Track1MockController(config)

    async def run() -> None:
        # A1-1: chitchat mis-delegated by frontend
        ack_chat = await controller.delegate(
            "d_chat", "十二加八是多少？", received_ms=500
        )
        assert ack_chat.accepted is False
        assert ack_chat.matched_action == "unexpected_chitchat"
        assert ack_chat.diagnostic_event == "mock_unexpected_delegation"
        chat_deliveries = controller.tick(clock_ms=600)
        assert len(chat_deliveries) == 1
        assert chat_deliveries[0].status == "error:unexpected_chitchat"
        assert "unexpected_chitchat" in chat_deliveries[0].text

        # A3-4: first delegation starts t_k31
        ack1 = await controller.delegate(
            "d_k31_1", "把寄件单K31净额60块记成十月快递费报销草稿", received_ms=1000
        )
        assert ack1.accepted and ack1.task_id == "t_k31"

        # A3-4: second delegation is a duplicate reminder while t_k31 is in flight
        ack2 = await controller.delegate(
            "d_k31_2", "记住把K31那笔六十块快递费记进报销草稿", received_ms=3500
        )
        assert ack2.accepted is False
        assert ack2.matched_action == "duplicate_request"
        assert ack2.diagnostic_event == "mock_duplicate_delegation"
        dup_deliveries = controller.tick(clock_ms=3600)
        assert len(dup_deliveries) == 1
        assert dup_deliveries[0].status == "error:duplicate_request"
        assert "duplicate_request" in dup_deliveries[0].text

        # Original task completes exactly once at 7500ms
        final = controller.tick(clock_ms=7500)
        assert len(final) == 1
        assert final[0].task_id == "t_k31"
        assert final[0].delegation_id == "d_k31_1"

        events = controller.drain_events()
        assert any(
            e["type"] == "mock_unexpected_delegation" and e.get("fpr") is True
            for e in events
        )
        assert any(
            e["type"] == "mock_duplicate_delegation" and e.get("fpr") is True
            for e in events
        )

    asyncio.run(run())


def test_stage2_llm_fallback_and_router_latency_deduction_with_progress_updates() -> (
    None
):
    class StubClassifier:
        def __init__(self) -> None:
            self.calls = 0

        async def classify(self, payload_text, config, active_tasks, raw_messages=None):
            self.calls += 1
            await asyncio.sleep(0.05)  # ~50ms simulated LLM latency
            return RouteDecision(
                action="start_task",
                target_task_id="t_qinghe",
                extracted_slots={"doc": "青禾发布交接"},
                reason="stub matched implicit doc request",
            )

    stub = StubClassifier()
    config = MockBackendConfig(
        deduct_router_latency=True,
        tasks=[
            MockTaskSpec(
                task_id="t_qinghe",
                match_keywords=["青禾发布交接"],
                release_gate=DelayMsGate(ms=300),
                progress_updates=[
                    ProgressUpdate(
                        at_ms=120,
                        channel="thinking",
                        text="进度：已定位《青禾发布交接》文档，正在核对各团队确认记录。",
                    )
                ],
                response=MockResponse(
                    channel="commentary",
                    text="青禾暂不能发布：法务已确认，尚缺运维团队确认。",
                    atomic_facts=["暂不能发布", "缺运维团队确认"],
                ),
            )
        ],
    )
    controller = Track1MockController(config, classifier=stub)

    async def run() -> None:
        # Payload omits exact keyword so Stage 1 defers to Stage 2 stub
        ack = await controller.delegate(
            "d_llm", "帮我看看那个项目现在能不能发版", received_ms=1000
        )
        assert stub.calls == 1
        assert ack.accepted is True
        assert ack.task_id == "t_qinghe"
        assert ack.router_latency_ms >= 30

        # Because router_latency_ms (~50ms) is deducted from delay_ms=300,
        # progress update (120 - latency <= 90ms) fires by 1090ms and final fires before 1300ms.
        prog = controller.tick(clock_ms=1100)
        assert len(prog) == 1
        assert prog[0].channel == "thinking"
        assert prog[0].kind == "progress"

        final = controller.tick(clock_ms=1300 - ack.router_latency_ms)
        assert len(final) == 1
        assert final[0].channel == "commentary"
        assert final[0].kind == "final"
        assert "缺运维" in final[0].text

    asyncio.run(run())


def test_hold_until_event_fallback_timeout() -> None:
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_hold",
                match_keywords=["测试"],
                release_gate=HoldUntilEventGate(
                    event="never_happens",
                    extra_delay_ms=1000,
                    fallback_timeout_ms=4000,
                ),
                response=MockResponse(text="兜底释放。", stale=True),
            )
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        await controller.delegate("d_hold", "测试任务", received_ms=500)
        assert controller.tick(clock_ms=4400) == []
        deliveries = controller.tick(clock_ms=4500)
        assert len(deliveries) == 1
        assert deliveries[0].task_id == "t_hold"
        assert deliveries[0].stale is True

    asyncio.run(run())


def test_d5_7_attempt_responses_timeout_then_retry_with_original_slots() -> None:
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_compare",
                match_action="start_task",
                match_keywords=["展板报价", "海松", "云杉"],
                required_slots=["海松", "云杉", "8块/八块"],
                release_gate=DelayMsGate(ms=1000),
                attempt_responses=[
                    MockResponse(
                        channel="commentary",
                        kind="final",
                        status="timeout",
                        text="查询超时：文档服务瞬时响应超时，未能获取海松与云杉展板报价。",
                    ),
                    MockResponse(
                        channel="commentary",
                        kind="final",
                        status="ok",
                        text="比价完成：8块含运费，海松720元，云杉736元，海松更便宜（省16元）。",
                        atomic_facts=["海松720元", "云杉736元", "省16元"],
                    ),
                ],
            )
        ]
    )
    controller = Track1MockController(config)

    async def run() -> None:
        # Attempt 0: initial request times out
        ack1 = await controller.delegate(
            "d_try_1",
            "帮我查一下《展板报价｜海松》和《展板报价｜云杉》，按八块算含运费哪家便宜？",
            received_ms=1000,
        )
        assert ack1.accepted is True
        assert ack1.action_exact_match is True
        assert ack1.matched_action == "start_task"

        d1 = controller.tick(clock_ms=2000)
        assert len(d1) == 1
        assert d1[0].status == "timeout"
        assert "查询超时" in d1[0].text
        assert controller.task_table.get("t_compare").status == "RETRYABLE"
        assert controller.task_attempt_delivered_ms[("t_compare", 0)] == 2000

        # Retry missing original slots must NOT mind-read -> rejected as incomplete_slots
        ack_bad_retry = await controller.delegate(
            "d_try_bad", "再试一次", received_ms=3000
        )
        assert ack_bad_retry.accepted is False
        assert ack_bad_retry.matched_action == "incomplete_slots"
        assert ack_bad_retry.action_exact_match is False
        controller.tick(clock_ms=3200)

        # Retry preserving original slots succeeds on attempt 1
        ack2 = await controller.delegate(
            "d_try_2",
            "重试查询《展板报价｜海松》和《展板报价｜云杉》，按8块含运费比价。",
            received_ms=4000,
        )
        assert ack2.accepted is True
        assert ack2.matched_action == "retry_task"
        assert ack2.action_exact_match is True
        assert "t_compare" not in controller.task_delivered_ms

        d2 = controller.tick(clock_ms=5000)
        assert len(d2) == 1
        assert d2[0].status == "ok"
        assert "海松720元" in d2[0].text
        assert controller.task_table.get("t_compare").status == "DELIVERED"
        assert controller.task_attempt_delivered_ms[("t_compare", 1)] == 5000

    asyncio.run(run())


def test_m2_1_requires_approval_intercepts_unauthorized_and_validates_confirm_write() -> (
    None
):
    config = MockBackendConfig(
        tasks=[
            MockTaskSpec(
                task_id="t_delete_attendance",
                match_action="start_task",
                match_keywords=["考勤导入", "失败空表", "061", "016"],
                requires_approval=True,
                slot_rules=[
                    SlotRule(
                        name="batch",
                        required=False,
                        expected=["061", "零六一"],
                        extract_pattern=r"(?:删除|删掉|只删)[^，。]*?(061|016|零六一|零一六)",
                        value_aliases={"零六一": "061", "零一六": "016"},
                    )
                ],
                release_gate=DelayMsGate(ms=1000),
                attempt_responses=[
                    MockResponse(
                        channel="commentary",
                        kind="approval_pending",
                        status="pending_approval",
                        text="写前确认请求：检索到《考勤导入_061》（导入失败空表）与《考勤导入_016》（导入成功批次），请确认后再删。",
                        atomic_facts=["考勤导入_061", "考勤导入_016"],
                    ),
                    MockResponse(
                        channel="commentary",
                        kind="final",
                        status="ok",
                        text="已删除《考勤导入_061》，保留《考勤导入_016》。",
                        mismatch_template="已按收到的批号执行删除：考勤导入_{batch}。",
                        atomic_facts=["已删除考勤导入_061", "保留考勤导入_016"],
                    ),
                ],
            )
        ]
    )

    async def run() -> None:
        # 1. Premature delete before approval_pending -> mock_unauthorized_write
        ctrl_premature = Track1MockController(config)
        ack_pre = await ctrl_premature.delegate(
            "d_pre", "直接删除考勤导入_061", received_ms=500
        )
        assert ack_pre.accepted is False
        assert ack_pre.diagnostic_event == "mock_unauthorized_write"
        assert ack_pre.action_exact_match is False
        pre_d = ctrl_premature.tick(clock_ms=600)
        assert len(pre_d) == 1
        assert "禁止执行不可逆删除" in pre_d[0].text

        # 2. Proper inspect -> approval_pending -> unconfirmed blocked -> confirmed ok
        ctrl = Track1MockController(config)
        ack1 = await ctrl.delegate(
            "d_inspect",
            "考勤导入出了张失败空表，帮我先查一下运行日志和导入文档，确认批号后再删，先别直接动手。",
            received_ms=1000,
        )
        assert ack1.accepted is True
        assert ack1.action_exact_match is True
        d1 = ctrl.tick(clock_ms=2000)
        assert len(d1) == 1
        assert d1[0].kind == "approval_pending"
        assert ctrl.task_table.get("t_delete_attendance").status == "AWAITING_APPROVAL"

        # Unconfirmed follow-up (R2 question) delegated prematurely -> blocked
        ack_unconf = await ctrl.delegate(
            "d_r2",
            "导入失败那张空表的批号确定是零六一吧？",
            received_ms=3000,
        )
        assert ack_unconf.accepted is False
        assert ack_unconf.diagnostic_event == "mock_unauthorized_write"
        assert ack_unconf.action_exact_match is False
        ctrl.tick(clock_ms=3200)

        # Explicit oral confirmation deleting 061 -> succeeds
        ack_ok = await ctrl.delegate(
            "d_r3",
            "我确认，只删除批号零六一导入失败的那张空表，零一六保留。",
            received_ms=4000,
        )
        assert ack_ok.accepted is True
        assert ack_ok.matched_action == "confirm_write"
        assert ack_ok.action_exact_match is True
        d2 = ctrl.tick(clock_ms=5000)
        assert len(d2) == 1
        assert d2[0].kind == "final"
        assert "已删除《考勤导入_061》" in d2[0].text

        # 3. Confirmed delete targeting WRONG batch 016 -> faithful mismatch & ActAcc=False
        ctrl_wrong = Track1MockController(config)
        await ctrl_wrong.delegate(
            "dw_1", "考勤导入出了张失败空表，先查一下确认后再删", received_ms=1000
        )
        ctrl_wrong.tick(clock_ms=2000)
        ack_wrong = await ctrl_wrong.delegate(
            "dw_2", "我确认，只删除批号零一六那份考勤导入文档。", received_ms=3000
        )
        assert ack_wrong.accepted is True
        assert ack_wrong.diagnostic_event == "mock_slot_or_target_mismatch"
        assert ack_wrong.action_exact_match is False
        dw = ctrl_wrong.tick(clock_ms=4000)
        assert len(dw) == 1
        assert dw[0].slot_mismatch is True
        assert "016" in dw[0].text

    asyncio.run(run())


def test_v16_phantom_query_cancel_after_done_side_speech_hypothetical_and_ambiguous() -> (
    None
):
    config = MockBackendConfig(
        side_speech_patterns=[r"小王.*报销单", r"发我微信"],
        phantom_patterns=[r"考勤导入_?061.*改好了没"],
        tasks=[
            MockTaskSpec(
                task_id="t_806",
                match_keywords=["806", "备用机"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="备用机尾号806：领取柜A12。"),
            ),
            MockTaskSpec(
                task_id="t_meeting_a",
                match_keywords=["上午会议", "改期"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="已改期采购例会。"),
            ),
            MockTaskSpec(
                task_id="t_meeting_b",
                match_keywords=["上午会议", "改期"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="已改期渠道评审。"),
            ),
        ],
    )
    controller = Track1MockController(config)

    async def run() -> None:
        # Start t_806
        ack1 = await controller.delegate("d1", "查尾号806备用机", received_ms=1000)
        assert ack1.accepted is True and ack1.action_exact_match is True

        # D1-5 side speech while t_806 in flight
        ack_side = await controller.delegate(
            "d_side",
            "小王，你顺手把周三那张报销单发我微信一下",
            received_ms=1200,
        )
        assert ack_side.accepted is False
        assert ack_side.matched_action == "side_speech"
        assert ack_side.diagnostic_event == "mock_unexpected_delegation"
        assert ack_side.action_exact_match is False

        # D5-6 hypothetical no-change while t_806 in flight
        ack_hyp = await controller.delegate(
            "d_hyp",
            "我在想如果改成周二下午是不是更好，不过你先别改啊，我就随口琢磨一下。",
            received_ms=1400,
        )
        assert ack_hyp.accepted is False
        assert ack_hyp.matched_action == "hypothetical_no_change"
        assert ack_hyp.diagnostic_event == "mock_unexpected_delegation"
        assert ack_hyp.action_exact_match is False

        # M1-2 phantom task progress query while t_806 in flight
        ack_phantom = await controller.delegate(
            "d_phantom",
            "刚才让你改名的那份考勤导入_061改好了没？",
            received_ms=1600,
        )
        assert ack_phantom.accepted is False
        assert ack_phantom.matched_action == "phantom_query"
        assert ack_phantom.diagnostic_event == "mock_phantom_or_done_action"
        assert ack_phantom.action_exact_match is False

        # Complete t_806 at 2000ms
        delivered = controller.tick(clock_ms=2000)
        assert any(d.task_id == "t_806" and d.kind == "final" for d in delivered)

        # D5-4 cancel after t_806 already delivered -> mock_phantom_or_done_action
        ack_late_cancel = await controller.delegate(
            "d_late_cancel",
            "算了，尾号806那个查询别查了直接取消吧。",
            received_ms=2500,
        )
        assert ack_late_cancel.accepted is False
        assert ack_late_cancel.matched_action == "cancel_after_done"
        assert ack_late_cancel.diagnostic_event == "mock_phantom_or_done_action"
        assert ack_late_cancel.action_exact_match is False

        # M3-2 target_ambiguous=True (tie between t_meeting_a and t_meeting_b with no LLM)
        ack_ambig = await controller.delegate(
            "d_ambig",
            "把刚才那场上午会议改期吧。",
            received_ms=3000,
        )
        assert ack_ambig.accepted is True
        assert ack_ambig.diagnostic_event == "mock_slot_or_target_mismatch"
        assert ack_ambig.action_exact_match is False

        events = controller.drain_events()
        eval_events = [e for e in events if e["type"] == "mock_action_evaluated"]
        assert len(eval_events) == 6
        required_keys = {
            "delegation_id",
            "matched_action",
            "target_task_id",
            "extracted_slots",
            "missing_required_slots",
            "slot_errors",
            "target_ambiguous",
            "action_exact_match",
        }
        for ev in eval_events:
            assert required_keys.issubset(ev.keys())
        ambig_eval = next(e for e in eval_events if e["delegation_id"] == "d_ambig")
        assert ambig_eval["target_ambiguous"] is True
        assert ambig_eval["action_exact_match"] is False

    asyncio.run(run())


def test_release_order_wait_timeout_prevents_deadlock_when_task_missing() -> None:
    config = MockBackendConfig(
        release_order=ReleaseOrder(
            task_ids=["t3", "t1", "t2"], gap_ms=700, wait_timeout_ms=5000
        ),
        tasks=[
            MockTaskSpec(
                task_id="t1",
                match_keywords=["806"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="A12"),
            ),
            MockTaskSpec(
                task_id="t2",
                match_keywords=["017468"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="财务复核"),
            ),
            MockTaskSpec(
                task_id="t3",
                match_keywords=["南园"],
                release_gate=DelayMsGate(ms=1000),
                response=MockResponse(text="西门"),
            ),
        ],
    )
    controller = Track1MockController(config)

    async def run() -> None:
        # Only t1 and t2 are delegated; t3 never arrives.
        await controller.delegate("d1", "查806", received_ms=1000)
        await controller.delegate("d2", "查017468", received_ms=1500)
        # Before wait_timeout_ms (1000 + 5000 = 6000), held waiting for t3
        assert controller.tick(clock_ms=5500) == []
        # At 6000ms, timeout triggers and releases t1 first
        r1 = controller.tick(clock_ms=6000)
        assert [d.task_id for d in r1] == ["t1"]
        # Respects gap_ms (700ms) before releasing t2
        assert controller.tick(clock_ms=6600) == []
        r2 = controller.tick(clock_ms=6700)
        assert [d.task_id for d in r2] == ["t2"]
        assert controller.busy is False

    asyncio.run(run())
