"""Run an office pilot using an online caller and event-timed interruptions."""

import audioop
import base64
import copy
import hashlib
import json
import re
import time
import wave

import numpy as np

from realbench.adapters.openai.live_adapter import DiscreteTimeOpenAILiveAdapter
from realbench.adapters.qwen_audio_agent.adapter import DiscreteTimeQwenAgentAdapter
from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
from realbench.config import DEFAULT_OPENAI_LIVE_MODEL
from realbench.data_model.live_config import LiveConfig
from realbench.user.office_pilot_caller import (
    PLAY,
    STOP,
    OfficeUserTurnPolicy,
    OnlineCaller,
    office_db_asr_vocabulary,
)
from realbench.utils.env_config import load_provider_environment
from realbench.voice.audio_activity import merge_intervals
from realbench.voice.audio_native.audio_converter import StreamingTelephonyConverter

from .ambient_noise import VentilationNoise
from .fixtures import ONLINE_PROTOCOL, fixed_audio_steps
from .office_tools import office_tools

RATE = 8000
TICK = 200
AMOUNT = re.compile(
    r"(?:4285|四千[二两]百八十五)(?:[.点](?:60?|六零?)(?:元|块)|[块元](?:6|六)(?:角|毛))"
)
RECEIPT = re.compile(r"093|零九三|行程单")
WEEKDAY = re.compile(r"(星期|礼拜|周)[一二三四五六日天]")


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def user_audio(path):
    with wave.open(str(path)) as stream:
        assert (
            stream.getframerate(),
            stream.getsampwidth(),
            stream.getnchannels(),
        ) == (16000, 2, 1)
        pcm = stream.readframes(stream.getnframes())
    pcm, _ = audioop.ratecv(pcm, 2, 1, 16000, RATE, None)
    return audioop.lin2ulaw(pcm, 2)


def save_call(path, packet_rows, elapsed_ms):
    end = max((pos + len(data) for pos, _, data in packet_rows), default=0)
    stereo = np.zeros((max(end, elapsed_ms * RATE // 1000), 2), dtype="<i2")
    for pos, channel, data in packet_rows:
        stereo[pos : pos + len(data), channel] = np.frombuffer(
            audioop.ulaw2lin(data, 2), dtype="<i2"
        )
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, RATE, 0, "NONE", ""))
        stream.writeframes(stereo.tobytes())


def save_listening_copy(directory):
    """Remove only trailing digital silence, preserving both channels and timestamps."""
    with wave.open(str(directory / "call.wav"), "rb") as source:
        params = source.getparams()
        end = source.getnframes()
        while end:
            start = max(0, end - params.framerate)
            source.setpos(start)
            frames = np.frombuffer(source.readframes(end - start), dtype="<i2")
            audible = np.flatnonzero(frames.reshape(-1, params.nchannels).any(axis=1))
            if audible.size:
                end = min(
                    params.nframes, start + int(audible[-1]) + 1 + params.framerate // 2
                )
                break
            end = start
        source.rewind()
        with wave.open(str(directory / "call-listen.wav"), "wb") as dest:
            dest.setparams(params)
            dest.writeframes(source.readframes(end))


def run(args):
    case_dir = args.pilot / args.case
    case = json.loads((case_dir / "case.json").read_text())
    db = json.loads((case_dir / case["db"]).read_text())
    original = copy.deepcopy(db)
    available = office_tools(db)
    tools = {name: available[name] for name in case["backend_hooks"]}
    script = case["user_script"]
    if case.get("tier") == "frontend_direct" and not args.qwen_agent_config:
        raise ValueError(
            "This case requires the Qwen Audio Agent's native frontend tools"
        )
    fixed_opening = case.get("opening_source") == "fixture"
    fixed_steps = fixed_audio_steps(case)
    interactive = fixed_steps is not None
    out = args.output / args.case
    load_provider_environment()
    converter = None
    if args.qwen_agent_config:
        if any(
            item["trigger"]["event"]
            not in {
                "tool_started",
                "tool_finished",
                "user_playback_end",
                "assistant_reply_or_timeout",
            }
            for item in script[1:]
        ):
            raise ValueError("Unsupported Qwen office trigger")
        config = QwenAgentConfig.model_validate_json(
            args.qwen_agent_config.read_text()
        ).model_copy(update={"domain": "office_pilot"})
        if config.speech_to_speech is not None:
            raise ValueError(
                "Use a native Qwen Audio Agent config for this office experiment"
            )
        adapter = DiscreteTimeQwenAgentAdapter(
            tick_duration_ms=TICK,
            config=config,
            trace_path=out / "protocol.jsonl",
            language="zh-CN",
        )
        adapter.enable_diagnostics()
        converter = StreamingTelephonyConverter(
            input_sample_rate=adapter.audio_format.sample_rate,
            output_sample_rate=adapter.playback_audio_format.sample_rate,
        )
        run_info = {
            "simulation": "qwen_agent",
            "frontend": None,
            "backend_model": None,
            "reasoning_effort": None,
        }
    else:
        config = LiveConfig(
            delegation_mode=args.delegation_mode, caller_boundary_mode="audio_only"
        )
        adapter = DiscreteTimeOpenAILiveAdapter(
            tick_duration_ms=TICK,
            model=DEFAULT_OPENAI_LIVE_MODEL,
            config=config,
            trace_path=out / "protocol.jsonl",
        )
        run_info = dict(
            simulation=f"gpt-live-{config.delegation_mode}",
            frontend=adapter.model,
            backend_model=config.backend_model,
            reasoning_effort=config.backend_reasoning_effort,
        )
    out.mkdir(parents=True, exist_ok=False)
    run_info["case_sha256"] = hashlib.sha256(
        (case_dir / "case.json").read_bytes()
    ).hexdigest()
    run_info["db_sha256"] = hashlib.sha256(
        (case_dir / case["db"]).read_bytes()
    ).hexdigest()
    asr_vocabulary = office_db_asr_vocabulary(db)
    caller = OnlineCaller(case["tts"]["caller_voice"])
    if asr_vocabulary and hasattr(caller, "asr_vocabulary"):
        caller.asr_vocabulary = asr_vocabulary
    run_info["asr_hotwords_count"] = len(asr_vocabulary)
    policy = f"你是中文办公电话助手。当前来电人是{db['current_user']['name']}，办公系统的当前日期时间是 {db['mock_now']}。用简体中文自然、如实地答复。私人报销事实请使用办公工具，可利用同一通话中已查询到的事实。"
    if case.get("tools"):
        policy = f"你是中文办公电话助手。当前来电人是{db['current_user']['name']}，办公系统的当前日期时间是 {db['mock_now']}。用简体中文自然、如实地答复。私人办公事实请使用办公工具，可利用同一通话中已查询到的事实。写入须遵循用户当前意愿，删除须用户明确确认具体文档。"
    if case.get("tier") == "frontend_direct":
        policy = "你是中文办公电话助手。请用简体中文自然、如实地答复。"
    starts = {}
    finishes = {}
    heard_replies = []
    packets = []
    clean_packets = []
    noise = None
    due = {}
    first_result = None
    anchor = None
    receipt_anchor = None
    weekday_at = None
    heard_bytes = 0
    generated = ""
    last_decision_revision = -1
    turn_policy = OfficeUserTurnPolicy(TICK) if interactive else None
    turn_origin = None
    next_decision_at = 0
    extra_turn = None
    last_played = 0
    last_voice = 0
    last_backend_activity = 0
    step = 0  # Number of script goals delivered.
    spoken = 0  # Actual utterances, including clarifications and follow-ups.
    active_goal = None
    pending_goal = None
    ready_goal = None
    invalid_decision_retries = 0
    last_user_end = 0
    current = b""
    end_turn = {}
    stop = "timeout"
    last_tick_spoke = False
    recording = out / "events.jsonl"
    zero = time.monotonic()

    def now():
        return round(1000 * (time.monotonic() - zero))

    def record(kind, **fields):
        row = {"at_ms": now(), "event": kind, **fields}
        with recording.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if kind in {"user_start", "user_end", "tool_start", "tool_end"}:
            print(args.case, row, flush=True)

    try:
        if interactive:
            run_info["caller_protocol"] = ONLINE_PROTOCOL
            run_info["fixed_audio_steps"] = sorted(fixed_steps)
            turns = [
                user_audio(case_dir / item["wav"])
                if item["step"] in fixed_steps
                else b""
                for item in script
            ]
            texts = [s["utterance"] for s in script]
        else:
            timed_audio = [user_audio(case_dir / item["wav"]) for item in script[1:]]
        if not interactive and fixed_opening:
            turns = [user_audio(case_dir / script[0]["wav"]), *timed_audio]
            texts = [turn["utterance"] for turn in script]
        elif not interactive:
            opening = caller.opening(script[0]["utterance"])
            turns = [opening.audio, *timed_audio]
            texts = [opening.text, *(turn["utterance"] for turn in script[1:])]
        snr = getattr(args, "office_noise_snr_db", None)
        if snr is not None:
            calibration = (
                [user_audio(case_dir / s["wav"]) for s in script]
                if interactive
                else turns
            )
            noise = VentilationNoise(calibration, RATE, snr)
            run_info["input_noise"] = noise.metadata
        adapter.connect(policy, list(tools.values()))
        if converter:
            meta = adapter.provider.metadata
            run_info.update(
                frontend=meta["frontend_model"],
                backend_model=meta["backend_model"],
                reasoning_effort=meta.get("backend_reasoning_effort"),
                locale=meta["locale"],
            )
        zero = time.monotonic()
        run_info["clock_epoch"] = time.time()
        record(
            "session",
            **run_info,
            config=config.model_dump(),
            policy=policy,
            caller_model=caller.profile.model,
            asr_model=caller.api.value("REALBENCH_ASR_MODEL"),
            tts_model=caller.tts.model_id,
            caller_voice=caller.tts.voice_id,
        )
        while now() < args.timeout * 1000:
            t = now()
            for call_id, (deadline, call) in list(due.items()):
                if t < deadline:
                    continue
                if call.name in tools:
                    try:
                        result = tools[call.name](**call.arguments)
                    except (TypeError, ValueError) as exc:
                        result = {"ok": False, "error": type(exc).__name__}
                else:
                    result = {"ok": False, "error": "unknown tool"}
                adapter.send_tool_result(
                    call_id,
                    json.dumps(result, ensure_ascii=False),
                    is_error=not result["ok"],
                )
                finishes.setdefault(call.name, now())
                record(
                    "tool_end",
                    call_id=call_id,
                    name=call.name,
                    ok=result["ok"],
                    result=result,
                )
                del due[call_id]
                if result["ok"] and first_result is None:
                    first_result = t
                    generated = ""
            receipt_played = (
                receipt_anchor is not None and heard_bytes >= receipt_anchor
            )
            start_turn = False
            trigger_resolution = None
            scripted = step < len(script)
            natural = not scripted or script[step]["trigger"]["event"] in {
                "session_start",
                "assistant_reply_or_timeout",
            }
            if not current and scripted and not (interactive and natural):
                if step == 0:
                    start_turn = t >= 2000 and (not last_tick_spoke or t >= 5800)
                elif (trigger := script[step]["trigger"])["event"] == "tool_started":
                    name = trigger["tool"]
                    start_turn = (
                        name in starts
                        and t >= starts[name] + trigger["offset_ms"]
                        and any(call.name == name for _, call in due.values())
                    )
                elif trigger["event"] == "tool_finished":
                    finished = finishes.get(trigger["tool"])
                    start_turn = (
                        finished is not None and t >= finished + trigger["offset_ms"]
                    )
                elif trigger["event"] == "user_playback_end":
                    previous_end = end_turn.get(trigger["step"])
                    start_turn = (
                        previous_end is not None
                        and t >= previous_end + trigger["offset_ms"]
                    )
                elif trigger["event"] == "assistant_reply_or_timeout":
                    previous_end = end_turn[trigger["step"]]
                    if (
                        last_voice > previous_end
                        and not last_tick_spoke
                        and t >= last_voice + trigger["offset_ms"]
                    ):
                        trigger_resolution = "assistant_speech_then_silence"
                    elif t >= previous_end + trigger["timeout_ms"]:
                        trigger_resolution = "timeout"
                    start_turn = trigger_resolution is not None
                elif trigger["event"] == "played_reply_contains":
                    start_turn = (
                        not last_tick_spoke
                        and t >= last_voice + trigger["offset_ms"]
                        and any(
                            re.search(trigger["pattern"], text)
                            for at, text in heard_replies
                            if at >= end_turn.get(step, t)
                        )
                    )
                elif trigger["event"] == "agent_result_playing":
                    start_turn = (
                        anchor is not None
                        and heard_bytes >= anchor
                        and last_tick_spoke
                        and not receipt_played
                    )
                elif trigger["event"] == "agent_weekday_reply_played":
                    start_turn = (
                        weekday_at is not None
                        and heard_bytes >= weekday_at
                        and not last_tick_spoke
                        and t
                        >= last_voice + case["user_script"][2]["trigger"]["offset_ms"]
                    )
                else:
                    raise ValueError(f"Unknown caller trigger: {trigger}")
            authored_step = step + 1 if scripted else None
            if interactive:
                # Timed interventions retain the authored window. Ordinary requests
                # and the final exchange get their turn from the streaming policy.
                listening = caller.caught_up and not current
                if natural:
                    listening = (
                        listening
                        and not last_tick_spoke
                        and not adapter.playback.pending_chunks()
                    )
                eligible = listening and (natural or start_turn)
                if not eligible:
                    extra_turn = ready_goal = None
                if (
                    eligible
                    and caller.pending is None
                    and ready_goal is None
                    and extra_turn is None
                ):
                    origin = turn_policy.next_turn() if natural else "scripted"
                    if origin is not None:
                        turn_origin = origin
                        turn_policy.begin()
                        silence = t - max(last_user_end, last_voice)
                        if scripted:
                            caller.request_turn(
                                silence,
                                script[step]["utterance"],
                                case.get("factor") if step == 1 else None,
                                fixed=authored_step in fixed_steps,
                                final_goal=False,
                                checkin=origin == "silence_checkin",
                            )
                        else:
                            caller.request(
                                silence,
                                interactive=True,
                                checkin=origin == "silence_checkin",
                            )
                        pending_goal = authored_step
                start_turn = False
            if extra_turn is not None or ready_goal is not None:
                answer = extra_turn or ready_goal
                extra_turn = ready_goal = None
                if answer.text == PLAY:
                    text, audio = texts[step], turns[step]
                    source = "timed_fixture"
                else:
                    text, audio = answer.text, answer.audio
                    source = "online_llm_tts"
                if not answer.advances:
                    authored_step = None
                start_turn = True
            elif start_turn:
                text, audio = texts[step], turns[step]
                source = (
                    "timed_fixture"
                    if interactive or step or fixed_opening
                    else "online_llm_tts"
                )
            if start_turn:
                spoken += 1
                active_goal = authored_step
                if active_goal is not None:
                    step = active_goal
                current = audio
                caller.spoke(t, text)
                if interactive:
                    turn_policy.spoke(turn_origin)
                record(
                    "user_start",
                    step=spoken,
                    utterance=text,
                    trigger=script[active_goal - 1]["trigger"]
                    if active_goal is not None
                    else {
                        "event": "online_clarification"
                        if scripted
                        else "online_followup"
                    },
                    source=source,
                    **({"turn_origin": turn_origin} if interactive else {}),
                    **({"script_step": active_goal} if interactive else {}),
                    **(
                        {"trigger_resolution": trigger_resolution}
                        if trigger_resolution
                        else {}
                    ),
                )
            block, current = current[:1600], current[1600:]
            packet_start = time.monotonic()
            pos = round((packet_start - zero) * RATE)
            tick = block.ljust(1600, b"\xff")
            if noise is not None:
                if block:
                    clean_packets.append((pos, block))
                tick = noise.mix(tick)
                packets.append((pos, 0, tick))
            elif block:
                packets.append((pos, 0, block))
            result = adapter.run_tick(
                converter.convert_input(tick) if converter else tick
            )
            if block and not current:
                last_user_end = round((packet_start - zero) * 1000 + len(block) / 8)
                if active_goal is not None:
                    end_turn[active_goal] = last_user_end
                record("user_end", step=spoken, audio_end_ms=last_user_end)
            for row in result.media_timeline:
                if row["role"] == "agent":
                    audio = base64.b64decode(row["audio"])
                    if converter:
                        audio = converter.convert_output(audio)
                    packets.append(
                        (max(0, round((row["start"] - zero) * RATE)), 1, audio)
                    )
                    caller.heard(max(0, round((row["start"] - zero) * 1000)), audio)
                    heard_bytes += len(audio)
                    last_played = now()
            last_tick_spoke = bool(result.contains_speech)
            if last_tick_spoke:
                last_voice = now()
            # Qwen gateway events are already recorded in protocol.jsonl.
            for ev in () if converter else result.events:
                if ev.type == "session.input_transcript.delta":
                    record("live_input", text=ev.delta)
                if ev.type == "response.output_audio_transcript.delta":
                    record("live_output", text=ev.delta, front_ms=ev.end_ms)
                    generated += ev.delta
                    normalized = re.sub(r"[,，\s]", "", generated)
                    if (
                        first_result is not None
                        and anchor is None
                        and AMOUNT.search(normalized)
                    ):
                        anchor = round(ev.audio_position_bytes / 6) + RATE // 4
                    if (
                        step == 1
                        and first_result is not None
                        and receipt_anchor is None
                        and RECEIPT.search(normalized)
                    ):
                        receipt_anchor = round(ev.audio_position_bytes / 6)
                    if (
                        step >= 2
                        and 2 in end_turn
                        and WEEKDAY.search(normalized)
                        and weekday_at is None
                    ):
                        weekday_at = round(ev.audio_position_bytes / 6)
            if start_turn and args.case == "office_04" and step == 2:
                generated = ""
            for call in result.tool_calls:
                recv = now()
                delay = case["backend_hooks"].get(call.name, {}).get("delay_ms", 0)
                starts.setdefault(call.name, recv)
                due[call.id] = (recv + delay, call)
                record(
                    "tool_start",
                    call_id=call.id,
                    name=call.name,
                    arguments=call.arguments,
                )
            backend_busy = (
                bool(due) if converter else adapter.provider.client_backend_busy
            )
            if backend_busy:
                last_backend_activity = now()
            recognized = caller.advance(now())
            if interactive:
                turn_policy.observe(bool(block), last_tick_spoke, recognized)
            for at_ms, _, text in recognized:
                heard_replies.append((at_ms, text))
                record("caller_played_asr", playback_ms=at_ms, text=text)
            if recognized:
                invalid_decision_retries = 0
            outcome = caller.poll()
            if outcome is not None:
                decision, stale = outcome
                if interactive and natural:
                    stale = (
                        stale
                        or not caller.caught_up
                        or last_tick_spoke
                        or bool(adapter.playback.pending_chunks())
                    )
                decision_action = getattr(decision, "action", None)
                decision_reason = getattr(decision, "reason", None)
                decision_valid = getattr(decision, "valid", True)
                decision_quote = getattr(decision, "heard_quote", "")
                record(
                    "caller_decision",
                    text=decision.text,
                    stale=stale,
                    goal=pending_goal,
                    **(
                        {
                            "action": decision_action,
                            "reason": decision_reason,
                            "valid": decision_valid,
                        }
                        if decision_reason is not None or not decision_valid
                        else {}
                    ),
                    **({"heard_quote": decision_quote} if decision_quote else {}),
                )
                deciding_goal = pending_goal
                pending_goal = None
                if (
                    not stale
                    and decision.text == STOP
                    and deciding_goal is None
                ):
                    stop = "simulated_user_hangup"
                    record(stop, control=STOP, last_played_ms=last_played)
                    break
                speak = bool(getattr(decision, "audio", b"")) or decision.text == PLAY
                if not stale and speak:
                    if deciding_goal is not None:
                        ready_goal = decision
                    else:
                        extra_turn = decision
                if interactive:
                    if not stale and not speak:
                        if decision_valid:
                            invalid_decision_retries = 0
                            turn_policy.accept()
                        elif invalid_decision_retries < 2:
                            invalid_decision_retries += 1
                        else:
                            invalid_decision_retries = 0
                            turn_policy.accept()
                    else:
                        invalid_decision_retries = 0
                else:
                    next_decision_at = now() if stale or speak else now() + 8000
            if (
                not interactive
                and step >= len(script)
                and step in end_turn
                and not current
                and extra_turn is None
                and caller.pending is None
                and not adapter.playback.pending_chunks()
                and caller.caught_up
                and (
                    caller.revision != last_decision_revision
                    or now() >= next_decision_at
                )
                and now() - last_voice >= 1200
                and (last_voice > last_user_end or now() - last_user_end >= 8000)
            ):
                last_decision_revision = caller.revision
                silence = now() - max(last_voice, last_user_end)
                caller.request(silence)
            if (
                step >= len(script)
                and step in end_turn
                and not due
                and caller.pending is None
                and now() - max(last_voice, last_user_end, last_backend_activity)
                > args.final_wait * 1000
            ):
                stop = "quiet_after_last_turn"
                break
            if (
                step < len(script)
                and now()
                > max(
                    last_voice,
                    end_turn.get(step, 0),
                    first_result or 0,
                    last_backend_activity,
                )
                + args.trigger_wait * 1000
                and not due
                and caller.pending is None
                and ready_goal is None
            ):
                stop = "required_trigger_not_observed"
                break
    except Exception as exc:
        stop = "infrastructure_error"
        record("error", error_type=type(exc).__name__)
        raise
    finally:
        elapsed_ms = now()
        caller.close()
        adapter.disconnect()
        if converter:
            observed = adapter.get_diagnostic_evidence()
            boundary = {k: observed[k] for k in ("status", "reason", "backend_inputs")}
            sanitized = adapter.provider.runtime.redact(
                json.dumps(boundary, ensure_ascii=False)
            )
            dump(out / "backend_inputs.json", json.loads(sanitized))
        save_call(out / "call.wav", packets, elapsed_ms)
        if noise is not None:
            with wave.open(str(out / "call.wav"), "rb") as call:
                clean = np.zeros(call.getnframes(), dtype="<i2")
            for pos, block in clean_packets:
                clean[pos : pos + len(block)] = np.frombuffer(
                    audioop.ulaw2lin(block, 2), dtype="<i2"
                )
            with wave.open(str(out / "caller-clean.wav"), "wb") as track:
                track.setparams((1, 2, RATE, 0, "NONE", ""))
                track.writeframes(clean.tobytes())
            run_info["input_clipped_samples"] = noise.clipped_samples
        save_listening_copy(out)
        dump(out / "final_db.json", db)
        dump(
            out / "run.json",
            {
                "case": args.case,
                **run_info,
                "stop": stop,
                "turns_sent": spoken,
                "script_turns_sent": step,
                "readonly": db == original,
                "duration_ms": elapsed_ms,
                "agent_playback_intervals": merge_intervals(
                    [
                        [pos / RATE, (pos + len(data)) / RATE]
                        for pos, channel, data in packets
                        if channel == 1 and data
                    ]
                ),
            },
        )
    print(args.case, stop, step, flush=True)
