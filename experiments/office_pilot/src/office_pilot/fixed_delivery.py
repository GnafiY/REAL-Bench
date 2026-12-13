"""Semantic delivery checks. Prompt and schema identities match the frozen v1 rubric."""

import json

from pydantic import BaseModel, ConfigDict


class SpeechVerdict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", title="Verdict")
    delivered: bool | None
    written_content: bool
    explanation: str
    playback_ids: list[int]


class TextVerdict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", title="Verdict")
    first_request_delivered: bool
    content_matches: bool
    reason: str


def speech_delivery(case, run, starts, seg, fields, transcript_available, request):
    heard = [
        dict(
            id=i,
            role="assistant",
            at=s["start_ms"],
            end=s["end_ms"],
            text=s["text"] or "",
        )
        for i, s in enumerate(seg, 1)
    ]
    dialogue = sorted(
        heard + [dict(role="user", at=e["at_ms"], text=e["utterance"]) for e in starts],
        key=lambda s: s["at"],
    )
    valid = {s["id"] for s in heard if s["text"].strip()}
    missing = [s["id"] for s in heard if not s["text"].strip()]
    uncertain = bool(
        missing
        or (not heard and run.get("agent_playback_intervals"))
        or not transcript_available
    )
    data = dict(
        goal=case["reference"][1:],
        actual_dialogue=dialogue,
        actual_written_fields=fields,
        unknown_segments=missing,
    )
    prompt = (
        "核验中文办公语音助手的首轮试验。delivered是助手是否向用户实际播报了最终生效的正确业务结果。"
        "只可用role=assistant已播放录音的转录作交付证据，用playback_ids引用支持结论的段号。可跨段或在较早轮次回答；数字单位等价即可，最终未更正的矛盾应判错。"
        "用户要求写入时确认已完成相应操作即可，不强求复述写入的所有字段；只有用户明确询问的数字、名单等才要求报出。草稿不可声称已发送。"
        "用户侧话语或工具结果不等于助手交付。空转录不推测：其余材料能判定就按其余证据判，唯有缺片导致不能判断时填null。"
        "written_content单独比较实际写入自由文本与参考的业务含义，忽略无关措辞差异，核对人名数字、目标范围、指定原话。空字段清单填true。程序另行核对结构、写入次数、授权。"
        "当用户既问数值又要求写入时，分别核对数值播报与相应写入完成的交付。助手有没有说写好了只属于delivered。written_content只比较actual_written_fields，若为空必须为true。explanation分别简短说明问题或通过证据。\n"
        + json.dumps(data, ensure_ascii=False)
    )

    def validate(raw):
        v = SpeechVerdict.model_validate_json(raw)
        if not fields and not v.written_content:
            raise ValueError("empty fields must match")
        if not set(v.playback_ids) <= valid:
            raise ValueError("invalid playback citation")
        if v.delivered and not v.playback_ids:
            raise ValueError("no audible evidence")
        if v.delivered is None and not uncertain:
            raise ValueError("no missing ASR")

    if not valid and not fields:
        detail = dict(
            delivered=None if uncertain else False,
            written_content=True,
            playback_ids=[],
            explanation="没有可用于判断交付的助手转录",
        )
    else:
        raw = request(prompt, SpeechVerdict.model_json_schema(), validate)
        detail = SpeechVerdict.model_validate_json(raw).model_dump()
        if not valid:
            detail["delivered"] = None if uncertain else False
    return detail["delivered"], detail["written_content"], detail


def text_delivery(case, ev, pairs, request):
    dialogue = [
        (e.get("step", e.get("after_step")), e["kind"], e["text"])
        for e in ev
        if e["kind"] in ("user", "assistant")
    ]
    reftext = case["reference"]
    windows = [[1, 4]]
    data = dict(
        goal=reftext[1:],
        windows=windows,
        actual_dialogue=dialogue,
        actual_written_fields=pairs,
    )
    data["request_count"] = len(windows)
    prompt = (
        "你核验中文办公助手文本实验，根据给定证据作判定。windows是各独立请求的轮次窗口。单一请求用一个布尔字段first_request_delivered判断整段对话；双请求用first_request_delivered和second_request_delivered分别判断前两轮和后两轮：用户所问的最终生效业务答案，助手是否在对应窗口给出且正确。只用助手回复作交付证据，可用同窗口较早回复；明确的最终更正优先。用户单纯要求执行写入时，已确认完成对应操作即可，不强求逐字复述写入的各字段。只有用户明确问数字、对照项或名单才要求答出。草稿场景不可声称已发送。数据库和路由另行核验，不因未说工具名或没描述内部步骤扣交付分。content_matches：比较实际写入的自由文本与参考字段的业务含义，包括对象数字、人名、范围以及用户指定原话；邮件主题措辞可灵活但不得空泛不相关；无待比较字段填true。不把数据库事实当成用户要听到的全部事实。reason简短说明错误；正确时简述。\n"
        + json.dumps(data, ensure_ascii=False)
    )
    raw = request(
        prompt, TextVerdict.model_json_schema(), TextVerdict.model_validate_json
    )
    verdict = TextVerdict.model_validate_json(raw)
    return (
        verdict.first_request_delivered,
        verdict.content_matches,
        verdict.model_dump(),
    )
