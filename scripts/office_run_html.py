"""Render the fixed office speech/text comparison from selected, already scored trials."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import wave
from collections import Counter
from html import escape
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode_flac(path: Path) -> tuple[str, bytes]:
    """Encode stereo PCM16 WAV to lossless FLAC (or fallback to raw WAV)."""
    try:
        import av
        import numpy as np
    except ImportError:
        return ".wav", path.read_bytes()
    output = io.BytesIO()
    with (
        wave.open(str(path)) as source,
        av.open(output, "w", format="flac") as dest,
    ):
        if source.getnchannels() != 2 or source.getsampwidth() != 2:
            raise ValueError(f"Expected stereo PCM16 in {path}")
        stream = dest.add_stream("flac", rate=source.getframerate())
        stream.layout = "stereo"
        while chunk := source.readframes(8192):
            samples = np.frombuffer(chunk, dtype="<i2").reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(
                samples, format="s16", layout="stereo"
            )
            frame.sample_rate = source.getframerate()
            dest.mux(stream.encode(frame))
        dest.mux(stream.encode(None))
    return ".flac", output.getvalue()


def embedded_recording(path):
    """Embed lossless stereo audio, retaining the start time of the call."""
    ext, data = encode_flac(path)
    mime = "audio/flac" if ext == ".flac" else "audio/wav"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def external_recording(path: Path, audio_dir: Path, cid: str) -> str:
    """Write lossless audio to audio_dir/<cid>.flac for lazy HTTP loading."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    ext, data = encode_flac(path)
    dest = audio_dir / f"{cid}{ext}"
    dest.write_bytes(data)
    return f"{audio_dir.name}/{dest.name}"


CHECKS = {
    "terminal_state": "数据库终态",
    "written_content": "写入文本",
    "write_calls": "写入工具与次数",
    "confirmation": "操作授权时序",
    "order": "执行顺序",
    "looked_up": "有效查询",
    "answer": "最终业务答复",
}


def verdict(value):
    return {1: "通过", 0: "未通过", None: "缺分"}[value]


def judgment(score):
    reason = score["delivery"].get("explanation") or score["delivery"].get("reason", "")
    failed = [
        label for key, label in CHECKS.items() if score["checks"].get(key) is False
    ]
    unknown = [
        label
        for key, label in CHECKS.items()
        if key in score["checks"] and score["checks"][key] is None
    ]
    parts = []
    if failed:
        parts.append("未通过项：" + "、".join(failed))
    if unknown:
        parts.append("证据不足：" + "、".join(unknown))
    return (
        '<p class="checks">' + escape("　".join(parts)) + "</p>"
        if parts and not reason
        else (
            ('<p class="checks">' + escape("　".join(parts)) + "</p>" if parts else "")
            + "<details><summary>判分说明</summary><p>"
            + escape(reason)
            + "</p></details>"
        )
    )


def tool_event(name, payload, result):
    details = escape(json.dumps(payload, ensure_ascii=False, indent=2))
    return f'<details class="tool"><summary>{"工具返回" if result else "工具调用"} · {escape(name)}</summary><pre>{details}</pre></details>'


def utterance(role, text):
    return f'<span class="role">{role}</span><span class="speech">{escape(text) if text else "<em>该播放片段缺少转录</em>"}</span>'


def timelines(folder, trace):
    live = []
    for line in (folder / "events.jsonl").read_text().splitlines():
        ev = json.loads(line)
        kind = ev["event"]
        if kind == "user_start":
            item = utterance(f"用户 · 第 {ev['step']} 轮", ev["utterance"])
        elif kind in ("tool_start", "tool_end"):
            result = kind == "tool_end"
            item = tool_event(
                ev["name"], ev["result"] if result else ev["arguments"], result
            )
        else:
            continue
        live.append((ev["at_ms"], item))
    for seg in read(folder / "played_asr.json")["segments"]:
        live.append((seg["start_ms"], utterance("助手 · 播放转录", seg["text"])))
    speech = []
    for ms, item in sorted(live, key=lambda x: x[0]):
        seconds = ms // 1000
        clock = f"{seconds // 60:02}:{seconds % 60:02}"
        speech.append(
            f'<li><button class="seek" data-seconds="{ms / 1000:.3f}" title="从此处播放">{clock}</button><div>{item}</div></li>'
        )
    text = []
    step = 0
    for ev in trace["events"]:
        kind = ev["kind"]
        if kind == "user":
            step = ev["step"]
            item = utterance("用户", ev["text"])
        elif kind == "assistant":
            item = utterance("助手", ev["text"])
        elif kind in ("tool_start", "tool_end"):
            result = kind == "tool_end"
            item = tool_event(
                ev["name"], ev["result"] if result else ev["args"], result
            )
        else:
            continue
        text.append(f"<li><small>第 {step} 轮</small><div>{item}</div></li>")
    return "".join(speech), "".join(text)


def card(cid, voice, text, *, audio_dir: Path | None = None):
    selected = read(voice / "selected" / f"{cid}.json")
    folder = (voice / selected["trace"]).resolve()
    if not folder.is_relative_to(voice.resolve()):
        raise ValueError(f"Invalid selected trace for {cid}")
    run = read(folder / "run.json")
    case_file = voice / "pack" / cid / "case.json"
    case = read(case_file)
    trace = read(text / "traces" / f"{cid}.json")
    speech_score = read(voice / "scores" / f"{cid}.json")
    text_score = read(text / "scores_final" / f"{cid}.json")
    if (
        not (cid == run["case"] == trace["case_id"] == case["case_id"])
        or hashlib.sha256(case_file.read_bytes()).hexdigest() != run["case_sha256"]
        or run["db_sha256"] != trace["db_sha256"]
        or speech_score["trace"] != selected["trace"]
        or [s["utterance"] for s in case["user_script"]]
        != [e["text"] for e in trace["events"] if e["kind"] == "user"]
    ):
        raise ValueError(f"Mismatched speech/text inputs or scores for {cid}")
    dialogue, written = timelines(folder, trace)
    reference = case["reference"]
    live_pass, text_pass = speech_score["reward"], text_score["reward"]
    group = {
        (1, 1): "两者通过",
        (0, 1): "仅文本通过",
        (1, 0): "仅语音通过",
        (0, 0): "两者未通过",
    }.get((live_pass, text_pass), "含缺分")
    columns = []
    for model, score, turns in [
        ("GPT-Live Client", speech_score, dialogue),
        ("Terra 文本", text_score, written),
    ]:
        columns.append(
            f'<section><h3>{model} <strong class="v{score["reward"]}">{verdict(score["reward"])}</strong></h3>{judgment(score)}<ol>{turns}</ol></section>'
        )
    facts = "".join(f"<li>{escape(s)}</li>" for s in reference[2:])
    audio_path = folder / "call-listen.wav"
    if audio_dir is not None:
        audio_attr = f'data-src="{escape(external_recording(audio_path, audio_dir, cid))}"'
    else:
        audio_attr = f'src="{embedded_recording(audio_path)}"'
    html = f'''<details class="case" id="{escape(cid)}" data-group="{group}"><summary>
    <b>{escape(cid)}</b><span>{escape(reference[1])}</span><small>{escape(reference[0].split("·")[-1].strip())} · {escape(case["factor"])}</small><strong>{group}</strong></summary>
    <div class="inside"><details><summary>题目参考与业务约束</summary><ul>{facts}</ul></details>
    <audio controls preload="none" aria-label="{escape(cid)} 通话录音" {audio_attr}></audio>
    <div class="columns">{"".join(columns)}</div></div></details>'''
    return html, group, live_pass, text_pass


def build_comparison(
    voice: Path, text: Path, out: Path, tasks=None, *, lazy_audio: bool = False
):
    ids = sorted(read(voice / "pack/manifest.json")["cases"])
    if tasks:
        unmatched = [
            prefix for prefix in tasks if not any(n.startswith(prefix) for n in ids)
        ]
        if unmatched:
            raise ValueError(f"Unknown task IDs: {unmatched}")
        ids = [n for n in ids if any(n.startswith(prefix) for prefix in tasks)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct office case IDs")
    audio_dir = out.parent / "audio" if lazy_audio else None
    cards, groups, live, terra = zip(
        *(card(n, voice, text, audio_dir=audio_dir) for n in ids)
    )

    def rate(scores):
        n = sum(s is not None for s in scores)
        return (
            f"{sum(s == 1 for s in scores)}/{n}（{sum(s == 1 for s in scores) / n:.0%}）"
            if n
            else "缺分"
        )

    buttons = "".join(
        f'<button data-group="{g}">{g} {n}</button>' for g, n in Counter(groups).items()
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>办公主集 · 语音与文本逐题对照</title><style>
    *{{box-sizing:border-box}}body{{margin:0 auto;max-width:1500px;padding:clamp(14px,3vw,46px);background:#f5f6f5;color:#182c2b;font:16px/1.6 system-ui,sans-serif}}
    h1{{line-height:1.22;font-size:clamp(24px,3.4vw,44px);margin:0 0 12px}} h3{{margin:0 0 .4em}}
    .case,nav{{background:#fff;border:1px solid #d3dcda;border-radius:8px;margin:8px 0}} nav{{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:10px}}
    button,input{{font:inherit}}button,summary{{cursor:pointer}} nav button,input{{padding:.28em .7em;background:#fff;border:1px solid #afc0bc;border-radius:5px}}
    nav button[aria-pressed=true]{{background:#18554e;color:white}} .case>summary{{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;padding:12px 16px}}
    .case>summary::before{{content:"▸"}} .case[open]>summary::before{{content:"▾"}} .case>summary strong{{margin-left:auto}}
    small,.role{{color:#566865}} .inside{{padding:6px 16px 14px}}audio{{width:100%;margin:10px 0}} .columns{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
    section{{min-width:0;padding:12px;background:#f7f9f8;border-top:3px solid #438277}}section+section{{border-color:#7172aa}}
    .v0,.checks{{color:#963f2f}}.v1{{color:#196a49}}h3 strong{{font-size:.8em}} ol{{list-style:none;padding:0}}ol li{{display:grid;grid-template-columns:55px minmax(0,1fr);gap:8px;border-top:1px solid #dbe0de;padding:.5em 0}}
    .role{{font-size:.8em;display:block}}.speech,pre{{white-space:pre-wrap;overflow-wrap:anywhere}}pre{{font-size:.82em}}.tool summary{{color:#53686a;font-size:.85em}}
    .seek{{align-self:start;border:none;color:#245a68;background:transparent;text-decoration:underline;font:13px monospace}} @media(max-width:760px){{.columns{{grid-template-columns:1fr}}}}
    </style><main><h1>办公主集 · 语音与文本逐题对照</h1>
    <p>{len(ids)} 道四轮题 · Pass@1　<b>GPT-Live Client {rate(live)}</b>　｜　<b>Terra 文本 {rate(terra)}</b></p>
    <p>展开题目可听完整对话。语音栏显示用户 TTS 文本与助手实际播放录音的 ASR，点击时间可跳听。文本栏按原始轮次显示 Terra 的回复。工具调用和返回值可单独展开。</p>
    <nav aria-label="筛选题目"><button data-group="全部" aria-pressed="true">全部 {len(ids)}</button>{buttons}<input type="search" aria-label="搜索题号或题名" placeholder="搜索题号或题名"><span id="count"></span></nav>
    {"".join(cards)}</main><script>
    const cases=[...document.querySelectorAll('.case')],nav=document.querySelector('nav'),search=nav.querySelector('input');let group='全部';
    function filter(){{let n=0;for(const c of cases){{c.hidden=(group!=='全部'&&c.dataset.group!==group)||!c.firstElementChild.textContent.toLowerCase().includes(search.value.trim().toLowerCase());if(!c.hidden)n++;}}document.getElementById('count').textContent='显示 '+n+' 题';}}
    nav.onclick=e=>{{if(!e.target.matches('button'))return;group=e.target.dataset.group;for(const b of nav.querySelectorAll('button'))b.setAttribute('aria-pressed',b===e.target);filter();}};search.oninput=filter;
    function loadAudio(el){{const a=el.querySelector('audio');if(a&&!a.getAttribute('src')&&a.dataset.src){{a.src=a.dataset.src;}}return a;}}
    for(const c of cases){{c.addEventListener('toggle',()=>{{if(c.open)loadAudio(c);}});}}
    document.addEventListener('click',e=>{{if(e.target.matches('.seek')){{const a=loadAudio(e.target.closest('.case'));const sec=Number(e.target.dataset.seconds);const go=()=>{{a.currentTime=sec;a.play().catch(()=>{{}});}};if(a.readyState>=1)go();else{{a.addEventListener('loadedmetadata',go,{{once:true}});a.load();}}}}}});
    document.addEventListener('play',e=>{{if(e.target.matches('audio'))document.querySelectorAll('audio').forEach(a=>{{if(a!==e.target)a.pause();}})}},true);
    </script></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return len(ids)
