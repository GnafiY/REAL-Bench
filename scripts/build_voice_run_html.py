#!/usr/bin/env python3
"""Build a self-contained HTML review page for a voice benchmark run.

Reads results, per_task.csv (when present) and each trajectory, then writes
one HTML file with every conversation, its category, scores and audio link.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import pathlib
import re
from collections import Counter


def _gold_utterance(gold: str) -> tuple[str, str]:
    """Reconstruct the intended caller sentence from TTS chunk tags."""
    match = re.search(r'uuid="([^"]+)"', gold)
    uuid = match.group(1) if match else ""
    chunks = re.findall(r"<chunk id=\d+>(.*?)</chunk>", gold)
    return uuid, "".join(chunks).strip()


def dialog_from_trajectory(trajectory: dict) -> list[tuple[str, str, int, int]]:
    """Return (speaker, text, start_s, end_s) turns with per-call tool lines.

    Caller turns come from audio_script_gold rebuilds (complete intended
    sentences); agent fragments merge consecutive pieces; tool calls are one
    line each and never merge.
    """
    events: list[tuple[str, str, int, bool]] = []  # (speaker, text, ts, mergeable)
    elapsed = 0.0
    last_utterance = None
    for tick in trajectory.get("ticks") or []:
        ts = int(round(elapsed, 6))
        elapsed += tick["tick_duration_seconds"]
        for call in tick.get("agent_tool_calls") or []:
            name = call.get("name") or call.get("function", {}).get("name") or "tool"
            args = call.get("arguments") or {}
            try:
                arg_text = json.dumps(args, ensure_ascii=False)
            except TypeError:
                arg_text = str(args)
            events.append(("tool", f"{name}({arg_text})", ts, False))
        chunk = tick.get("user_chunk") or {}
        gold = chunk.get("audio_script_gold") or ""
        if gold:
            uuid, text = _gold_utterance(gold)
            if uuid and uuid != last_utterance:
                last_utterance = uuid
                if text:
                    events.append(("Caller", text, ts, False))
        else:
            raw = chunk.get("raw_data") or {}
            content = (chunk.get("content") or "").strip()
            if content and raw.get("user_event_kind") != "background":
                events.append(("Caller", content, ts, True))
        content = ((tick.get("agent_chunk") or {}).get("content") or "").strip()
        if content:
            events.append(("Agent", content, ts, True))

    turns: list[tuple[str, str, int, int]] = []
    for speaker, text, ts, mergeable in events:
        if not mergeable or not turns or turns[-1][0] != speaker:
            turns.append((speaker, text, ts, ts))
            continue
        previous = turns[-1][1]
        if text == previous or previous.endswith(text):
            turns[-1] = (speaker, previous, turns[-1][2], ts)
            continue
        merged = (previous + " " + text).replace("  ", " ").strip()
        turns[-1] = (speaker, merged, turns[-1][2], ts)
    return turns


def fmt_time(seconds: int) -> str:
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def task_cards(run_dir: pathlib.Path, rows_by_task: dict) -> list[dict]:
    results = json.loads((run_dir / "results.json").read_text())
    index = {entry["id"]: entry for entry in results.get("simulation_index", [])}
    tasks = {task["id"]: task for task in results.get("tasks", [])}
    audio_config = (results.get("info") or {}).get("audio_native_config") or {}
    cards = []
    for artifact_dir in sorted((run_dir / "artifacts").glob("task_*")):
        for trajectory_path in sorted(artifact_dir.glob("sim_*/trajectory.json")):
            sim_id = trajectory_path.parent.name.removeprefix("sim_")
            graded = run_dir / "simulations" / f"{sim_id}.json"
            trajectory = json.loads(
                (graded if graded.is_file() else trajectory_path).read_text()
            )
            task_id = trajectory.get("task_id") or ""
            entry = index.get(sim_id) or {}
            row = rows_by_task.get(task_id[:4], {})
            series = (trajectory.get("info") or {}).get("scenario_series") or {}
            rewards = trajectory.get("reward_info") or {}
            ticks = trajectory.get("ticks") or []
            stages = series.get("stages") or []
            references = (tasks.get(task_id, {}).get("evaluation_criteria") or {}).get(
                "communicate_info"
            ) or []
            cards.append(
                {
                    "four": task_id[:4],
                    "task_id": task_id,
                    "sim_id": sim_id,
                    "termination": entry.get("termination_reason")
                    or trajectory.get("termination_reason")
                    or "—",
                    "reward": entry.get("reward"),
                    "duration": round(entry.get("duration") or 0),
                    "category": row.get("category", ""),
                    "tool_calls": row.get(
                        "tool_calls",
                        sum(len(t.get("agent_tool_calls") or []) for t in ticks),
                    ),
                    "tool_errors": row.get(
                        "tool_errors",
                        sum(
                            bool(result.get("error"))
                            for t in ticks
                            for result in t.get("agent_tool_results") or []
                        ),
                    ),
                    "agent_speech_s": row.get("agent_speech_s", ""),
                    "user_speech_s": row.get("user_speech_s", ""),
                    "stage_started": row.get(
                        "stage_started",
                        sum(bool(s.get("started")) for s in stages) if stages else "—",
                    ),
                    "stops": row.get(
                        "stops",
                        sum(len(s.get("stops") or []) for s in stages)
                        if stages
                        else "—",
                    ),
                    "budget": audio_config.get("max_steps_seconds"),
                    "are_turns": (rewards.get("info") or {}).get("are_turns") or [],
                    "references": references,
                    "audio": (trajectory_path.parent / "audio" / "both.wav").exists(),
                    "turns": dialog_from_trajectory(trajectory),
                }
            )
    return cards


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=pathlib.Path)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output HTML path (default: <run>/review.html).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Only include these tasks (match task-id prefix, e.g. 0006).",
    )
    parser.add_argument(
        "--office-text-run", type=pathlib.Path, metavar="DIR",
        help="Compare a frozen office speech run (--run) with a Terra text run.",
    )
    args = parser.parse_args()
    if args.office_text_run:
        from office_run_html import build_comparison

        out = args.out or args.run / "office-comparison.html"
        count = build_comparison(args.run, args.office_text_run, out, args.tasks)
        print(f"wrote {out} ({count} paired tasks)")
        return 0
    out = args.out or args.run / "review.html"
    en_dir = (
        args.run if (args.run / "results.json").is_file() else args.run / "en-gaia2"
    )
    audio_prefix = html.escape(os.path.relpath(en_dir, out.parent).replace(os.sep, "/"))
    rows_by_task = {}
    per_task_csv = en_dir / "per_task.csv"
    if per_task_csv.exists():
        for row in csv.DictReader(per_task_csv.read_text().splitlines()):
            rows_by_task[row["task"][:4]] = row

    cards = task_cards(en_dir, rows_by_task)
    if args.tasks:
        wanted = set(args.tasks)
        cards = [c for c in cards if c["four"] in wanted or c["task_id"] in wanted]
    if not cards:
        parser.error("No matching voice trajectories found")
    run_name = html.escape(args.run.resolve().name)
    cat_counts = Counter(c["category"] or "unclassified" for c in cards)
    filters = " ".join(
        f'<button class="fbtn" data-cat="{html.escape(cat)}">{html.escape(cat)} '
        f"({n})</button>"
        for cat, n in sorted(cat_counts.items(), key=lambda kv: -kv[1])
    )

    cards_html = []
    for index, card in enumerate(cards, 1):
        reward = card["reward"]
        reward_text = "—" if reward is None else f"{reward:.1f}"
        turns_html = "".join(
            f'<p class="turn {html.escape(speaker.lower())}">'
            f'<span class="time">[{fmt_time(start)}'
            + (f"–{fmt_time(end)}]" if end > start else "]")
            + f"</span> <b>{html.escape('工具' if speaker == 'tool' else speaker)}:</b> {html.escape(text)}</p>"
            for speaker, text, start, end in card["turns"]
        )
        audio_html = ""
        if card["audio"]:
            audio_html = (
                f'<audio controls preload="none" '
                f'src="{audio_prefix}/artifacts/task_{html.escape(card["task_id"])}/'
                f'sim_{card["sim_id"]}/audio/both.wav"></audio>'
            )
        grading = "".join(
            f"<li>{html.escape(str(turn.get('reason') or turn.get('passed')))}</li>"
            for turn in card["are_turns"]
        )
        references = "".join(
            f"<li>{html.escape(str(ref))}</li>" for ref in card["references"]
        )
        speech = " · ".join(
            f"{name} {html.escape(str(card[key]))}s"
            for key, name in [("agent_speech_s", "Agent"), ("user_speech_s", "Caller")]
            if card[key] != ""
        )
        cards_html.append(
            f"""
<div class="card" data-cat="{html.escape(card["category"] or "unclassified")}">
 <header>
  <span class="idx">{index}. {html.escape(card["four"])}</span>
  <span class="cat">{html.escape(card["category"] or "—")}</span>
  <span class="term">{html.escape(card["termination"])}</span>
  <span class="reward">Reward {reward_text}</span>
  <span class="dur">运行耗时 {card["duration"]}s · 会话配置上限 {card["budget"] if card["budget"] is not None else "—"}s</span>
 </header>
 <div class="meta">已开始阶段 {card["stage_started"]} · 阶段停止标记 {card["stops"]} ·
  工具调用 {card["tool_calls"]} 次（错误 {card["tool_errors"]} 次） {speech}</div>
 {f"<h3>ARE 判分记录</h3><ul>{grading}</ul>" if grading else ""}
 {f"<details><summary>题目参考反馈</summary><ol>{references}</ol></details>" if references else ""}
 {audio_html}
 <details><summary>对话与工具时间线（{len(card["turns"])} 条，Caller 显示 TTS 脚本）</summary>{turns_html}</details>
</div>"""
        )

    total = len(cards)
    passed = sum(
        1 for c in cards if isinstance(c["reward"], (int, float)) and c["reward"] >= 1
    )
    scored = [c["reward"] for c in cards if isinstance(c["reward"], (float, int))]
    mean = f"{sum(scored) / len(scored):.2f}" if scored else "—"
    page = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>{run_name} · 语音评测复盘</title>
<style>
 body{{font-family:-apple-system,'PingFang SC',sans-serif;margin:12px;background:#f5f6f8}}
 h1{{font-size:18px}} .fbtn{{margin:2px 4px 2px 0;padding:4px 8px;border:1px solid #ccc;
  border-radius:6px;background:#fff;cursor:pointer}}
 .fbtn.active{{background:#1a73e8;color:#fff;border-color:#1a73e8}}
 .card{{background:#fff;border:1px solid #e0e0e0;border-radius:8px;margin:8px 0;padding:8px 10px}}
 .card header{{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}}
 .idx{{font-weight:700}} .cat{{padding:1px 8px;border-radius:10px;background:#eee;font-size:12px}}
 .term{{font-size:12px;color:#666}} .reward{{font-weight:700}}
 .dur{{font-size:12px;color:#999}}
 .meta{{font-size:12px;color:#666;margin:4px 0}}
 audio{{width:100%;margin:4px 0}}
 details{{margin-top:4px}} summary{{cursor:pointer;color:#1a73e8;font-size:13px}}
 .turn{{margin:3px 0;font-size:13px;line-height:1.5}}
 .turn.agent{{color:#0b5394}} .turn.caller{{color:#b45f06}}
 .turn.tool{{color:#38761d;font-style:italic;font-size:12px}}
 .time{{color:#999;font-size:11px;font-family:monospace}}
</style></head><body>
<h1>{run_name} · {total} 次试验 · 通过 {passed} · 平均 Reward {mean} </h1>
<div>{filters}
 <button class="fbtn" data-cat="ALL">全部 ({total})</button>
</div>
{"".join(cards_html)}
<script>
const btns=[...document.querySelectorAll('.fbtn')],cards=[...document.querySelectorAll('.card')];
btns.forEach(b=>b.onclick=()=>{{btns.forEach(x=>x.classList.remove('active'));b.classList.add('active');
 const cat=b.dataset.cat;
 cards.forEach(c=>c.style.display=(cat==='ALL'||c.dataset.cat===cat)?'':'none');}});
</script>
</body></html>"""
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({total} cards)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
