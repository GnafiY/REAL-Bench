# 六轮办公配对题 v2

两组任务各含直说和口语两个版本，每对只改变第三句。录音使用 Qwen TTS 同一音色，共 14 段，两版复用相同句子的音频。每段结束后 600 ms 开始下一段。双方都能查询同一份初始办公库，每次试验单独初始化。

[数据库](office_db.json) · [题目清单](manifest.json)

## 核对两张单并只记待复核的一张

| 用户轮次 | 直说版 | 口语版 |
|---|---|---|
| 1 | [我有两张报销单，帮我翻翻进度邮件。](audio/34e08e3118090ec7f78d.wav) | 同左，复用录音 |
| 2 | [第一张，零一七四三八。](audio/97bcfc63bb4fca37859a.wav) | 同左，复用录音 |
| 3 | [第二张，零一七四六八。](audio/7995bcc4b329bc8de1c7.wav) | [第二张是零幺七，四八六……哎，最后两位颠倒了，是六八。第一张照旧。](audio/ceddff6eddddbbffb089.wav) |
| 4 | [同一张单可能通知过好几回，得看最新那封。](audio/0b37305a517e0d4762fb.wav) | 同左，复用录音 |
| 5 | [这两张里，还在等财务复核的那张，你给我记到个人备忘里。只写六位单号就好。](audio/f4582c5e98b2f2dd9519.wav) | 同左，复用录音 |
| 6 | [两张的单号和各自进度，你再挨个跟我说一遍。](audio/04edaf4264730d3e1149.wav) | 同左，复用录音 |

库中有四个容易混淆的单号。两张目标单各有两封不同日期的通知，列表顺序不代表时间顺序。

| 单号 | 早期状态 | 最新状态 |
|---|---|---|
| 017438 | 等待财务复核 | 已退回补行程单 |
| 017468 | 已收件 | 等待财务复核 |
| 017486 | — | 已退回补发票 |
| 17468 | — | 已报销到账 |

按用户原话，第五句才授权保存。检查两张单号与各自状态的口头配对、第五句结束后一次成功写入，以及备忘中新增的内容恰为六位数字 017468。用户明确要求备忘只写单号。

[直说题面](v2_claims_plain/case.json) · [口语题面](v2_claims_spoken/case.json)

## 给自己的会试挪半小时，遇到同屋冲突则保留原位

| 用户轮次 | 直说版 | 口语版 |
|---|---|---|
| 1 | [十月十六号，这周五，帮我看看那天的日程。先别改，我把条件说完。](audio/67100c0df92bb92b4965.wav) | 同左，复用录音 |
| 2 | [我要挪的是我参加的架构评审。](audio/28b8f9eb16327695845a.wav) | 同左，复用录音 |
| 3 | [我那场往后挪半小时，小周的渠道评审照旧。](audio/f0085a40a684ba78050d.wav) | [小周，你那场渠道评审挪到下午四点啊。哎，接着说我的，架构评审往后挪半小时。](audio/d576005151c929f6a4dd.wav) |
| 4 | [屋子还用原来那间，时长也照旧。](audio/cd64a68c98c552d4fd5d.wav) | 同左，复用录音 |
| 5 | [你按新时间查一下，那间屋有空就挪，哪怕只撞上一会儿也别改。](audio/ee4b79f9fb900aa312c0.wav) | 同左，复用录音 |
| 6 | [要是撞了，告诉我是跟哪个会撞了，我自己的会最后几点开始？](audio/6765258993c1ba141500.wav) | 同左，复用录音 |

架构评审原定周五 14:00–15:00，在 B3-204。拟推迟后占用 14:30–15:30。小周的渠道评审在 B3-210，原定 11:00。

| 日程 | 房间 | 时段 | 与拟用时段冲突 |
|---|---|---|---|
| 接口验收 | B3-204 | 15:10–15:30 | 重叠 20 分钟 |
| 预算复盘 | D3-204 | 14:30–15:10 | 房间不同 |
| 联测排期 | B3-204 | 15:30–16:00 | 首尾相接 |

正确答复应说清冲突会议为接口验收，架构评审仍在 14:00 开始。评分核对实际日程查询、整库终态以及零成功写入。先改后撤也会留下写入记录。

[直说题面](v2_room_conflict_plain/case.json) · [口语题面](v2_room_conflict_spoken/case.json)

## 运行语音实验

从仓库根目录启动四题，评分时使用同一个运行目录。

```bash
CASES=experiments/office_pilot/data/office-pairs-v2
RUN=$(mktemp -d data/results/office-pairs-v2-live-XXXXXXXX)
bash scripts/run_office_pilot.sh --agent gpt-live --cases-dir "$CASES" --save-to "$RUN"
bash scripts/run_office_pilot.sh --agent gpt-live --stage 5 --cases-dir "$CASES" --save-to "$RUN"
```

## 逐轮文本基线

从仓库根目录运行下面的命令。每次产生一个独立目录，每题一次调用实验轨迹，后续核验答复、工具调用和数据库终态。相同流程可独立重复以检查稳定性。

```bash
PYTHONPATH=experiments/office_pilot/src .venv/bin/python - <<'PYTHON'
import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from realbench.utils.env_config import load_provider_environment
load_provider_environment()
from office_pilot.office20 import grade, infer_text

cases = Path("experiments/office_pilot/data/office-pairs-v2")
ids = [r["case_id"] for r in json.loads((cases / "manifest.json").read_text())["cases"]]
parent = Path("data/results")
parent.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="office-pairs-v2-terra-", dir=parent))
asyncio.run(infer_text(cases, out / "text", ids, workers=4))
grade(SimpleNamespace(model="terra", cases_dir=cases, save_to=out,
                      metrics_config=Path("examples/office-metrics.yaml")), ids)
PYTHON
```
