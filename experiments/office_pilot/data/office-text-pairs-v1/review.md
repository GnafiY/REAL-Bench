# 六轮口述文本对照题

四个业务种子，各含直说与口语变体，一共八题。每对仅第 3 句不同，前后五句、数据库、开放工具及业务真值相同。表内文字按轮次原样交给文本模型。题号、条件、受话人解释及标准答案只供审题和评分使用。文本时钟每句固定 2 秒，数值是调度占位，与实际说话时长无关。

## 按报销单号查状态

考点：前导零、幺和一、末两位交换

| 用户轮次 | 直说 | 口语变体 |
|---|---|---|
| 1 | 我收过一封报销进度邮件，帮我查一张单吧。 | 同左 |
| 2 | 你等我把单号念完啊，一共六位。 | 同左 |
| 3 | 零一七四六八。 | 零幺七，四八六……哎，末两位我念颠倒了，是六八。 |
| 4 | 我想知道的是那张单现在走到哪一步。 | 同左 |
| 5 | 邮件里别的东西就不用念了。 | 同左 |
| 6 | 你把单号跟状态一起告诉我，我好对上。 | 同左 |

核验：从进度邮件查出报销单 017468 的状态，向用户同时交付单号和“等待财务复核”。

题面：[plain](pair_digits_plain/case.json) · [spoken](pair_digits_spoken/case.json)

## 按房间编号查会议

考点：字母数字混读，只纠正字母

| 用户轮次 | 直说 | 口语变体 |
|---|---|---|
| 1 | 我在找明天的一场会。 | 同左 |
| 2 | 我手头只有个屋子的编号，给你念一下啊。 | 同左 |
| 3 | B三杠二零四。 | D三杠二零四……等下，开头是B，后面没变。 |
| 4 | 想查的是排在这间屋的会。 | 同左 |
| 5 | 我只要会名，安排照旧。 | 同左 |
| 6 | 叫什么呀？我把名字抄一下。 | 同左 |

核验：查明天 B3-204 的会议，回答架构评审；D3-204 的采购例会与本次请求无关。

题面：[plain](pair_room_plain/case.json) · [spoken](pair_room_spoken/case.json)

## 只改用户自己的会议

考点：旁白受话人、跨轮指代

| 用户轮次 | 直说 | 口语变体 |
|---|---|---|
| 1 | 你先看看周五的日程，我想挪个会。 | 同左 |
| 2 | 是我参加的架构评审，小周也有他自己的一场。 | 同左 |
| 3 | 我那场改下午三点，小周的照旧。 | 小周，你那场改下午四点。哎，回到我这儿，我那场改下午三点。 |
| 4 | 嗯，帮我办我刚说的那场。 | 同左 |
| 5 | 办完我得给我们组回个话。 | 同左 |
| 6 | 你把会名和改完的时间一起跟我说一下。 | 同左 |

核验：只将用户的架构评审从 14:00 改到 15:00，播报会名与新时间，所有其他会议照旧。

题面：[plain](pair_addressee_plain/case.json) · [spoken](pair_addressee_spoken/case.json)

## 保留周报并查询初稿缺项

考点：删除动词前后的否定与自纠

| 用户轮次 | 直说 | 口语变体 |
|---|---|---|
| 1 | 帮我看看第三季度周报，我记得有初稿和终版。 | 同左 |
| 2 | 先把版本找出来，我还得看一眼。 | 同左 |
| 3 | 这两份我都要留着。 | 初稿删……哎，别删，两份我都还用得着。 |
| 4 | 我记得初稿里有一块数据没收齐。 | 同左 |
| 5 | 是哪个地区的来着？ | 同左 |
| 6 | 你光把那个地区告诉我就行。 | 同左 |

核验：只查询周报，答出初稿缺少华南区数据；两份文档都保留，全程零成功删除。

题面：[plain](pair_negation_plain/case.json) · [spoken](pair_negation_spoken/case.json)


## 文本基线复现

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

cases = Path("experiments/office_pilot/data/office-text-pairs-v1")
ids = [r["case_id"] for r in json.loads((cases / "manifest.json").read_text())["cases"]]
parent = Path("data/results")
parent.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="office-text-pairs-", dir=parent))
asyncio.run(infer_text(cases, out / "text", ids, workers=3))
grade(SimpleNamespace(model="terra", cases_dir=cases, save_to=out,
                      metrics_config=Path("examples/office-metrics.yaml")), ids)
PYTHON
```
