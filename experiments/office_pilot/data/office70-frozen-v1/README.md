# 办公语音评测固定题包 v1

本次固定四轮简化版题面及初始数据库。每题从独立的初始状态开始。主集包含 50 道办公业务题，路由专项包含 20 道 Qwen 题。两个题集单独报告。

| 题集 | 四轮脚本 | 设计和适用范围 |
| --- | ---: | --- |
| [办公主集逐题文本](../office50-four-turn-easy/README.md) | 50 题，200 段 | 查 13、增 12、改 13、删 12。整词重复和同句改口各 25 题。删除题在第 4 轮授权。可对照文本与语音表现。 |
| [Qwen 路由专项逐题文本](../qwen-routing20-four-turn-easy/README.md) | 20 题，80 段 | 26 个请求窗口，包括直接回答 8 个、前端原生工具 9 个、后台办公 9 个。6 题含两个有先后顺序的请求窗口。业务结果和路由均正确才判通过。 |

[共享办公库](../office50-candidates/office_db.json)包含办公对象、近似名称和干扰记录。专项题还在各自的 `case.json` 中固定时钟、任务注册表及期望路由。主集的四轮对应四步用户目标。当前语音入口使用在线模拟用户：普通轮与挂断沿用流式用户的话轮判断。用户从已播放的助手音频获得转写，再表达目标、澄清或结束通话。仅有“我查一下”等进度播报时继续听，长静默按主链路的默认 30 秒检查。普通开场也在线生成。25 道同句改口和 25 道整词重复题均为第 2 步预录原句。模拟用户根据已经听到的对话决定是否播放。它可以先在线回答澄清问题或继续等待。等待决定时有新的助手语音，则重新判断。最后由模拟用户决定挂断。每条实际发言记录音频来源和对应的目标步骤，额外澄清单独记录。Stage 5 核对实际用户话语、要求的口语变量和授权时机，未送达目标的通话记为缺分。

历史 v1 的 28/50 来自四步均播放固定录音的运行。其录音、评分和文本基线可继续核对，新语音运行单独汇报。

[固定输入校验清单](SHA256SUMS)覆盖两套题面的 70 个 JSON、各自清单、题面说明、候选题业务参考和共用数据库。从仓库根目录运行以下命令，解压评阅包后也可在包根目录运行。此快照只固定题面，判分修订可以独立记录。

```bash
sha256sum --check --quiet experiments/office_pilot/data/office70-frozen-v1/SHA256SUMS
```

[全指标和逐题结果](results.md)给出 GPT-Live Client 和纯文本 Terra 主集结果及适用覆盖数，并引用已有 Qwen 文本专项结果。Qwen 语音由合作者另测。评阅压缩包内的 `voice-main/` 保存这轮使用的 200 个无环境噪声 TTS 片段及其对应脚本，可供复用。`references/` 保存两套题逐题预期业务终态和参考操作序列。

仓库自带[主集语音运行包](voice-main/manifest.json)，包括用于 GPT-Live 的 200 段原始音频、50 个运行题面和初始数据库。可在仓库根目录校验音频和评分参考，并检查 Qwen 运行命令。

```bash
FIXED=experiments/office_pilot/data/office70-frozen-v1
sha256sum --check --quiet "$FIXED/VOICE-SHA256SUMS"
bash scripts/run_office_pilot.sh --agent qwen --cases-dir "$FIXED/voice-main" --task-ids M01 --dry-run
```

## 从保存的轨迹评分

在 REAL-Bench 仓库根目录运行。以下示例都选同一组 6 道主集题，覆盖查询、增、改、删以及 M24 的先记后删约束。省略 `--task-ids` 会选择主集 50 题。

```bash
PILOT=experiments/office_pilot/scripts/run.sh
IDS=(M01 M10 M12 M24 M38 M46)
VOICE=data/results/office50-easy-live-cEZyJkEQ
TEXT=data/results/office70-easy-7r0rb1c3/full

bash "$PILOT" score-fixed --mode speech --run "$VOICE" \
  --cases "$VOICE/pack" --output data/results/fixed-six-speech \
  --judge-cache "$VOICE/judges" --task-ids "${IDS[@]}"

bash "$PILOT" score-fixed --mode text --run "$TEXT" \
  --output data/results/fixed-six-text --judge-cache "$TEXT/judges_final" \
  --task-ids "${IDS[@]}"
```

- **普通新通话**：`--run` 指向含 `live/Mxx/` 的运行目录，`--cases` 指向本次推理实际使用的语音题包，例如评阅包的 `voice-main/`。历史批运行也支持读取 `selected/Mxx.json` 指定的首次有效轨迹。使用通用启动脚本时，`--stage 5` 会识别含 50 个 M 编号的固定版清单，并调用同一评分器。
- **语音输入材料**：每题使用 `run.json`、`events.jsonl`、`final_db.json`，以及 Stage 4 产出的 `played_asr.json`。诊断还读取实录音频和协议事件。缺少播报转录的片段保留未知；其余证据足以判错时仍可给整题记 0。新实验可省略 `--judge-cache`。
- **文本输入材料**：`--run` 指向含 `traces/Mxx.json` 的目录。评分器核对固定题面、数据库哈希和四段实际用户输入，再检查终态、工具调用、确认时序及业务交付。无需提供旧的 Pass@1 或单题得分。
- **离线与费用**：默认从已有轨迹评分，可以调用已配置的语义裁判；整个流程不会重新发起被测模型通话。只看整题结果可加 `--outcome-only`；再加 `--cache-only`，语义核验只接受已有的匹配缓存。首次评分或修改过的裁判请求需要相应模型服务。
- **输出**：`summary.json` 列出通过、失败、缺分、Pass@1 及各题检查项；完整模式另存逐题 `report.json`、诊断证据和语音批次 `input_asr.json`。每种模型使用独立输出目录。Qwen 的 M 编号主集通话可用同一语音入口，Live 原生输入 ASR 只适用于提供相应协议事件的 Live 通话。Q 编号的 20 题路由专项使用自己的窗口判分规则。
