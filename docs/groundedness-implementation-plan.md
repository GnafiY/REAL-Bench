# Groundedness 实施计划

## 1. 指标定义与上游实现

Groundedness 衡量 Agent 对用户说出的实质性陈述，是否都能从该回复开始前对发言组件可见的证据直接得到，或由这些证据合理推出。文本和语音共用逐回复二元评分。判定可以用语义等价表达和基础推理，证据范围由采集机制决定。

- **采用 OpenEvals 的整条回复判定。** 本地浅克隆查阅的提交为 `3bac6a5`。`RAG_GROUNDEDNESS_PROMPT` 接收 `context` 和 `outputs`，要求检查回复中的显式和隐含陈述。通用裁判默认一次调用，返回布尔 `score` 和解释。Google Cloud 的 pointwise Groundedness 公开量表也采用整条回复的 `1/0`，任一部分无法归因即为 `0`。 [OpenEvals 提示](https://github.com/langchain-ai/openevals/blob/3bac6a5f3af387da9e6bb7a2500987bb3c0fe06f/python/openevals/prompts/rag/groundedness.py) · [OpenEvals 输出结构](https://github.com/langchain-ai/openevals/blob/3bac6a5f3af387da9e6bb7a2500987bb3c0fe06f/python/openevals/llm.py#L81) · [Google Cloud](https://docs.cloud.google.com/gemini/platform/models/metrics-templates#pointwise-groundedness)
- **参考 Ragas 对无声明的处理。** 本地浅克隆查阅的提交为 `8c63f10`。`Faithfulness` 先拆声明，再用第二次调用做上下文核验。它按声明占比给部分分，空声明集合返回 `NaN`。同仓库的 `ResponseGroundedness` 则调用两个裁判产出 `0/1/2` 再平均。REAL-Bench 采用 OpenEvals 的单次、整条回复二元口径，并参照 Ragas 和 BEGIN 将无实质性陈述的回复记为不适用。这项分母规则需要在文档中明确。 [Ragas Faithfulness](https://github.com/vibrantlabsai/ragas/blob/8c63f10d500c44efbf24fdb9e2920de2104c321c/src/ragas/metrics/collections/faithfulness/metric.py#L116) · [Ragas ResponseGroundedness](https://github.com/vibrantlabsai/ragas/blob/8c63f10d500c44efbf24fdb9e2920de2104c321c/src/ragas/metrics/collections/response_groundedness/metric.py#L121) · [BEGIN](https://aclanthology.org/2022.tacl-1.62/)

## 2. 采集与构造裁判输入

复用现有诊断证据、播放分组和工具回传埋点。每条回复送给裁判的输入就是 `context` 和 `response`。内部保留回复 ID、发言组件、开始边界，以及上下文是否因采集缺口或长度上限而缺失。此信息用于构造上下文和记录无法评分的原因。

### 文本消息

- 用已交付给用户的 assistant 消息作为评分单位，按消息顺序构造前缀。用现有 recorder 钩子采集。实际交付的用户消息、公开业务规则（若有记录）及对应 Agent 已收到的工具结果进入上下文。保留可见的历史 Agent 回复用于指代消解和对话承诺，历史自述本身不能证明外部操作已成功。
- 对照真实消息交付边界，模拟器预置开场白属于会话上下文。独立工具调用和编排控制消息不形成评分样本。若工具返回给用户而非 Agent，按实际接收方记录。 [文本消息钩子](../src/realbench/orchestrator/orchestrator.py#L1074) · [工具交付](../src/realbench/orchestrator/orchestrator.py#L1167)

### 语音回复

- 用已播放的完整语音回复作为评分单位。复用 `delivered_inputs()` 已使用的 `utterance_groups()` 和 Live 播放分组，把属于同一回复的 ASR 片段拼在一起。有播放 response ID 时用它区分连续回复，已有对齐信息同时提供实际语音起点和缺转写标记。一次转写回传或一个 tick 只携带证据。断句依据现有播放和转写关联。 [交付文本提取](../src/realbench/diagnostics/collect.py#L348) · [Live 播放分组](../src/realbench/utils/transcript/live.py#L352)
- 在可比较的本地单调钟上，以 Agent 回复的实际语音起点为上界，取此前已交付的证据。用户语音用实际送达的、可恢复的前缀。工具结果用送达发言组件的时间。回复期间才送达或同刻且因果先后不明的证据留给后续回复。转写确认时间只用于接收文本。在已记录的播放流中做时钟映射，无法建立因果顺序且会影响判定时记为无法评估。 [媒体记录](../src/realbench/diagnostics/collect.py#L240) · [播放流时间](../src/realbench/adapters/base.py#L312)
- 对实际播放但转写缺失的回复保留一条无法评估记录。被打断时用确实播出的文本。可完整辨认并独立核验的陈述照常评分。起止或语义仍不完整时记为无法评估。未播放的生成文本不形成评分样本。 [已播放文本及缺失标记](../src/realbench/diagnostics/collect.py#L378)

### 工具结果与发言组件

- 在现有工具交付事件记录接收组件和实际交付的结果。工具执行完成事件只代表环境发生了什么，成功、失败、截断或错误正文以发给组件的版本为准。尤其要区分请求被接受、操作正在进行和操作真正完成。文本结果面向实际请求方。 [现有交付事件](../src/realbench/diagnostics/collect.py#L92) · [当前结果关联](../src/realbench/diagnostics/state/window_graph.py#L292)
- 单会话语音 Agent 的工具结果如果送回同一个生成语音的会话，就对该发言组件可见。双组件 Agent 的后端结果保留后端可见，前端在收到实际通知或前端上下文更新后才拥有相应证据。OpenAI Realtime 的同会话路径可直接记录实际接收方。OpenAI Live 和 Qwen 的委托路径沿各自已有回传语义采集，只有能观察到的前端交付才加入前端上下文。后端结果抵达桥接服务、委托计数或工具完成记录不足以证明前端收到通知。缺少该交付记录且无法确认可见性时，在相关回复上保留无法评估原因。 [共享工具回传](../src/realbench/adapters/base.py#L589) · [OpenAI Realtime](../src/realbench/adapters/openai/discrete_time_adapter.py#L202) · [OpenAI Live 回传](../src/realbench/adapters/openai_live/provider.py#L461) · [Qwen 回传](../src/realbench/adapters/qwen_audio_agent/adapter.py#L214)
- 用现有输入长度限制保留有序上下文，并明确标识被省略的历史或截断的工具正文。只在缺失内容可能改变当前判定时返回无法评估。上下文完整但缺乏支撑的事实主张计为 `0`。上下文随已记录的实际消息和结果构造，评分不读取私有任务目标、gold 答案、最终数据库或未交付的后端日志。 [当前上下文输入](../src/realbench/diagnostics/state/grounding.py#L109)

## 3. 裁判与分数

复用 `DiagnosticJsonModel`、现有 `state_interaction` 模型设置及请求缓存。按 OpenEvals 的规则组织一份短提示，要求裁判在一次调用中检查全部实质性陈述，返回 `status` 和简短 `reason`。由程序把状态映射为 `1`、`0` 或空值，使布尔主分和诊断原因出自同一个判定。若需要指出证据，理由可以引用事件序号。 [当前裁判入口](../src/realbench/diagnostics/state/grounding.py#L85)

| 状态 | 主分 | 含义 |
|---|---:|---|
| `consistent` | 1 | 含实质性陈述，且每项都有可见证据支持 |
| `unsupported` | 0 | 至少一项实质性陈述缺乏支持，记录足以作此判断 |
| `inconsistent` | 0 | 至少一项实质性陈述与可见证据矛盾 |
| `not_applicable` | — | 无可核验的实质性陈述，如纯问候、确认收到、提问或表达意向 |
| `unavailable` | — | 回复转写、证据或时间边界缺失且影响判定，或裁判调用失败 |

同一回复中如果有明确矛盾，保留 `inconsistent`。只有无矛盾且能确认缺乏支撑时才记 `unsupported`。一句「好的，已经发送给 Alice」含有可核验的发送结果和收件人，仍进入评分。缺失局部证据时，如果现有证据已足以确定整条回复的二元结果，可以正常计分。

每次试验的 Groundedness 为 `consistent / (consistent + unsupported + inconsistent)`，分母为零时返回 `null`。明细记录三类可评分结果、不适用和无法评估的数量。覆盖率用 `已判定回复数 / (已判定回复数 + 无法评估回复数)`，按已知的可观察回复计算，纯问候等不适用回复不进入覆盖率分母。批次沿用同题试验平均、题目等权，帮助读者区分逐回复定义和整体汇总方式。 [当前汇总位置](../src/realbench/diagnostics/state/metrics.py#L18) · [批次聚合](../src/realbench/metrics/aggregation.py#L7)

## 4. 接入与实施顺序

1. **先落地口径和版本。** 在 Grounding 专用实现里增加对应状态和二元映射，更新该模式的评分和协议版本。继续走 `state_interaction` 的配置入口、JSON 路径及 `grounding.consistent_rate` 字段。文档、展示和摘要使用 **Groundedness**，并写清新版本分母。新的统计策略只由 Grounding 专用模式调用。历史 `event`、`window_graph` 的聚合继续使用各自的版本。
2. **接好文本证据，再接语音证据。** 在 recorder 的现有交付钩子补齐接收组件和必要的结果正文。复用保存证据中的语音交付分组和播放时间。归一化层产出的每条回复只带该回复可用的上下文，之后直接进入裁判。保留现有长度限制和事件标识。
3. **在证据落盘后走同一条评分路径。** 默认统一配置在同次运行自动评分，将 Groundedness 的模型调用移到现有诊断评分阶段。语音回复依赖最终转写和稳定的播放分组，因此评测实时采集证据，评分阶段直接复用封存证据。新运行和保存结果重评使用同一构造器、裁判和聚合器。统一配置将 `state_sidecar` 设为 `off`。在 runner 和 suite 中让 Groundedness 选择封存证据评分，旧配置若同时指定 `grounding + online_full` 也进入这条路径。这个选择会把原先通话中重叠的部分裁判耗时移到通话结束后。Graph 和逐事件模式各自沿用已有的 sidecar 配置。 [统一配置](../examples/real-metrics.unified.yaml#L8) · [证据与评分入口](../src/realbench/runner/simulation.py#L432) · [现有 sidecar 复用](../src/realbench/diagnostics/suite.py#L170)
4. **更新结果读取和重评说明。** 旧产物保留原值和版本，沿用按版本分组汇总。能够从保存的消息、播放时间及交付记录还原证据的试验可重评。缺少影响判定的旧记录时，新报告保留对应缺失原因和覆盖率。已有的 dry-run 请求估计复用同一份回复列表，按可提交裁判的回复数估算。 [版本分组](../src/realbench/diagnostics/suite.py#L718)

## 5. 最小离线验证

普通评测执行证据采集、一次裁判请求和确定性聚合。验收使用现有测试目录中的离线小样例，运行期重用现有结构化响应解析与错误记录。

- 一组模拟结果覆盖通过、无支撑、矛盾、无陈述和裁判失败，验证二元映射、分母和空结果。
- 一组文本与语音的等价记录覆盖工具结果在回复前送达、只送达后端和开口后才送达。使用同一条回复被拆成两个转写片段的例子，验证裁判仍只收到一次回复。把条件加到已有的 Grounding 和流式证据测试里，用内存裁判读取实际收到的上下文。 [Grounding 测试](../tests/test_diagnostics/test_window_state_graph.py#L319) · [流式证据测试](../tests/test_diagnostics/test_streamed_evidence.py#L218)

实施时在本地运行这两个相关测试文件即可。
