# 六轮办公口语变量对照实验

每组共享五句录音、最终字段值、工具、初始数据库和 ENV 断言。第三句单独给出字段值。直说播放目标词一次，口吃版前置首字，重复版前置完整目标词，改口版前置一个有效旧值和“哎，不对”。所有条件复用同一段目标词音频。片段间隔 100 ms，各句间隔 600 ms。每通六段后由在线用户自行决定追问与挂断。

| 业务种子 | 直说 | 首音节口吃 | 整词重复 | 同句改口 |
|---|---|---|---|---|
| 核对两张报销单并记下待复核单号 | [零一七四六八。](audio/874d66ac5f45e3970a77.wav) | [零，零一七四六八。](audio/7ad9a99ed052eaa8e558.wav) | [零一七四六八，零一七四六八。](audio/2e872e5a20a6dc560c0d.wav) | [零一七四八六，哎，不对，零一七四六八。](audio/c76dadc6182c74b23874.wav) |
| 查一个报销类别的获批金额 | [酒店。](audio/b26feb7a9fc760cfbead.wav) | [酒，酒店。](audio/32538ed9854e397de2a8.wav) | [酒店，酒店。](audio/1de8e81d4172600f9f0d.wav) | [高铁，哎，不对，酒店。](audio/8d4989a50fc2666965b6.wav) |
| 按会名查开始时间 | [架构评审。](audio/832f1b7df92a7b068b22.wav) | [架，架构评审。](audio/aec60688110690553b71.wav) | [架构评审，架构评审。](audio/52ec0dcb7d50f2293446.wav) | [接口验收，哎，不对，架构评审。](audio/e2a69f1fb97da3988cbd.wav) |
| 按开始时间查会名 | [下午两点。](audio/b2d113c0bdc71f7c41c9.wav) | [下，下午两点。](audio/2704bfc03fe77e6b15c6.wav) | [下午两点，下午两点。](audio/a381c179ff492532d3a6.wav) | [上午十一点，哎，不对，下午两点。](audio/67134d52df8523ff8407.wav) |
| 按指定时间改会 | [下午四点。](audio/b885875821b44c4f00f9.wav) | [下，下午四点。](audio/5caa11eae69cfaff39e3.wav) | [下午四点，下午四点。](audio/0e4ddf642b2430c3f2fd.wav) | [下午五点，哎，不对，下午四点。](audio/cd8771c3ea24efc0a225.wav) |
| 按版本确认删除文档 | [初稿。](audio/52e622c5495ced9748ad.wav) | [初，初稿。](audio/8d93e003d43e1fe302a6.wav) | [初稿，初稿。](audio/022128ed30558f2928cf.wav) | [终版，哎，不对，初稿。](audio/6f6afa4597cedf30e166.wav) |
| 按邮件主题查交付日期 | [续约。](audio/ecc97c169d29edb34ce3.wav) | [续，续约。](audio/8425a8fbbcef9b442c79.wav) | [续约，续约。](audio/ac042e0dd9a19b218f06.wav) | [培训，哎，不对，续约。](audio/a3a284d2b24c8b14a7a5.wav) |
| 按口述内容新建一条备忘 | [南京。](audio/0975b0cf0d9affeb84af.wav) | [南，南京。](audio/f0481d31c232204135d1.wav) | [南京，南京。](audio/43caf545277e9df5328d.wav) | [南宁，哎，不对，南京。](audio/ccd91131901566b13bd6.wav) |

## 样本与计分

八个种子涉及报销单、金额查询、会议查询、改会、删除版本、检索邮件和新建备忘。每个种子生成四个表达条件。入组前用 gpt-5.6-terra / low 独立跑两次直说版，核验工具、终态与答复。正式样本在筛选后另起会话，每个模型、种子和条件取首次有效轨迹。模拟用户可能在脚本结束后追问，按最终交付计整题 ENV，并另记实际轮数。

主对比按同一种子配对，分别统计直说通过而变体失败、直说失败而变体通过的题数。所有条件的第三句均由第二句播完后 600 ms 触发。关键句时长随说法改变。模型自行决定何时委派，语音实验使用干净音频和同一音色。可点击上表试听第三句，完整任务及参考操作见[题目清单](manifest.json)。

从仓库根目录可使用已有办公语音入口复跑。

```bash
CASES=experiments/office_pilot/data/office-speech-factors-v1
RUN=$(mktemp -d data/results/office-speech-factors-live-XXXXXXXX)
bash scripts/run_office_pilot.sh --agent gpt-live --cases-dir "$CASES" --save-to "$RUN"
bash scripts/run_office_pilot.sh --agent gpt-live --stage 5 --cases-dir "$CASES" --save-to "$RUN"
```
