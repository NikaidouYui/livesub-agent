---
name: ja-zh-live-subtitle-workflow
description: 为日语 live 或演唱会中日字幕项目建立前置工作流，项目默认位于工作区 live/livename/。用于根据目标 live 搜索资料并写 README，整理/验证 setlist 歌词到“歌词”目录，识别 ASR 源 SRT，并用低置信度标注方式预处理模板幻觉、水印、元数据幻觉 cue，进入后续人工校对前保留全部源时间轴。
---

# 日中 Live 字幕工作流

## 核心原则

- 全程用中文回复。
- 不覆盖旧技能或旧交付物；新流程验证通过前，不归档旧技能。
- 项目根目录默认是工作区下的 `live/<livename>/`。README、源 ASR、cleaned ASR/TSV、`歌词/`、`音频/`、`asr-analysis/` 和最终字幕都写在该目录内；不要在工作区根目录直接新建 live 项目产物。
- **临时脚本**：禁止工作区根 `tmp_*` / 一次性 `fill_*.py`；只许 `scratch/<task>/` 或 `<project>/asr-analysis/scratch/<task>/`（与仓库 `AGENTS.md` 路径约束一致）。
- 默认执行 `source-only` 工作流：只使用 README、官方/可信网络资料、源 ASR、cleaned ASR/TSV、`歌词/` 和本轮新生成产物。旧字幕、旧 audit、人工校对版、测试参考答案不能参与生成。
- 路径或目录名含 `old-agent`、`别读`、`勿读`、`do-not-read`、`reference-only`、`reference-fixed`、`human-reference`、`review-against-human`、`score-*-against-human`、`ground-truth`、`answer` 的材料视为污染源。除非用户明确要求“比较/审查/评分”，不得读取其内容；比较阶段也不得把它们回灌到生成阶段。
- 清洗 ASR 时禁止删除疑似幻觉 cue。必须保留 cue 编号、时间轴和原始文本，只标记为低置信度，因为这些位置可能承载漏识别的歌词、MC、喊话或现场声。
- 禁止调用机翻、在线翻译 API、浏览器翻译或翻译 CLI。歌词译文使用本地 LRC；MC 和喊话由 agent 按上下文手工翻译。
- 脚本只做资料盘点、格式检查、候选标注和验证；不能直接决定最终歌词替换、曲目边界或 MC 内容。
- audit 只能解释字幕，不能作为字幕正文或时间轴的事实来源反向渲染 SRT。

## 四段路由与事实来源

1. **前置建档 / 歌词准备**：使用本技能。支持用户直接给出**任意盘符 / NAS 源音视频路径**，自动在 `live/<livename>/` 建档（原视频原地只读，绝不拷贝）并补齐 `README.md` 与 `歌词/*.lrc`。
2. **默认全自动字幕主线（推荐）**：直接转 `$gemini-hybrid-live-asr`（原混音 Gemini Hybrid 混合底座 + L1/L2 复调直听 + 严格 `source-only` 语义精修与 100% MC 手工精翻 + 双门禁/CTC 独立审计），最终成品默认落盘 `live/<livename>/<livename>.ja-zh.ass`（中间缓存隔离在 `asr-analysis/gemini-hybrid/`）。
3. **隔离比较/评分**：仅在用户明确指定参考文件时进入。候选字幕与参考文件分别是比较对象，比较报告不能回灌 source-only 生成。
4. **人工播放审查/局部修复**：一旦用户开始修改、删除 cue 或反馈局部问题，转 `$live-subtitle-human-review`；当前磁盘 `live/<livename>/<livename>.ja-zh.ass`（或用户指定的 `.srt`）是唯一字幕事实来源，禁止整体重生成覆盖。

不得在同一动作中跨越路由边界。阶段切换时明确写出当前阶段、目标文件和 source of truth。

## 工作流

### 0. 输入隔离检查

在整理歌词或生成字幕前，先确定项目根目录，只做路径级判断：

- 若用户只给 live 名称，使用或创建 `live/<livename>/`。
- 若用户给任意外部盘/NAS 的源视频或音频路径（如 `D:\Concerts\...\concert.mkv` 或 `/media/live/.../concert.mkv`），**无需暂停询问迁移**：保持源媒体在原路径只读（严禁拷贝大文件），直接按演出名称在 `live/<livename>/` 创建或复用项目目录，并在 `README.md` 中记录该源媒体绝对路径。
- 若用户给的是工作区项目内的已有文件路径，从该文件所在目录向上定位包含 `README.md`、`歌词/` 或 `asr-analysis/` 的项目目录。
- 列出项目根目录文件，确认不会把产物写到工作区根目录。
- 标记污染源目录/文件，例如旧 agent 输出、人工答案、参考字幕、旧 audit。
- 本轮生成不得打开污染源文件，也不得用其 cue 数、时间轴、文本、coverage 或 audit 作为事实。
- 若用户明确要求比较污染源与交付结果，进入独立“比较/审查”任务：只输出审查报告，不修改交付字幕，除非用户另行要求修正。

### 1. 创建项目 README

对用户给出的目标 live 先做网络搜索，优先使用官方 release、商品页、Blu-ray/DVD 信息、场馆/日期公告，其次参考歌迷 setlist。

在 `live/<livename>/` 项目目录创建或更新 `README.md`，至少写入：

- 目标 live 名称、艺人、场次、日期、场地、发行信息。
- 来源链接和各来源可信度。
- 官方/候选 setlist；若来源表记冲突，标明采用哪个表记及原因。
- 本地源文件盘点：源 `.srt`、歌词目录、禁读/污染源目录是否存在。可记录污染源路径名，但不得读取内容。
- 下一步产物名称，如 `<source>.cleaned.srt` 和 `<source>.cleaned.tsv`。

### 2. 整理歌词到 `歌词/`

- 把当前项目所需 LRC/TXT 统一放入项目下的 `歌词/` 目录。
- 歌词文件按 setlist 编号命名，如 `01. 曲名.lrc`；保留 `00.` 的 opening/intro 资源。
- 验证歌词文件数量、编号连续性、曲名与 README setlist 是否一致。
- 检查每个 LRC 至少有可解析时间戳；优先使用同一时间戳下日文行 + `♪` 中文行的双语格式。
- 若 LRC 缺失或明显错配，先使用 `$download-live-lyrics` 或网络/本地音乐库补齐，再进入对齐。

### 3. 衔接默认新主线（或独立 ASR 清洗）

- **默认新主线（推荐，直接走 `$gemini-hybrid-live-asr`）**：完成 `README.md` 与 `歌词/` 后，直接将源视频/音频送入 `gemini_hybrid_asr.py` 跑底座 + `source-only` 语义精修与 MC 手工精翻 + `--audit-ass --ctc-audit` 双门禁审计，无需先提整场 FLAC 或运行独立清洗脚本，最终成品默认落盘 `live/<livename>/<livename>.ja-zh.ass`。
- **若需单独预处理已有源 `.srt`（低置信度水印标注）**：运行本技能内置清洗脚本：

```bash
python .agents/skills/ja-zh-live-subtitle-workflow/scripts/preprocess_asr_srt.py "source.srt"
```

默认输出：

- `source.cleaned.srt`
- `source.cleaned.tsv`

预处理规则：

- 输出 SRT cue 数必须等于输入 SRT cue 数。
- 保留源 cue 编号和时间轴。
- 对水印、订阅模板、制作人员元数据、通用 outro 句等疑似幻觉，只在 cue 正文前加 `[[LOW_CONFIDENCE_ASR: reason]]`，原始 ASR 文本紧随其后。
- TSV 中 `action=low_confidence` 的 cue 是后续人工校对高风险点，不是 dropped cue。
- `お疲れ様でした` 等短语只能标低置信度，不能删除；若和其他内容同 cue 出现，更要保留。

### 4. 进入默认精修交付，再按用户动作转人工审查

完成 `README.md` 与 `歌词/` 后，直接转 `$gemini-hybrid-live-asr` 完成转录、L1/L2 复调直听、语义精修、MC 手工精翻与双门禁审计。

只有用户已经播放、修改、删除字幕条目，或反馈具体 cue/time range 后，才转 `$live-subtitle-human-review`；此时当前磁盘字幕文件（`.ass` 或 `.srt`）成为唯一事实来源。进入人工审查前，可参考 `references/proofread-gates.md` 作为质量核对清单。

source-only 分析时以源 ASR、歌词路径和音频证据共同重建真实乐句边界，低置信度 cue 必须逐个复核：

- 若位于歌曲内部，先按前后强锚点和 LRC 路径判断是否是漏识别歌词。
- 若位于 MC 或观众互动区域，判断是否是误听口播/喊话。
- 只有确认是非节目水印/模板时，最终输出才能省略或标非节目；audit 仍要记录原因。
- 默认字幕行序为中文在上、日文/英文原文在下；若项目 README 或用户明确要求不同，必须在 README 和交付说明中写明。

## 验证

每个项目至少运行以下检查：

- 生成过程未读取污染源内容；若曾进入比较任务，交付生成与比较审查必须分开记录。
- README 中 setlist 与 `歌词/` 文件名一致。
- `preprocess_asr_srt.py` 输出的 `source_cues == output_cues`。
- `low_confidence` cue 在 SRT 和 TSV 中数量一致。
- 清洗 SRT 没有被重编号。
- 最终 SRT 的双语行序符合项目约定。
- 任何 cue 删除、合并、去重或重编号都必须有逐条清单；不能静默改变 cue 数。
- 最终多轨 ASS 交付前必须通过 `python ./gemini_hybrid_asr.py --audit-ass "live/<livename>/<livename>.ja-zh.ass" [--ctc-audit]` 校验（P0 = 0）。
