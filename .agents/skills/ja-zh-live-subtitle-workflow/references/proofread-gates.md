# 交付阻断清单

本工作流默认以交付最终中日双语 SRT 为目标，进入校对与交付阶段时必须严格遵循本清单。

## 内容阻断

- 生成阶段读取了污染源正文：旧 agent 输出、人工校对答案、测试参考材料、旧 audit/coverage，或路径名含 `old-agent`、`别读`、`勿读`、`do-not-read`、`reference-only`、`ground-truth`、`answer` 的文件。
- 旧输出、旧 audit、参考字幕或人工答案被用作曲目边界、时间轴、正文、cue 数或覆盖率事实来源。
- 歌词 cue 没有当前曲目 LRC 行号，且未明确标为 MC、live ad-lib、audience call、instrumental、noise、unclear 或 non-program。
- 曲目边界只继承旧输出、旧 audit、脚本 segment 或文件编号，缺少源 SRT 连续强锚点。
- 低置信度 cue 未复核就被删除或忽略。
- 已证明歌曲范围内，低置信度 cue 位于前后 LRC 强锚点之间，却没有判断是否为漏识别歌词。
- 非模板 ASR 文本与输出歌词大面积发音/语义脱节，且未重新检查曲目边界。
- 同一句 LRC 连续填入多个相邻 cue，audit 未说明 true live repeat、call-and-response、split long phrase 或 audience chant。
- MC、间奏、水印、观众声被填入前后歌曲歌词。
- 字幕行序不符合项目约定。默认约定为中文在上、日文/英文原文在下；若不同，README 和交付说明必须明确写出。
- 正文中存在未翻译的源 ASR 兜底：中文行与日文/英文原文行相同、`source-asr-retained` 行进入 SRT、或可理解 MC 只保留原文。
- 超过 20 秒的歌词/MC cue 进入交付字幕，或超过 10 秒的长 cue 未说明是 split long phrase、观众合唱、器乐间隔还是需要拆分。
- `in-srt-provisional`、`playback-check-required`、低置信或 source-ASR 保留集中出现在同一曲/MC/medley block，导致人工需要重建整段。

## 审计阻断

audit 的 canonical schema 以 `build_auto_final_delivery.py` 当前输出为准：

```text
cue_id\tsource_row\ttime_range\tblock\tblock_type\ttrack\tcoverage_status\taction\tconfidence\tevidence\trisk\ttext_zh\ttext_original
```

旧字段如 `source_cue/output_cue/source_time/output_time/output_jp/output_cn/final_action` 只允许在一次性导入适配时映射到 canonical 字段；不得继续并行维护第二套 audit schema。

低置信度 ASR cue 即使最终不输出，也必须在 audit 写明：为什么是非节目内容，或为什么改判为歌词/MC；是否位于歌曲内部；是否可由前后 LRC 锚点反推到缺失歌词。

audit 只能解释当前字幕，不能反向渲染 SRT。若脚本从 audit 生成字幕正文或时间轴，必须阻断，除非该 audit 是本轮从当前目标 SRT 同步生成且有一致性校验。

## 终审阻断

- 未进行至少三轮审查：曲目/行号对齐、低置信度/疑难复核、可读性/格式终审。
- 未对每首歌做完整 LRC 路径检查。
- 未说明仍存疑的时间轴和任何映射兜底区间。
- 未列出内容质量指标：source-ASR 保留数、中文等于原文行数、>10s 和 >20s cue 数、每个 block 的 provisional/uncertain 数。
- 未做污染源隔离审查：交付说明或 state 必须说明生成阶段未读取污染源；若存在比较阶段，必须有独立报告且不参与生成。
- cue 删除、合并、去重、重编号没有逐条清单。
- 基于现有目标 SRT 增量处理时，未列出 cue 数变化、正文变化、行序变化或超过 250ms 的时间轴变化。
- 连续区间相对当前目标 SRT 偏移超过 1 秒且未说明理由或未进入风险清单。
- Reviewer 或参考评分低于 85 时不得称为高质量候选；低于 75 时不得称为 auto-final 完成，必须降级为失败候选并输出修正计划。
