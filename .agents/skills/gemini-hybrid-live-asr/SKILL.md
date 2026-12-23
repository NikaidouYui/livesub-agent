---
name: gemini-hybrid-live-asr
description: 使用 Gemini Transcribe 1 + 局部 GPU 兜底 + 日语读音字级预对齐流水线（gemini_hybrid_asr.py）高速生成高精度 live 源 ASR、单字级毫秒时间戳 (.words.json) 与双语预对齐底稿，并按仓库规范无缝衔接下游 LLM 语义精修与 MC 手工翻译。当用户希望用 Gemini Transcribe 1 替代整场本地 GPU Whisper 转录 live、需要单字级时间轴或快速产出高覆盖率预对齐底稿时调用。
---

# 目标（默认全自动主线）

本技能是本仓库 **Live 中日双语字幕的默认全自动主线**。当用户给出**任意盘符 / NAS / 本地视频或音频路径**要求生成字幕时，Agent 自动完成建档、下歌词、混合转录预对齐、严格 `source-only` 语义精修与硬门禁交付，无需用户手动提取 FLAC 或运行老脚本。

核心引擎为工作区根目录的 `gemini_hybrid_asr.py`（核心包 `gemini_live_asr/`），采用 **“5 分钟滑窗原混音 Gemini Transcribe 1 + 三级渐进自动盲区兜底 + 日语读音字级防漂移预对齐”** 流水线：
- **输入**：任意路径的源音/视频（**原地只读，严禁把大体积 MKV 拷贝到工作区目录**；强烈推荐原混音 MKV / FLAC，不要先用 `Kim_Vocal_2` 分离整场人声再喂给 Gemini）+ `live/<livename>/歌词/*.lrc`。
- **标准项目目录布局**：
  ```text
  live/<livename>/
  ├── <livename>.ja-zh.ass          ← 默认最终可播成品多轨双语字幕（底部主唱+顶部和声+MC暖色，精修并过门禁后落盘）
  ├── README.md                     ← 演出信息、Setlist 与源视频路径记录
  ├── 歌词/                          ← 按 Setlist 编号的双语 LRC
  └── asr-analysis/gemini-hybrid/   ← 轻量级中间缓存、证据与精修脚本（干净隔离）
      ├── <stem>.gemini-hybrid.words.json        # 全场合流单字级毫秒时间戳
      ├── <stem>.gemini-hybrid.asr.srt           # 去水印/去卡死幻觉混合源 ASR
      ├── <stem>.gemini-hybrid.prealigned.ja-zh.srt # 机械读音防漂移预对齐 SRT 底稿（非成品）
      ├── <stem>.gemini-hybrid.prealigned.ja-zh.ass # L1 括号和声拆轨 + L2 复调融合多轨 ASS 底稿
      ├── <stem>.gemini-hybrid.polyphony.tasks.json # L1 检出的高风险复调短段 + 192k 立体声 MP3 待审包
      ├── <stem>.gemini-hybrid.report.json       # 分片质检、兜底占比与告警报告
      └── polish_summary.md                      # 语义精修与硬门禁校验总结
  ```

---

# Agent 调用流程

## 1. 首次环境与逻辑硬检（本机通过一次后免重检，禁止静默降级）
- **免重检判定**：先查看工作区根目录的 `.env-check.json`（已 gitignore）。若文件存在且 `"all_ready": true`，**直接跳过本步**，无需每次新会话重复执行 `--check-env` / `--self-check`。
- **仅在首次运行、上次未通过、环境配置变更或运行报环境错误时**，在工作区根目录执行（Windows / macOS / Linux 通用）：
  ```bash
  python gemini_hybrid_asr.py --check-env
  python gemini_hybrid_asr.py --self-check
  ```
  `--check-env` 会统一检查 `base_ready`（`gemini_api_key_set` / `pykakasi_installed` / `ffmpeg_available` / `ffprobe_available`）与 `gpu_ctc_ready`（`local_gpu_venv_exists` / `local_gpu_torch_ok` / `local_gpu_torchaudio_ok`）并自动写入 `.env-check.json`；全部就绪（`all_ready=true`）后后续会话不再重检。
- **默认全功能启用**：二级局部人声分离兜底、三级局部 GPU Whisper 兜底、前置纯人声 CTC+RMS 精校与交付前 `--ctc-audit` **均默认启用，不得当作可选项静默跳过**；
- **缺失即提示**：若 `--check-env` 发现 `all_ready=false`（如 `local_gpu_venv_exists=false` 或缺少 `torchaudio`/GPU 配置），必须立即向用户说明缺失项、精度影响与配置指引（如设置 `LOCAL_GPU_PYTHON` 或创建 `audio_separator/.venv`），**仅在用户明确授权降级后**才可加 `--skip-*` 或省略 `--ctc-audit`。

## 2. 启动混合转录与预对齐流水线
- **标准默认（全功能开启：三级兜底 + 前置纯人声 CTC+RMS 精校，通杀乐队 Live 与户外 EDM/重混响 Live）**：
  ```bash
  python gemini_hybrid_asr.py "/path/to/concert.mkv" --lyrics-dir "live/<livename>/歌词" --work-dir "live/<livename>/asr-analysis/gemini-hybrid" --output-stem "<livename>" --workers 2
  ```
- **纯云端降级模式（仅在向用户提示环境不足并获用户明确同意后使用）**：
  ```bash
  python gemini_hybrid_asr.py "/path/to/concert.mkv" --workers 2 --skip-vocal-gemini --skip-local-fallback --skip-ctc-refine
  ```
- **多语种 / 大量英日混唱 Live**：开启原生英日无缝切换：
  ```bash
  # macOS / Linux (bash/zsh)
  python gemini_hybrid_asr.py "/path/to/concert.mkv" --language "" --workers 2
  # Windows PowerShell 5.1（务必单引号防空参数被吞）
  python gemini_hybrid_asr.py "D:\Concerts\concert.mkv" '--language=' --workers 2
  ```
- **多音轨 MKV 指定蓝光立体声轨**（例如指定 `0:a:2`）：
  ```bash
  python gemini_hybrid_asr.py "/path/to/concert.mkv" --audio-stream 0:a:2 --workers 2
  ```
- 调试或预演规划可加 `--dry-run`；指定自定义输出目录用 `--work-dir`；Paid Tier 可将 `--workers` 提升至 `4`。
- 长任务应放入后台异步执行，支持全链路断点缓存续跑（分片与局部兜底均已缓存，不重复消耗额度）。

## 3. 衔接下游精修与交付边界（硬性约束）

1. **`*.prealigned.ja-zh.ass/.srt` 不是最终成品**：
   - 机械预对齐底稿不含 MC/喊话中文翻译，且对 Live 现场删段、加唱、隐藏特典曲、复调和声与专名空耳仍需 LLM 语义层精修与 L2 本地直听。
   - **严禁调用任何在线机翻或外部翻译 API**；全部 MC、喊话、现场即兴与单语英文行必须由 Agent 结合 `README.md` 与上下文手工精翻。
   - **严格 `source-only` 隔离**：严禁读取 `reference-only`、`human-reference`、`ground-truth`、`old-agent` 等任何参考答案或人工校对文件。
2. **默认端到端交付路径（一条龙自动衔接，默认交付多轨 ASS）**：
   - 在严格 `source-only` 隔离下，自动派发或执行语义精修步骤，基于 `README.md`、`歌词/*.lrc`、`report.json`、`polyphony.tasks.json`、`words.json` 与 `prealigned.ja-zh.ass/.srt` 完成：
     1. **L2 本地音频直听复调**：直接用 `read_file` 听 `polyphony.tasks.json` 中切好的 192k 立体声短 MP3，准确拆分主唱 (`Main`) 与叠加和声 (`Harmony`)；
     2. 100% MC / 喊话 / 乐队介绍 / 独白 / 英文歌词 / 同文双语的手工精翻与高置信专名空耳纠偏；
     3. 逐一核查 `report.json` 中低锚定曲目、`unanchored_drift_warnings` 告警段、隐藏特典曲与现场删段/加唱编排，借助 `.words.json` 毫秒锚点精准修整；
     4. 合并孤立口语碎片、清除纯噪音/水印/作词作曲元数据；
     5. **统一双门禁 + GPU CTC 深度审计（强制放行标准，冲刺 98%+ 实际准确率）**：运行 `python .\gemini_hybrid_asr.py --audit-ass "live\<livename>\<livename>.ja-zh.ass" --ctc-audit --audit-cut-dir "live\<livename>\asr-analysis\gemini-hybrid\audit_review"`，必须同时满足：① 17 项格式硬门禁 0 违规；② 语义/节拍/宽基线 + `MMS_FA` 音素级 CTC 强制对齐独立裁判 **P0 阻断缺陷 = 0**（0 空白期孤儿词、0 词序倒置、0 局部偏移突变/宽基线稳态漂移、0 物理不可能压缩、0 实证曲头尾漏句、0 CTC 物理起唱偏差 ≥1.1s），并将全部 P1 风险块经 `read_file` 本地直听切出的 `<=18s` 192k 立体声 MP3 逐一核销；严禁未听辨硬编码猜测时间轴；
     6. 校验全部通过后，**默认将最终可播放多轨成品落盘至 `live/<livename>/<livename>.ja-zh.ass`**（1080p 蓝光标准 UTF-8 BOM；不再默认输出 `.srt`，仅用户明确要求时才另出 `.ja-zh.srt`），并在 `asr-analysis/gemini-hybrid/polish_summary.md` 记录精修与校验摘要。
   - 一旦用户开始人工播放核对并反馈局部修改，转 `$live-subtitle-human-review`，以 `live/<livename>/<livename>.ja-zh.ass`（或用户指定的字幕文件）为唯一真相源结合 `.words.json` 局部修复。
3. **隔离评测（仅用户明确提供人工基准时）**：
   ```powershell
   python -m gemini_live_asr.evaluator `
     --reference "<人工校对.ja-zh.srt>" `
     --candidate "新流程=<待测.srt>" `
     --out-json "<work-dir>\eval.json" `
     --out-md "<work-dir>\eval.md"
   ```
   评测报告须同时关注覆盖率、逐句字符召回、`Hit≥70%/90%` 以及精确时间轴分布（`|dt|≤0.5s / ≤1.0s / ≥1.5s / ≥2.5s`），且评测结果不得回灌 `source-only` 生成。

---

# 关键机制与工程约束

- **为什么不整场跑 `Kim_Vocal_2` 再喂 Gemini，但在盲区优先“局部人声分离 → 短窗 Gemini”**：整场 5 分钟大长片跑 `Kim_Vocal_2` 会引入长间奏相位伪影并导致倒退回环；但 A/B 实测表明，在 **90~150s 盲区短窗** 上先做局部 `Kim_Vocal_2` 人声分离再喂 `gemini-transcribe-1`，可实现 `zero=0, back=0` 且词数暴涨 4 倍，完全避免 Whisper `--language ja` 把英文歌词意译成日语！因此本流水线采用**三级渐进兜底**：`一级原混音 45s 上下文 Gemini → 二级局部 Kim_Vocal_2 分离人声 + 短窗(≤150s) Gemini 密度择优替换 → 三级仅对仍拒识的极少数极端硬骨头复用已分离人声直出 Faster-Whisper-XXL --asr-only`。
- **内置通用防漂移与防漏保护**：
  1. 自动检测并降级 Gemini 服务端脱锁产生的“等步长伪插值词段”；
  2. 硬拦截局部 Whisper 超长低字密卡死幻觉（`>10s` 且 `<20字` 或 `<1.0字/秒`）及常见模板/SNS 水印；英文按完整单词切分注入防止黏连；若输入本身已为预分离纯人声轨，二级兜底自动传 `--asr-only` 跳过二次人声分离；
  3. 严格顺序联动盲对齐 + 实唱锚点硬上界 + 防多米诺骨牌低置信过滤（下首高置信锚点不可被含长独白空档的长版 LRC 跨曲反超；单首极低真实锚定不推高下首下界）；
  4. 乐段保速插值 + 压缩空洞下限保护（绝不把 4 句以上压缩成 `0.2s` 闪现假插值）+ `-0.12s` 声学起音补偿；
  5. 4 维盲区自动判定（总覆盖率 + 真实锚定率 `matched_ratio` + 曲头/曲尾成片漏锚 + 内部大跨度/压缩告警区）+ 全片 `volumedetect` 有声零词空洞扫描（自动救回 LRC 之外的隐藏曲与跨曲联合吞声）；纯伴奏无人声段经人声分离若无有效 SRT 输出则自动缓存空占位安全跳过，不中断流水线；
  6. **L1+L2 复调与和声叠唱闭环**：L1 自动识别括号和声拆入顶部 `Harmony` 轨并原生导出 1080p 多轨 ASS，同时自动检测“LRC 挤压塌陷 + 周边未消费实唱词 / 曲尾复调加唱”高风险短段；L2 默认走 `--l2-mode local`（零额外 API 调用），自动切出 192kbps 立体声原混音 MP3 供 Agent 在精修阶段直接用 `read_file` 亲耳听辨双声部（纯终端无人值守批处理时可显式切 `--l2-mode api`）；
  7. **98%+ 准确率闭环（局部零词洞人声补扫 + 双门禁 + GPU CTC 强制对齐独立裁判 `auditor.py` + `forced_aligner.py`）**：二级局部 `Kim_Vocal_2` 分离人声 + 短窗 Gemini 自动覆盖单曲 `matched_ratio < 0.72` 以及曲内任意 `>=8s & >=2句` 的 `local_zero_hole`（如重摇滚桥段漏识别），从源头消灭插值瞎猜；交付前由 `gemini_hybrid_asr.py --audit-ass --ctc-audit` 用单调 DP 交叉核对 `words.json` / 官方 LRC 并以本地 GPU `MMS_FA` 做 ±50ms 物理对齐裁判，硬阻断空白期孤儿词、词序倒置、局部偏移跳变、宽基线稳态漂移、物理不可能压缩、实证曲头尾漏句与 CTC ≥1.1s 偏差，并为剩余 P1 区段一键切出 `<=18s` 立体声 MP3 供 Agent 本地直听核销。
- **目录洁净**：禁止在工作区根创建 `tmp_*`；未指定项目目录时临时实验统一落盘至 `scratch/`。
