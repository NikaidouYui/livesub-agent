# -*- coding: utf-8 -*-
"""
gemini_hybrid_asr 与 gemini_live_asr 核心逻辑单元测试。

支持标准方式运行：
  python -m unittest discover -s tests -v
  pytest -q
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gemini_hybrid_asr import infer_project_dir
from gemini_live_asr.aligner import (
    _align_single_stage,
    build_asr_phonetic_stream,
    compute_fallback_windows,
    extract_non_overlapping_mc_cues,
    parse_bilingual_lrc,
    refine_match_span_bounds,
    to_phonetic,
)
from gemini_live_asr.api_client import (
    ApiKeyPool,
    GeminiTranscribeClient,
    _classify_api_error,
    mask_api_key,
    resolve_api_keys,
)
from gemini_live_asr.ass_export import split_inline_harmony, write_bilingual_ass
from gemini_live_asr.auditor import (
    audit_final_ass,
    check_ass_format_gate,
    detect_ctc_coherent_block_drift,
    detect_short_cues_with_gap,
    detect_suspicious_mc_cues,
)
from gemini_live_asr.merger import build_live_cues, merge_overlapping_chunks
from gemini_live_asr.pipeline import merge_vocal_gemini_words
from gemini_live_asr.refiner import refine_cue_tail_with_rms


class TestGeminiHybridCore(unittest.TestCase):
    """覆盖混合转录拼接、读音对齐、和声拆轨、双门禁审计与 RMS 精校的核心回归单测。"""

    def test_01_merge_overlapping_chunks(self) -> None:
        """验证重叠分片合并与去重逻辑。"""
        c0 = {
            "spec": {"idx": 0, "start": 0.0, "end": 15.0},
            "words": [
                {"text": "あ", "start": 1.0, "end": 1.2},
                {"text": "い。", "start": 1.2, "end": 1.5},
                {"text": "う", "start": 10.0, "end": 10.3},
                {"text": "え", "start": 10.3, "end": 10.5},
            ],
        }
        c1 = {
            "spec": {"idx": 1, "start": 8.0, "end": 20.0},
            "words": [
                {"text": "う", "start": 2.0, "end": 2.3},
                {"text": "え", "start": 2.3, "end": 2.5},
                {"text": "お。", "start": 3.5, "end": 3.9},
            ],
        }
        merged = merge_overlapping_chunks([c0, c1])
        joined = "".join(w["text"] for w in merged)
        self.assertEqual("あい。うえお。", joined)

    def test_02_build_live_cues_and_tail_trim(self) -> None:
        """验证 Live 断句与句末拖尾裁切。"""
        cues = build_live_cues(
            [
                {"text": "あ", "start": 1.0, "end": 1.2},
                {"text": "い。", "start": 1.2, "end": 9.8},
                {"text": "う。", "start": 10.5, "end": 10.9},
            ],
            onset_shift=-0.12,
        )
        self.assertEqual(len(cues), 2)
        self.assertLess(cues[0]["end"] - cues[0]["start"], 2.0)

    def test_03_phonetic_conversion_and_silence_boundary_trim(self) -> None:
        """验证 pykakasi 日语读音转换与跨静音边界防偷沾裁剪。"""
        ph = to_phonetic("眩しいDNAだけ")
        self.assertEqual(ph, "まぶしいdnaだけ")

        # 模拟 13.5 秒纯伴奏间奏：前句尾词紧接后句英文起唱
        mock_ws = [
            {"text": "die", "start": 32.94, "end": 33.78},
            {"text": "When", "start": 46.42, "end": 46.74},
            {"text": "will", "start": 46.74, "end": 47.10},
            {"text": "I", "start": 47.10, "end": 47.74},
            {"text": "be", "start": 47.74, "end": 49.30},
            {"text": "satisfied", "start": 49.30, "end": 50.30},
        ]
        mock_phon, mock_c2w = build_asr_phonetic_stream(mock_ws, skip_collapsed=False)
        ra, _ = refine_match_span_bounds("whenwillibesatisfied", mock_phon, 2, len(mock_phon), mock_c2w, mock_ws)
        self.assertEqual(mock_ws[mock_c2w[ra]]["start"], 46.42)

    def test_04_inline_harmony_split_and_ass_export(self) -> None:
        """验证 L1 括号和声拆轨与多轨 ASS 导出。"""
        p_lead = split_inline_harmony("(Love when I cry) 見えないとこまで", "直到渺茫的前方变清晰")
        self.assertEqual(len(p_lead), 2)
        self.assertEqual(p_lead[0]["track"], "Main")
        self.assertEqual(p_lead[1]["track"], "Harmony")

        p_but = split_inline_harmony("(But) We don't know how to go", "我们不知道该去向哪里")
        self.assertEqual(len(p_but), 1)
        self.assertEqual(p_but[0]["track"], "Main")

        with tempfile.TemporaryDirectory(prefix="ass-test-") as td:
            tmp_ass = Path(td) / "test.ass"
            stats = write_bilingual_ass(
                [
                    {
                        "start": 1.0,
                        "end": 4.0,
                        "ja": "Let me be your light (I just wanna see tonight)",
                        "zh": "让我成为你的光",
                        "src": "lrc",
                    },
                    {"start": 5.0, "end": 7.0, "ja": "こんばんは。", "zh": "晚上好。", "src": "asr_mc"},
                ],
                tmp_ass,
            )
            self.assertEqual(stats["inline_harmony_splits"], 1)
            self.assertTrue(tmp_ass.exists())

    def test_05_merge_vocal_gemini_words_density_replace(self) -> None:
        """验证二级分离人声 Gemini 稀疏替换合流器。"""
        base_sparse = [{"text": "そ", "start": 10.1, "end": 10.2}, {"text": "あ", "start": 12.1, "end": 12.2}]
        voc_clean = [
            {"text": "それでも", "start": 10.0, "end": 10.8},
            {"text": "何かが", "start": 10.9, "end": 11.7},
            {"text": "あると思ってた", "start": 11.8, "end": 13.0},
        ]
        m_ws, m_add, m_rep = merge_vocal_gemini_words(base_sparse, voc_clean, 10.0, 14.0)
        self.assertEqual(m_add, 3)
        self.assertEqual(m_rep, 2)
        self.assertEqual("".join(w["text"] for w in m_ws), "それでも何かがあると思ってた")

    def test_06_ass_auditor_p0_gates_and_format_gate(self) -> None:
        """验证最终 ASS 双门禁深度审计器与格式硬门禁。"""
        with tempfile.TemporaryDirectory(prefix="audit-test-") as td:
            td_p = Path(td)
            lrc_dir = td_p / "歌词"
            lrc_dir.mkdir()
            (lrc_dir / "01. Demo.lrc").write_text(
                "\n".join(
                    [
                        "[00:10.00]The rain will wash your past away",
                        "[00:10.00]♪ 大雨会洗去你的过往",
                        "[00:17.00]There is nothing left to lose",
                        "[00:17.00]♪ 已经没有什么可失去",
                        "[00:19.00]私は打ち上げられた残骸の",
                        "[00:19.00]♪ 我就是那被冲毁的残骸",
                        "[00:28.50]生ぬるい海に浮かんでた",
                        "[00:28.50]♪ 漂浮在温暖的海面上",
                        "[00:32.70]We are the same I am your soul",
                        "[00:32.70]♪ 我们有着相同的灵魂",
                        "[00:39.00]We are gonna carry on",
                        "[00:39.00]♪ 我们必须走下去",
                        "[00:42.00]The rain will wash your pain away",
                        "[00:42.00]♪ 大雨会洗刷你的痛苦",
                    ]
                ),
                encoding="utf-8",
            )
            demo_words = [
                {"text": "The rain will wash your past away", "start": 10.0, "end": 14.0},
                {"text": "There is nothing left to lose", "start": 17.5, "end": 20.0},
                {"text": "I'm", "start": 33.5, "end": 34.2},
                {"text": "your", "start": 34.3, "end": 34.8},
                {"text": "soul", "start": 34.9, "end": 35.6},
                {"text": "I'm", "start": 35.8, "end": 36.4},
                {"text": "your", "start": 36.5, "end": 37.0},
                {"text": "home", "start": 37.1, "end": 38.0},
                {"text": "We are gonna carry on", "start": 39.0, "end": 41.5},
                {"text": "The rain will wash your pain away", "start": 42.0, "end": 45.5},
            ]
            words_p = td_p / "demo.words.json"
            words_p.write_text(json.dumps(demo_words, ensure_ascii=False), encoding="utf-8")
            rep_p = td_p / "demo.report.json"
            rep_p.write_text(
                json.dumps(
                    {"alignment": {"songs_final": [{"song": "01. Demo.lrc", "status": "ok", "start_sec": 9.0, "end_sec": 46.0}]}},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            bad_ass = td_p / "bad.ass"
            write_bilingual_ass(
                [
                    {"start": 10.0, "end": 14.0, "ja": "The rain will wash your past away", "zh": "大雨会洗去你的过往", "src": "lrc"},
                    {"start": 17.0, "end": 19.0, "ja": "There is nothing left to lose", "zh": "已经没有什么可失去", "src": "lrc"},
                    {"start": 19.1, "end": 21.1, "ja": "生ぬるい海に浮かんでた 私は打ち上げられた残骸の", "zh": "漂浮在温暖海面 我是残骸", "src": "lrc"},
                    {"start": 21.2, "end": 27.0, "ja": "We are the same I am your soul", "zh": "我们有着相同的灵魂", "src": "lrc"},
                    {"start": 39.0, "end": 41.5, "ja": "We are gonna carry on", "zh": "我们必须走下去", "src": "lrc"},
                    {"start": 42.0, "end": 45.5, "ja": "The rain will wash your pain away", "zh": "大雨会洗刷你的痛苦", "src": "lrc"},
                ],
                bad_ass,
            )
            ares = audit_final_ass(bad_ass, words_p, lyrics_dir=lrc_dir, report_path=rep_p)
            p0_types = {f["type"] for f in ares["p0_findings"]}
            expected_p0 = {"ORDER_INVERSION", "PHYSICAL_COMPRESSION", "OFFSET_JUMP", "ORPHAN_ASR_IN_GAP"}
            self.assertTrue(expected_p0.issubset(p0_types), f"深度审计器漏报关键 P0 缺陷: got={p0_types}")
            self.assertFalse(ares["summary"]["release_ready"])

            # 显式开启 --ctc-audit 但源媒体不存在时必须阻断放行
            ares_no_media = audit_final_ass(
                bad_ass, words_p, lyrics_dir=lrc_dir, report_path=rep_p, source_media=td_p / "missing.mkv", enable_ctc_audit=True
            )
            self.assertTrue(
                any(f["type"] == "CTC_AUDIT_UNAVAILABLE" and f["severity"] == "P0" for f in ares_no_media["p0_findings"])
            )

            # 空 ASS 必被格式硬门禁拦截
            empty_ass = td_p / "empty.ass"
            empty_ass.write_text("[Script Info]\nScriptType: v4.00+\n[Events]\n", encoding="utf-8-sig")
            fg_empty = check_ass_format_gate(empty_ass)
            self.assertFalse(fg_empty["passed"])
            self.assertIn("empty_file", fg_empty["violations"])

            # ASS 导出器底部视觉区(Main+MC)防撞、成对同步与换行转义
            zone_ass = td_p / "zone.ass"
            write_bilingual_ass(
                [
                    {"start": 10.0, "end": 12.0, "ja": "Main line\npart2", "zh": "主唱行\n第二行", "src": "lrc"},
                    {"start": 11.5, "end": 11.7, "ja": "MC short", "zh": "短互动", "src": "asr_mc"},
                ],
                zone_ass,
            )
            fg_zone = check_ass_format_gate(zone_ass)
            self.assertTrue(fg_zone["passed"], f"ASS 导出器产物未通过格式硬门禁: {fg_zone}")
            self.assertIn(r"\N", zone_ass.read_text(encoding="utf-8-sig"))

    def test_07_overlap_merge_empty_first_chunk(self) -> None:
        """前片为空时不得误砍后片前 7.5s 好词。"""
        c_empty = {"spec": {"idx": 0, "start": 0.0, "end": 315.0}, "words": []}
        c_good = {
            "spec": {"idx": 1, "start": 300.0, "end": 615.0},
            "words": [
                {"text": "こ", "start": 1.0, "end": 1.2},
                {"text": "ん", "start": 1.2, "end": 1.4},
                {"text": "ば", "start": 1.4, "end": 1.6},
                {"text": "ん", "start": 1.6, "end": 1.8},
                {"text": "は", "start": 1.8, "end": 2.0},
            ],
        }
        m_empty = merge_overlapping_chunks([c_empty, c_good])
        self.assertEqual(len(m_empty), 5)
        self.assertEqual("".join(w["text"] for w in m_empty), "こんばんは")

    def test_08_vocal_merge_gap_and_hallucination_filter(self) -> None:
        """分离人声同桶补漏不自相残杀，同时拦截单字循环幻觉。"""
        base_mid = [{"text": "先", "start": 20.0, "end": 20.2}]
        voc_dense_gap = [
            {"text": "あ", "start": 21.5, "end": 21.7},
            {"text": "い", "start": 21.7, "end": 21.9},
            {"text": "う", "start": 21.9, "end": 22.1},
        ]
        _, add_gap, _ = merge_vocal_gemini_words(base_mid, voc_dense_gap, 20.0, 24.0)
        self.assertEqual(add_gap, 3)

        voc_hallu = [{"text": "あ", "start": 20.1 + 0.1 * i, "end": 20.2 + 0.1 * i} for i in range(12)]
        _, add_hal, rep_hal = merge_vocal_gemini_words(base_mid, voc_hallu, 20.0, 24.0)
        self.assertEqual(rep_hal, 0)
        self.assertEqual(add_hal, 0)

    def test_09_dp_monotonicity_multi_ts_lrc_and_fullwidth_harmony(self) -> None:
        """验证多时间戳 LRC 解析、全角括号零空格和声与跳行单调 DP 防倒退。"""
        with tempfile.TemporaryDirectory(prefix="lrc-test-") as td:
            lrc_multi = Path(td) / "multi.lrc"
            lrc_multi.write_text("[00:10.0000][00:30.50]繰り返す夢\n[00:10.00][00:30.50]♪ 反复出现的梦\n", encoding="utf-8")
            parsed_multi = parse_bilingual_lrc(lrc_multi)
            self.assertEqual(len(parsed_multi), 2)
            self.assertEqual(parsed_multi[0]["zh"], "反复出现的梦")
            self.assertEqual(parsed_multi[1]["zh"], "反复出现的梦")

        p_fullwidth = split_inline_harmony("（遠くの空へ）君を呼んでいる", "（向着远方的天空）呼唤着你")
        self.assertEqual(len(p_fullwidth), 2)
        self.assertEqual(p_fullwidth[1]["track"], "Harmony")

        dp_lrc = [
            {"lrc_t": 10.0, "lrc_dur": 2.0, "ja": "あいうえおかきく", "zh": "一", "phon": "あいうえおかきく"},
            {"lrc_t": 13.0, "lrc_dur": 2.0, "ja": "さしすせそたちつ", "zh": "二", "phon": "さしすせそたちつ"},
            {"lrc_t": 16.0, "lrc_dur": 2.0, "ja": "なにぬねのはひふ", "zh": "三", "phon": "なにぬねのはひふ"},
        ]
        dp_words = [
            {"text": "なにぬねのはひふ", "start": 8.0, "end": 9.5},
            {"text": "あいうえおかきく", "start": 10.0, "end": 12.0},
            {"text": "なにぬねのはひふ", "start": 16.0, "end": 18.0},
        ]
        dp_phon, dp_c2w = build_asr_phonetic_stream(dp_words, skip_collapsed=False)
        dp_aligned, _, _ = _align_single_stage(
            dp_lrc, dp_phon, dp_c2w, dp_words, {"est_start": 0.0, "est_end": 30.0, "offset": 0.0}, set()
        )
        self.assertGreaterEqual(len(dp_aligned), 2)
        self.assertTrue(all(dp_aligned[i]["start"] < dp_aligned[i + 1]["start"] for i in range(len(dp_aligned) - 1)))

    def test_10_infer_project_dir_isolation(self) -> None:
        """infer_project_dir 仅认 <repo_root>/live/<name>/ 直接子目录，不误判外部带 README 目录。"""
        with tempfile.TemporaryDirectory(prefix="external-media-") as td:
            ext_dir = Path(td)
            (ext_dir / "README.md").write_text("external readme", encoding="utf-8")
            ext_mkv = ext_dir / "concert.mkv"
            ext_mkv.write_bytes(b"")
            self.assertIsNone(infer_project_dir(ext_mkv))

    def test_11_tail_extend_mc_protection_and_audit_probes(self) -> None:
        """验证尾音防短截断、长间奏插值防吞 MC、短时值截断探针与连续同向 CTC 偏移探针。"""
        short_lrc = [
            {"lrc_t": 10.0, "lrc_dur": 4.5, "ja": "Hello, hello, halo to goodbye", "zh": "你好，告别光环", "phon": "はろはろはろとぐっばい"},
            {"lrc_t": 15.5, "lrc_dur": 4.0, "ja": "Run away into the game", "zh": "逃进游戏之中", "phon": "らんあうぇいいんとぅざげーむ"},
        ]
        short_words = [
            {"text": "はろはろ", "start": 10.0, "end": 10.55},
            {"text": "らんあうぇいいんとぅざげーむ", "start": 15.5, "end": 18.2},
        ]
        sp_phon, sp_c2w = build_asr_phonetic_stream(short_words, skip_collapsed=False)
        sp_aligned, _, _ = _align_single_stage(
            short_lrc, sp_phon, sp_c2w, short_words, {"est_start": 0.0, "est_end": 30.0, "offset": 0.0}, set()
        )
        self.assertTrue(sp_aligned)
        self.assertGreaterEqual(sp_aligned[0]["end"] - sp_aligned[0]["start"], 2.0)

        mc_song = [{"start": 114.71, "end": 122.21, "ja": "Good game, good game", "zh": "打得漂亮", "src": "interp_mid"}]
        mc_cand = [{"start": 120.96, "end": 124.50, "text": "こんばんは、ライブへようこそ！"}]
        mc_kept = extract_non_overlapping_mc_cues(mc_song, mc_cand)
        self.assertEqual(len(mc_kept), 1)
        self.assertLessEqual(mc_song[0]["end"], 120.95)

        short_probe = detect_short_cues_with_gap(
            [
                {"lineno": 10, "track": "Main", "start": 100.0, "end": 100.60, "text": "忘れないよ"},
                {"lineno": 12, "track": "Main", "start": 110.0, "end": 114.0, "text": "次の曲へ"},
            ]
        )
        self.assertEqual(len(short_probe), 1)
        self.assertEqual(short_probe[0]["type"], "SHORT_CUE_WITH_GAP")

        blk_probe = detect_ctc_coherent_block_drift(
            [
                {"lineno": 81, "ass_start": 136.9, "ass_end": 139.7, "delta_start": -1.74, "ctc_score": 0.21, "text": "I've got a feeling"},
                {"lineno": 83, "ass_start": 139.8, "ass_end": 142.3, "delta_start": -1.67, "ctc_score": 0.09, "text": "I've got for everything"},
                {"lineno": 85, "ass_start": 142.7, "ass_end": 145.3, "delta_start": -1.53, "ctc_score": 0.12, "text": "I've got a feeling"},
            ],
            {81: "01. Demo.lrc", 83: "01. Demo.lrc", 85: "01. Demo.lrc"},
        )
        self.assertEqual(len(blk_probe), 1)
        self.assertEqual(blk_probe[0]["type"], "CTC_COHERENT_BLOCK_DRIFT")

    def test_12_vocal_rms_tail_and_short_tail_fallback(self) -> None:
        """验证纯人声 RMS 尾音定界（拖音延长 + 长插值挂屏收束）与曲尾短窗补扫触发。"""
        sim_dbs = [-55.0] * 400
        for k in range(20, 120):
            sim_dbs[k] = -15.0

        ext_ed, ext_act = refine_cue_tail_with_rms(1.0, 2.0, 14.0, sim_dbs, 0.05, is_interp=False)
        self.assertEqual(ext_act, "rms_extend")
        self.assertTrue(5.8 <= ext_ed <= 6.5)

        trim_ed, trim_act = refine_cue_tail_with_rms(1.0, 9.0, 14.0, sim_dbs, 0.05, is_interp=True)
        self.assertEqual(trim_act, "rms_trim")
        self.assertTrue(5.8 <= trim_ed <= 6.6)

        short_tail_wins = compute_fallback_windows(
            [
                {
                    "song": "16. Dancer.lrc",
                    "status": "ok",
                    "start_sec": 100.0,
                    "end_sec": 280.0,
                    "lrc_total": 39,
                    "aligned_total": 37,
                    "matched": 30,
                    "missing_head_lines": 0,
                    "missing_tail_lines": 2,
                    "missing_head_lrc_sec": 0.0,
                    "missing_tail_lrc_sec": 9.0,
                    "lrc_span_sec": 200.0,
                    "unanchored_drift_warnings": [],
                }
            ],
            total_dur=400.0,
            low_cov_threshold=0.80,
            low_matched_threshold=0.72,
            include_local_holes=True,
        )
        self.assertTrue(any("tail_miss_short(2L)" in r for _, _, r in short_tail_wins))

    def test_13_post_ctc_mc_refilter_order(self) -> None:
        """验证 CTC 前移歌曲句后重滤 MC：残词 MC 剔除且歌曲句不被压缩。"""
        post_ctc_songs = [{"start": 836.57, "end": 840.85, "ja": "手から手 人から人へ", "zh": "手牵手 人传人", "src": "matched"}]
        stale_mc_raw = [
            {"start": 836.89, "end": 837.65, "text": "手から手"},
            {"start": 841.20, "end": 844.50, "text": "ありがとう！"},
        ]
        post_mc = extract_non_overlapping_mc_cues(post_ctc_songs, stale_mc_raw)
        self.assertEqual(len(post_mc), 1)
        self.assertIn("ありがとう", post_mc[0]["ja"])
        self.assertGreaterEqual(post_ctc_songs[0]["end"] - post_ctc_songs[0]["start"], 4.0)

    def test_14_suspicious_mc_audit_probes(self) -> None:
        """验证超大步长等步长 MC 与紧邻曲尾孤立短 MC 的 P1 探针及零误杀边界。"""
        # 1. 大步长拉丝 MC 命中，正常语速等步长手写信 MC 不误报
        coarse_words = [
            {"text": ch, "start": 500.0 + i * 1.10, "end": 500.0 + (i + 1) * 1.10}
            for i, ch in enumerate("ありがとう")
        ]
        normal_words = [
            {"text": ch, "start": 600.0 + i * 0.24, "end": 600.0 + (i + 1) * 0.24}
            for i, ch in enumerate("皆さん本当にありがとう")
        ]
        cues = [
            {"lineno": 100, "track": "Main", "start": 490.0, "end": 495.0, "text": "また明日"},
            {"lineno": 102, "track": "MC", "start": 500.0, "end": 505.5, "text": "ありがとう"},
            {"lineno": 104, "track": "MC", "start": 600.0, "end": 602.4, "text": "皆さん本当にありがとう"},
            # 2. 紧邻主歌末尾 <=2s 且后空 >=4s 的孤立短 MC 命中
            {"lineno": 200, "track": "Main", "start": 824.76, "end": 827.94, "text": "また明日"},
            {"lineno": 202, "track": "MC", "start": 828.36, "end": 829.70, "text": "감사합니다!"},
            {"lineno": 204, "track": "MC", "start": 856.10, "end": 858.00, "text": "Thank you!"},
            # 3. 紧邻曲尾但后续紧接连贯 MC 对话时不误报
            {"lineno": 300, "track": "Main", "start": 900.0, "end": 903.0, "text": "最後の歌"},
            {"lineno": 302, "track": "MC", "start": 903.5, "end": 904.8, "text": "ありがとう！"},
            {"lineno": 304, "track": "MC", "start": 905.2, "end": 909.0, "text": "次の曲にいきましょう！"},
        ]
        fnds = detect_suspicious_mc_cues(cues, coarse_words + normal_words)
        types_by_line = {(f["lineno"], f["type"]) for f in fnds}
        self.assertIn((102, "MC_COARSE_UNIFORM_STEP"), types_by_line)
        self.assertNotIn((104, "MC_COARSE_UNIFORM_STEP"), types_by_line)
        self.assertIn((202, "TAIL_ISOLATED_SHORT_MC"), types_by_line)
        self.assertNotIn((302, "TAIL_ISOLATED_SHORT_MC"), types_by_line)
        self.assertTrue(all(f["severity"] == "P1" for f in fnds))

    def test_15_multi_key_rotation_and_failover(self) -> None:
        """验证多 Key 解析去重、Round-Robin 轮询与 429 日限耗尽自动切 Key 重传。"""
        with tempfile.TemporaryDirectory(prefix="keypool-test-") as td:
            td_p = Path(td)
            env_file = td_p / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "GEMINI_API_KEY=your_placeholder_key",
                        "GEMINI_API_KEYS=key_alpha_1111, key_beta_2222",
                        "GEMINI_API_KEY_1=key_beta_2222",
                        "GEMINI_API_KEY_2=key_gamma_3333",
                    ]
                ),
                encoding="utf-8",
            )
            keys = resolve_api_keys(
                env={"GEMINI_API_KEY": "key_env_0000;key_alpha_1111"},
                dotenv_paths=[env_file],
                include_dotenv=True,
                include_registry=False,
            )
            self.assertEqual(keys, ["key_env_0000", "key_alpha_1111", "key_beta_2222", "key_gamma_3333"])
            self.assertEqual(mask_api_key("AIzaSyTest1234"), "...1234")

            # 验证错误分类
            cat_rpd, wait_rpd = _classify_api_error(
                RuntimeError("HTTP 429: Rate limit exceeded (limit: 300 requests per day on Free Tier). Please retry in 16h37m29s")
            )
            self.assertEqual(cat_rpd, "exhausted")
            self.assertGreater(wait_rpd, 50000.0)
            cat_rpm, wait_rpm = _classify_api_error(RuntimeError("HTTP 429: Too Many Requests, retry in 12s"))
            self.assertEqual(cat_rpm, "rate_limit")
            self.assertAlmostEqual(wait_rpm, 15.0, delta=0.5)

            # 验证 ApiKeyPool Round-Robin 轮询
            pool = ApiKeyPool(["k1_aaaa", "k2_bbbb", "k3_cccc"])
            order = [pool.acquire()[0].key for _ in range(4)]
            self.assertEqual(order, ["k1_aaaa", "k2_bbbb", "k3_cccc", "k1_aaaa"])

            # 验证 transcribe_audio_file 在 Key #1 日限 429 时自动切 Key #2 重新上传并成功，且后续跳过 Key #1
            fake_mp3 = td_p / "clip.mp3"
            fake_mp3.write_bytes(b"ID3dummy")
            client = GeminiTranscribeClient(api_keys=["k1_aaaa", "k2_bbbb", "k3_cccc"])

            uploaded_by: list[str] = []
            deleted_by: list[tuple[str, str]] = []

            def fake_upload(audio_path, mime_type="audio/mpeg", max_retries=4, api_key=None, fail_fast_on_key_error=False):
                uploaded_by.append(api_key)
                return {"name": f"files/{api_key}_f1", "uri": f"https://example.com/{api_key}_f1", "mimeType": mime_type}

            def fake_transcribe(file_uri, mime_type="audio/mpeg", tag="", max_retries=5, api_key=None, fail_fast_on_key_error=False):
                if api_key == "k1_aaaa":
                    raise RuntimeError("HTTP 429: limit: 300 requests per day on Free Tier. Please retry in 16h0m0s")
                return {"status": "completed", "used_key": api_key}

            def fake_delete(file_name, api_key=None):
                deleted_by.append((file_name, api_key))

            client.upload_audio = fake_upload
            client.transcribe_file_uri = fake_transcribe
            client.delete_file_quiet = fake_delete

            r1 = client.transcribe_audio_file(fake_mp3, tag="t1", clean_remote=True)
            self.assertEqual(r1["used_key"], "k2_bbbb")
            # 确认每个远端文件均由上传它的同一 Key 清理
            self.assertEqual(deleted_by, [("files/k1_aaaa_f1", "k1_aaaa"), ("files/k2_bbbb_f1", "k2_bbbb")])

            # 后续调用应跳过已标记日限耗尽的 k1_aaaa，在 k3_cccc 与 k2_bbbb 间轮询
            r2 = client.transcribe_audio_file(fake_mp3, tag="t2", clean_remote=True)
            r3 = client.transcribe_audio_file(fake_mp3, tag="t3", clean_remote=True)
            self.assertEqual([r2["used_key"], r3["used_key"]], ["k3_cccc", "k2_bbbb"])
            self.assertEqual(uploaded_by, ["k1_aaaa", "k2_bbbb", "k3_cccc", "k2_bbbb"])

    def test_16_orphan_asr_filters_uniform_echo_keeps_real_gap(self) -> None:
        """验证孤儿词探针过滤等步长复读回声幻觉，但绝不漏报真实新台词。"""
        from gemini_live_asr.auditor import detect_orphan_asr_in_gaps

        cues = [
            {"lineno": 10, "track": "Main", "start": 10.0, "end": 16.0, "text": "それが何か見せつけてやる"},
        ]
        # 严格等步长 (0.45s) 复读前 12s 已播字幕 -> 应识别为脱锁回声幻觉并过滤
        echo_txt = "それが何か見せつけてやる"
        echo_words = [
            {"text": ch, "start": 17.0 + i * 0.45, "end": 17.0 + (i + 1) * 0.45}
            for i, ch in enumerate(echo_txt)
        ]
        self.assertEqual(detect_orphan_asr_in_gaps(cues, echo_words), [])

        # 同为等步长，但属于全新未播出的 MC 文本 -> 必须照常报出不得漏杀
        new_mc = "皆さん本当にありがとうございます今日もよろしく"
        new_words = [
            {"text": ch, "start": 17.0 + i * 0.45, "end": 17.0 + (i + 1) * 0.45}
            for i, ch in enumerate(new_mc)
        ]
        res = detect_orphan_asr_in_gaps(cues, new_words)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["severity"], "P0")

    def test_17_env_check_cache_payload(self) -> None:
        """验证首次环境检查标记文件 (.env-check.json) 的写入与核心就绪字段。"""
        from gemini_hybrid_asr import probe_local_gpu_packages, write_env_check_cache

        none_probe = probe_local_gpu_packages(None)
        self.assertFalse(none_probe["local_gpu_torch_ok"])
        self.assertFalse(none_probe["local_gpu_torchaudio_ok"])
        self.assertEqual(none_probe["local_gpu_device"], "none")

        sample = {
            "checked_at": "2026-12-23T21:40:00+08:00",
            "base_ready": True,
            "gpu_ctc_ready": True,
            "all_ready": True,
        }
        with tempfile.TemporaryDirectory(prefix="env-cache-test-") as td:
            cache_file = Path(td) / ".env-check.json"
            written = write_env_check_cache(sample, cache_file)
            self.assertEqual(written, cache_file)
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            self.assertTrue(loaded["all_ready"])
            self.assertEqual(loaded["checked_at"], sample["checked_at"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
