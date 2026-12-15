# -*- coding: utf-8 -*-
"""
独立客观对比评测模块（仅供独立评分/复盘使用，严禁在生成阶段调用）：
支持将新流程生成的 SRT（单语或双语）与老流程 Whisper 基线同时对标人工校对字幕，
输出整场总分、每 10 分钟区间对比、时间轴偏差分布与最大误差样例，生成 JSON 与 Markdown 报告。
"""

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path

from .merger import format_srt_time, norm_ja, parse_bilingual_srt_ja, parse_srt


def evaluate_against_reference(
    ref_cues: list[dict],
    hyp_cues: list[dict],
    t0: float = 0.0,
    t1: float = 1e9,
) -> dict:
    """计算指定时间窗内候选字幕相对人工校对日文行的全维度指标。"""
    rc = [c for c in ref_cues if t0 <= c["start"] < t1 and len(norm_ja(c["text"])) > 0]
    hc = [c for c in hyp_cues if t0 <= c["start"] < t1 and len(norm_ja(c["text"])) > 0]

    ref_chars = sum(len(norm_ja(c["text"])) for c in rc)
    hyp_chars = sum(len(norm_ja(c["text"])) for c in hc)

    covered = 0
    hit50 = 0
    hit70 = 0
    hit90 = 0
    rec_sum = 0.0
    time_diffs: list[float] = []
    worst_misses: list[dict] = []
    worst_timing: list[dict] = []

    for r in rc:
        rn = norm_ja(r["text"])
        ov = [h for h in hc if h["end"] >= r["start"] - 1.5 and h["start"] <= r["end"] + 1.5]
        if ov:
            covered += 1
            joined = "".join(norm_ja(h["text"]) for h in ov)
            sm = SequenceMatcher(None, rn, joined)
            hit_chars = sum(b.size for b in sm.get_matching_blocks())
            rec = hit_chars / max(1, len(rn))
            rec_sum += rec
            if rec >= 0.50:
                hit50 += 1
            if rec >= 0.70:
                hit70 += 1
            if rec >= 0.90:
                hit90 += 1

            best_h = max(ov, key=lambda h: SequenceMatcher(None, rn, norm_ja(h["text"])).ratio())
            best_sim = SequenceMatcher(None, rn, norm_ja(best_h["text"])).ratio()
            if best_sim >= 0.55 and len(rn) >= 6:
                dt = best_h["start"] - r["start"]
                time_diffs.append(dt)
                if abs(dt) >= 1.5:
                    worst_timing.append(
                        {
                            "ref_time": format_srt_time(r["start"]),
                            "hyp_time": format_srt_time(best_h["start"]),
                            "dt_sec": round(dt, 3),
                            "ref_text": r["text"],
                            "hyp_text": best_h["text"],
                        }
                    )
            if rec < 0.35 and len(rn) >= 8:
                worst_misses.append(
                    {
                        "ref_time": format_srt_time(r["start"]),
                        "rec": round(rec, 3),
                        "ref_text": r["text"],
                        "nearby_hyp": " | ".join(h["text"] for h in ov[:2]),
                    }
                )
        else:
            if len(rn) >= 6:
                worst_misses.append(
                    {
                        "ref_time": format_srt_time(r["start"]),
                        "rec": 0.0,
                        "ref_text": r["text"],
                        "nearby_hyp": "<无输出>",
                    }
                )

    zero_cues = sum(1 for h in hc if (h["end"] - h["start"]) <= 0.101)
    med_dt = mae_dt = p90_dt = None
    within_05_pct = within_10_pct = over_15_pct = over_25_pct = None
    over_15_cnt = over_25_cnt = 0
    if time_diffs:
        sd = sorted(time_diffs)
        ad = sorted(abs(x) for x in time_diffs)
        n_td = len(ad)
        med_dt = round(sd[n_td // 2], 3)
        mae_dt = round(sum(ad) / n_td, 3)
        p90_dt = round(ad[int(n_td * 0.90)], 3)
        within_05_pct = round(sum(1 for x in ad if x <= 0.5) / n_td * 100.0, 1)
        within_10_pct = round(sum(1 for x in ad if x <= 1.0) / n_td * 100.0, 1)
        over_15_cnt = sum(1 for x in ad if x >= 1.5)
        over_25_cnt = sum(1 for x in ad if x >= 2.5)
        over_15_pct = round(over_15_cnt / n_td * 100.0, 1)
        over_25_pct = round(over_25_cnt / n_td * 100.0, 1)

    worst_timing.sort(key=lambda x: abs(x["dt_sec"]), reverse=True)
    return {
        "ref_cues": len(rc),
        "hyp_cues": len(hc),
        "ref_chars": ref_chars,
        "hyp_chars": hyp_chars,
        "char_ratio": round(hyp_chars / max(1, ref_chars), 3),
        "time_cov_pct": round(covered / max(1, len(rc)) * 100.0, 2),
        "char_recall_pct": round(rec_sum / max(1, len(rc)) * 100.0, 2),
        "hit50_pct": round(hit50 / max(1, len(rc)) * 100.0, 2),
        "hit70_pct": round(hit70 / max(1, len(rc)) * 100.0, 2),
        "hit90_pct": round(hit90 / max(1, len(rc)) * 100.0, 2),
        "zero_duration_cues": zero_cues,
        "timing": {
            "matched_anchors": len(time_diffs),
            "median_dt_sec": med_dt,
            "mae_sec": mae_dt,
            "p90_abs_sec": p90_dt,
            "within_05s_pct": within_05_pct,
            "within_10s_pct": within_10_pct,
            "over_15s_cnt": over_15_cnt,
            "over_15s_pct": over_15_pct,
            "over_25s_cnt": over_25_cnt,
            "over_25s_pct": over_25_pct,
        },
        "worst_misses_sample": worst_misses[:15],
        "worst_timing_sample": worst_timing[:15],
    }


def load_any_srt_ja(path: Path) -> list[dict]:
    """智能加载单语或双语 SRT（若检测到多行块则提取日文行）。"""
    bi = parse_bilingual_srt_ja(path)
    if any(c.get("zh") for c in bi[:20]):
        return bi
    return parse_srt(path)


def run_comparison(ref_path: Path, candidates: list[tuple[str, Path]], out_json: Path | None, out_md: Path | None) -> dict:
    ref_cues = load_any_srt_ja(ref_path)
    max_t = max((c["end"] for c in ref_cues), default=7400.0) + 10.0

    summary = {"reference": str(ref_path), "ref_cues": len(ref_cues), "candidates": {}, "buckets_10m": []}
    parsed_cands = []
    for label, path in candidates:
        cues = load_any_srt_ja(path)
        parsed_cands.append((label, path, cues))
        summary["candidates"][label] = {
            "path": str(path),
            "overall": evaluate_against_reference(ref_cues, cues, 0.0, max_t),
        }

    # 按 10 分钟分桶
    for b in range(0, int(max_t // 60) + 10, 10):
        t0, t1 = b * 60.0, (b + 10) * 60.0
        ref_n = sum(1 for c in ref_cues if t0 <= c["start"] < t1 and norm_ja(c["text"]))
        if ref_n == 0:
            continue
        row = {"bucket": f"{b:03d}-{b+10:03d}m", "ref_cues": ref_n, "metrics": {}}
        for label, _, cues in parsed_cands:
            m = evaluate_against_reference(ref_cues, cues, t0, t1)
            row["metrics"][label] = {
                "cov": m["time_cov_pct"],
                "rec": m["char_recall_pct"],
                "hit70": m["hit70_pct"],
            }
        summary["buckets_10m"].append(row)

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 Markdown 报告
    md_lines = [
        "# 独立客观对比评测报告",
        "",
        f"- **人工校对基准**：`{ref_path}`（{len(ref_cues)} 条）",
        "",
        "## 一、整场总分对比",
        "",
        "| 方案 | 条数 | 覆盖率 | 字符召回 | Hit≥70% | Hit≥90% | |dt|≤0.5s / ≤1.0s | |dt|≥1.5s / ≥2.5s | 中位数 / MAE / P90 |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for label, _, _ in parsed_cands:
        o = summary["candidates"][label]["overall"]
        tm = o["timing"]
        t_str = (
            f"{tm['median_dt_sec']:+.2f}s / {tm['mae_sec']:.2f}s / {tm['p90_abs_sec']:.2f}s (n={tm['matched_anchors']})"
            if tm["median_dt_sec"] is not None
            else "N/A"
        )
        in_str = (
            f"{tm['within_05s_pct']:.1f}% / {tm['within_10s_pct']:.1f}%"
            if tm["within_05s_pct"] is not None
            else "N/A"
        )
        out_str = (
            f"{tm['over_15s_cnt']}({tm['over_15s_pct']:.1f}%) / {tm['over_25s_cnt']}({tm['over_25s_pct']:.1f}%)"
            if tm["over_15s_pct"] is not None
            else "N/A"
        )
        md_lines.append(
            f"| {label} | {o['hyp_cues']}/{o['ref_cues']} | {o['time_cov_pct']:.1f}% | "
            f"{o['char_recall_pct']:.1f}% | {o['hit70_pct']:.1f}% | {o['hit90_pct']:.1f}% | "
            f"{in_str} | {out_str} | {t_str} |"
        )

    md_lines.extend(["", "## 二、每 10 分钟区间分解（召回% / 覆盖%）", ""])
    header = "| 区间 | 基准条数 | " + " | ".join(lbl for lbl, _, _ in parsed_cands) + " |"
    sep = "|---|---:|" + "|".join("---:" for _ in parsed_cands) + "|"
    md_lines.extend([header, sep])
    for row in summary["buckets_10m"]:
        vals = [f"{row['metrics'][lbl]['rec']:.1f}% / {row['metrics'][lbl]['cov']:.1f}%" for lbl, _, _ in parsed_cands]
        md_lines.append(f"| {row['bucket']} | {row['ref_cues']} | " + " | ".join(vals) + " |")

    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary


def main():
    parser = argparse.ArgumentParser(description="将候选 Live 字幕对标人工校对 SRT 做客观评测。")
    parser.add_argument("--reference", type=Path, required=True, help="人工校对参考 SRT 路径。")
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="待评测候选，格式为 '标签=路径'，可重复传入。",
    )
    parser.add_argument("--out-json", type=Path, help="输出 JSON 报告路径。")
    parser.add_argument("--out-md", type=Path, help="输出 Markdown 报告路径。")
    args = parser.parse_args()

    cands = []
    for item in args.candidate:
        if "=" not in item:
            raise SystemExit(f"--candidate 格式必须为 '标签=路径': {item}")
        lbl, p = item.split("=", 1)
        cands.append((lbl.strip(), Path(p.strip())))

    res = run_comparison(args.reference, cands, args.out_json, args.out_md)
    for lbl, info in res["candidates"].items():
        o = info["overall"]
        print(
            f"[{lbl}] cov={o['time_cov_pct']:.1f}% rec={o['char_recall_pct']:.1f}% "
            f"hit70={o['hit70_pct']:.1f}% hit90={o['hit90_pct']:.1f}% timing={o['timing']}"
        )


if __name__ == "__main__":
    main()
