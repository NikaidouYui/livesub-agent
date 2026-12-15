#!/usr/bin/env python3
"""Mark low-confidence ASR cues while preserving every source cue timeline."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


LOW_CONFIDENCE_PATTERNS = [
    (
        "watermark",
        re.compile(
            r"Sound\s*Hodori|サウンドゥ\s*ホドリ|사운드\s*호돌이|Instagram\s*&\s*Twitter\s*ホドリ",
            re.I,
        ),
    ),
    (
        "subscription template",
        re.compile(r"チャンネル登録|高評価|ベルマーク|次の動画でお会いしましょう|ご視聴ありがとうございました"),
    ),
    (
        "metadata template",
        re.compile(r"^\s*(作詞|作词|作曲|編曲|编曲)([・/／\s]*(作詞|作词|作曲|編曲|编曲))*\s+"),
    ),
    (
        "possible template phrase",
        re.compile(r"お疲れ様でした|またお会いしましょう|ご覧いただき"),
    ),
    (
        "foreign watermark residue",
        re.compile(r"Instagram|Twitter|호돌이|Hodori|ウォーターマーク", re.I),
    ),
]

SRT_TIME_RE = re.compile(
    r"^\d{2}:\d{2}:\d{2},\d{3}\s+-->\s+\d{2}:\d{2}:\d{2},\d{3}(?:\s+.*)?$"
)


@dataclass
class Cue:
    idx: int
    time: str
    body: list[str]

    @property
    def text(self) -> str:
        return " ".join(line.strip() for line in self.body if line.strip()).strip()


def parse_srt(path: Path) -> list[Cue]:
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    cues: list[Cue] = []
    for block_number, block in enumerate(re.split(r"\n\s*\n", raw), start=1):
        lines = block.splitlines()
        if len(lines) < 2:
            raise ValueError(f"invalid SRT block {block_number}: expected cue id and time line")
        if not lines[0].strip().isdigit():
            raise ValueError(f"invalid SRT block {block_number}: cue id must be numeric")
        if not SRT_TIME_RE.fullmatch(lines[1].strip()):
            raise ValueError(f"invalid SRT block {block_number}: bad time line {lines[1]!r}")
        cues.append(Cue(idx=int(lines[0].strip()), time=lines[1].strip(), body=lines[2:]))
    return cues


def reason_for(cue: Cue) -> str:
    text = cue.text
    for reason, pattern in LOW_CONFIDENCE_PATTERNS:
        if pattern.search(text):
            return reason
    return ""


def mark_body(cue: Cue, reason: str, report_only: bool) -> list[str]:
    if not reason or report_only:
        return cue.body
    marker = f"[[LOW_CONFIDENCE_ASR: {reason}]]"
    if cue.body and cue.body[0].strip().startswith("[[LOW_CONFIDENCE_ASR:"):
        return cue.body
    return [marker, *cue.body]


def render_srt(cues: list[tuple[Cue, str]], report_only: bool) -> str:
    blocks: list[str] = []
    for cue, reason in cues:
        body = mark_body(cue, reason, report_only)
        blocks.append("\n".join([str(cue.idx), cue.time, *body]))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def default_out(path: Path) -> Path:
    return path.with_name(path.stem + ".cleaned.srt")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("srt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Do not add LOW_CONFIDENCE markers to SRT body; write them only to TSV.",
    )
    args = parser.parse_args()

    cues = parse_srt(args.srt)
    decisions = [(cue, reason_for(cue)) for cue in cues]
    low_count = sum(1 for _, reason in decisions if reason)

    out_path = args.out or default_out(args.srt)
    report_path = args.report or out_path.with_suffix(".tsv")

    out_path.write_text(render_srt(decisions, args.report_only), encoding="utf-8-sig")
    with report_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["source_cue", "source_time", "action", "reason", "source_text"])
        for cue, reason in decisions:
            writer.writerow([
                cue.idx,
                cue.time,
                "low_confidence" if reason else "keep",
                reason,
                cue.text,
            ])

    print(f"source_cues={len(cues)}")
    print(f"output_cues={len(cues)}")
    print(f"low_confidence_cues={low_count}")
    print(f"output={out_path}")
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
