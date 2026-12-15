# -*- coding: utf-8 -*-
"""
auto_separate_and_asr 路径/证据安全校验与 FLAC 提取时间戳解析单元测试。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auto_separate_and_asr import (
    MODEL_FILENAME,
    VOCAL_STEM,
    next_srt_backup_path,
    output_paths,
    separator_output_path,
    validate_timeline_evidence,
)


def _load_extract_audio_module():
    script_path = ROOT / ".agents" / "skills" / "live-audio-processing" / "scripts" / "extract_audio_flac.py"
    spec = importlib.util.spec_from_file_location("extract_audio_flac", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAutoSeparateAndAudioTools(unittest.TestCase):
    """验证音频时间码证据校验、人声输出命名与备份递增安全逻辑。"""

    def test_timeline_evidence_and_backup_naming(self) -> None:
        with tempfile.TemporaryDirectory(prefix="auto-separate-test-") as temp_dir:
            root = Path(temp_dir)
            output_root = root / "live"
            external = root / "source" / "concert.mkv"
            external.parent.mkdir()
            external.write_bytes(b"source")

            paths = output_paths(external, output_root, MODEL_FILENAME)
            paths["audio_dir"].mkdir(parents=True)
            paths["timeline_flac"].write_bytes(b"flac")
            paths["timeline_log"].write_text("ffmpeg", encoding="utf-8")
            paths["timeline_json"].write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "mode": "full",
                        "source": str(external.resolve()),
                        "output_flac": str(paths["timeline_flac"].resolve()),
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(validate_timeline_evidence(paths, external.resolve()), (True, "ok"))

            from_timeline = separator_output_path(paths["timeline_flac"], paths["audio_dir"], MODEL_FILENAME)
            self.assertEqual(from_timeline.name, f"{paths['timeline_flac'].stem}_({VOCAL_STEM})_Kim_Vocal_2.flac")
            self.assertEqual(paths["vocals"].name, f"{external.stem}_({VOCAL_STEM})_Kim_Vocal_2.flac")
            self.assertNotEqual(from_timeline.name, paths["vocals"].name)

            paths["final_srt"].write_text("manual", encoding="utf-8")
            first_backup = next_srt_backup_path(paths["final_srt"])
            first_backup.write_text("manual", encoding="utf-8")
            self.assertTrue(next_srt_backup_path(paths["final_srt"]).name.endswith(".before-force-asr.2.srt"))

    def test_extract_audio_timestamp_parser(self) -> None:
        mod = _load_extract_audio_module()
        self.assertAlmostEqual(mod.parse_timestamp("01:02:03.500"), 3723.5, places=6)
        self.assertAlmostEqual(mod.parse_timestamp("05:10,250"), 310.25, places=6)
        self.assertAlmostEqual(mod.parse_timestamp("42.5"), 42.5, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
