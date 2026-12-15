# -*- coding: utf-8 -*-
"""
lyrics/lyric_cli.py 网易云搜索归一化与歌词候选打分单元测试。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LYRICS_DIR = ROOT / "lyrics"
if str(LYRICS_DIR) not in sys.path:
    sys.path.insert(0, str(LYRICS_DIR))

from lyric_cli import (
    artist_name_matches,
    normalize_netease_search_songs,
    select_best_lyric_candidate,
    song_title_match_score,
)


class TestLyricCli(unittest.TestCase):
    """验证歌词检索结果归一化、艺人/歌名匹配与最优候选选择。"""

    def test_normalize_netease_search_songs(self) -> None:
        rows = normalize_netease_search_songs(
            [
                {"id": 1, "name": "Live Song", "artists": [{"name": "Artist"}], "album": {"name": "Live"}},
                {"name": "missing id"},
            ]
        )
        self.assertEqual(rows, [{"id": 1, "name": "Live Song", "artist": "Artist", "album": "Live"}])

    def test_title_matching_and_candidate_selection(self) -> None:
        self.assertTrue(artist_name_matches("Ado", "Ado, 初音ミク"))
        self.assertFalse(artist_name_matches("Ado", "Shadow Singer"))
        self.assertEqual(song_title_match_score("inside you", "inside you (Live Version)"), 1)
        self.assertEqual(song_title_match_score("inside you", "Waterfall"), 0)
        self.assertEqual(song_title_match_score("inside you", "inside your heart"), 0)

        best, max_lines = select_best_lyric_candidate(
            [
                {"id": 1, "valid": True, "cleaned_lines": 20, "title_match_score": 1, "live_preferred": True},
                {"id": 2, "valid": True, "cleaned_lines": 80, "title_match_score": 2, "live_preferred": False},
                {"id": 3, "valid": True, "cleaned_lines": 70, "title_match_score": 1, "live_preferred": True},
            ]
        )
        self.assertEqual(max_lines, 80)
        self.assertEqual(best["id"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
