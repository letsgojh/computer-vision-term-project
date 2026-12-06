"""통합 입구가 점수를 지어내지 않고 대응표를 규약 열로 모으는지 확인한다."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.common.schema import FAKE_MAPPING_COLUMNS
from src.pipeline.__main__ import score_images
from src.pipeline.mapping import combine, write_canonical


def _part(folder: Path, name: str, fake_type: str, filename: str) -> Path:
    path = folder / name
    row = {column: "" for column in FAKE_MAPPING_COLUMNS}
    row.update({
        "fake_filename": filename,
        "fake_type": fake_type,
        "object": "mouse",
        "seed": "1",
        "model": "test",
        "created_by": "test",
        "is_reinforcement": "0",
    })
    pd.DataFrame([row]).to_csv(path, index=False)
    return path


class MappingTests(unittest.TestCase):
    def test_combine_keeps_contract_columns_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            first = _part(folder, "a.csv", "A", "fakeA_jaehwan_mouse_001_s1.png")
            second = _part(folder, "c.csv", "C", "fakeC_mouse_001_s1.png")
            merged = combine((first, second))
            self.assertEqual(list(merged.columns), list(FAKE_MAPPING_COLUMNS))
            self.assertEqual(len(merged), 2)
            out = folder / "fake_mapping.csv"
            write_canonical(merged, out)
            self.assertIn("fakeA_jaehwan_mouse_001_s1.png", out.read_text(encoding="utf-8"))
            again = _part(folder, "dup.csv", "B", "fakeA_jaehwan_mouse_001_s1.png")
            with self.assertRaises(ValueError):
                combine((first, again))


class ScoreTests(unittest.TestCase):
    def test_missing_weights_do_not_invent_a_score(self):
        image = Path("missing_photo.jpg")
        frame = score_images([image], None, None, None)
        self.assertEqual(set(frame["model"]), {"model1", "model2", "model3"})
        self.assertTrue((frame["score"] == "").all())
        self.assertTrue((frame["fused_score"] == "").all())
        self.assertTrue(frame["fusion_status"].str.startswith("미검증").all())
        self.assertIn("missing_checkpoint", set(frame["status"]))
        self.assertIn("missing_reference", set(frame["status"]))


if __name__ == "__main__":
    unittest.main()
