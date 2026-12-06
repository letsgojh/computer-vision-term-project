"""유형별 대응표를 데이터 규약의 fake_mapping.csv 한 장으로 모은다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.paths import METADATA
from src.common.schema import FAKE_MAPPING_COLUMNS

PARTS = (
    METADATA / "fake_mapping_A.csv",
    METADATA / "fake_mapping_B.csv",
    METADATA / "fake_mapping_B_qwen.csv",
    METADATA / "fake_mapping_C.csv",
)
CANONICAL = METADATA / "fake_mapping.csv"


def read_part(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    missing = [column for column in FAKE_MAPPING_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}에 규약 열이 없습니다: {', '.join(missing)}")
    return frame.loc[:, list(FAKE_MAPPING_COLUMNS)].copy()


def combine(parts: list[Path] | tuple[Path, ...] = PARTS) -> pd.DataFrame:
    """규약 열만 이어 붙인다. 파일명이 겹치면 예외를 낸다. 원본 파일은 지우지 않는다."""
    frames = [read_part(path) for path in parts]
    merged = pd.concat(frames, ignore_index=True)
    duplicated = merged["fake_filename"][merged["fake_filename"].duplicated()]
    if len(duplicated):
        sample = ", ".join(list(duplicated[:5]))
        raise ValueError(f"가짜 파일명이 대응표 사이에 겹칩니다: {sample}")
    return merged


def write_canonical(frame: pd.DataFrame, path: Path = CANONICAL) -> None:
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
