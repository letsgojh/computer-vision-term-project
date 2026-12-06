"""통합 실행 입구.

각 모델의 학습 코드와 가중치는 그대로 두고, 있는 진입점만 호출한다.
가중치나 기준 분포가 없으면 점수를 만들지 않는다.
모델 1의 확률과 모델 3의 백분위는 방향이 다르므로 평균 내어 최종 점수로 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.common.paths import RESULTS, SPLIT_CSV
from src.pipeline.mapping import CANONICAL, PARTS, combine, write_canonical
from src.preprocess.split import check

SCORE_COLUMNS = [
    "filename",
    "model",
    "status",
    "prediction",
    "score",
    "score_meaning",
    "threshold",
    "seconds",
    "error",
    "fused_score",
    "fusion_status",
]
FUSION_STATUS = "미검증: 모델마다 점수 의미와 범위가 달라 결합하지 않음"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def command_text() -> str:
    return """\
통합 실행 명령

데이터 경로는 코드에 적지 않습니다. 이미지가 레포 밖이면
  set CVTP_DATA_ROOT=드라이브의 data 폴더
이미지와 체크포인트는 Git에 올리지 않습니다.

후처리 · 분할
  python -m src.preprocess.metadata
  python -m src.preprocess.postprocess run
  python -m src.preprocess.split build
  python -m src.preprocess.split check
  python -m src.preprocess.split export --variants original kakao resize recapture

모델 1 (학습 필요, 체크포인트가 있어야 추론)
  python -m src.models.model1_full_image.train --config configs/model1_team.yaml
  python -m src.models.model1_full_image.predict --image 사진.jpg --checkpoint 체크포인트.pth
  python -m src.models.model1_full_image.evaluate --checkpoint 체크포인트.pth

모델 2 (학습 필요, 메모 박스와 체크포인트가 있어야 평가)
  python -m src.models.model2_memo.train --config configs/model2_memo.yaml
  python -m src.models.model2_memo.evaluate --checkpoint 체크포인트.pth

모델 3 (가짜 사진으로 학습하지 않음. 실제 사진 기준 분포가 있어야 판정)
  cd src/models/model3_TrainingFree
  python detect.py calibrate --real 실제사진폴더
  python detect.py predict --input 검사사진
  python detect.py evaluate --real 실제사진폴더 --fake 가짜사진폴더

평가
  python -m src.evaluation.run --predictions outputs/predictions

대응표 합치기 · 분할 누수 점검 · 점수 시도
  python -m src.pipeline combine-mapping
  python -m src.pipeline check-split
  python -m src.pipeline score --image 사진.jpg --model1-checkpoint 체크포인트.pth
"""


def combine_mapping() -> int:
    missing = [path for path in PARTS if not path.is_file()]
    if missing:
        print("대응표 일부가 없습니다: " + ", ".join(str(path) for path in missing), file=sys.stderr)
        return 1
    frame = combine(PARTS)
    write_canonical(frame)
    counts = frame["fake_type"].value_counts().to_dict()
    print(f"저장: {CANONICAL} ({len(frame)}행, {counts})")
    return 0


def check_split(path: Path = SPLIT_CSV) -> int:
    if not path.is_file():
        print(f"split 파일이 없습니다: {path}", file=sys.stderr)
        return 1
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty or frame.dropna(how="all").empty:
        print("split.csv에 데이터 행이 없습니다. 이미지 누수는 검증하지 못했습니다. 원본 파일은 수정하지 않았습니다.")
        return 0
    errors = check(frame)
    if errors:
        print("split 점검에서 문제를 찾았습니다. 원본 파일은 수정하지 않았습니다.")
        for error in errors:
            print("- " + error)
        return 1
    print(f"split 점검에서 누수 오류는 보이지 않았습니다. 행 {len(frame)}개. 원본 파일은 수정하지 않았습니다.")
    return 0


def _images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        found = [item for item in sorted(path.rglob("*")) if item.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        return found
    return []


def _row(filename: str, model: str, status: str, meaning: str, error: str, seconds: float = 0.0, score: str = "", prediction: str = "", threshold: str = "") -> dict:
    return {
        "filename": filename,
        "model": model,
        "status": status,
        "prediction": prediction,
        "score": score,
        "score_meaning": meaning,
        "threshold": threshold,
        "seconds": f"{seconds:.3f}",
        "error": error,
        "fused_score": "",
        "fusion_status": FUSION_STATUS,
    }


def _model1_row(image: Path, checkpoint: Path | None) -> dict:
    if checkpoint is None or not checkpoint.is_file():
        return _row(image.name, "model1", "missing_checkpoint", "가짜 확률 0~1", "체크포인트가 없어 추론하지 않았습니다.")
    started = time.perf_counter()
    try:
        from src.models.model1_full_image.predict import predict

        result = predict(image, checkpoint, device_name="cpu")
        score = float(result["fake_probability"])
        threshold = float(result["threshold"])
        label = "AI 이미지" if score >= threshold else "실제 이미지"
        return _row(
            image.name, "model1", "ok", "가짜일 확률. 높을수록 가짜", "",
            time.perf_counter() - started, f"{score:.6f}", label, f"{threshold:.6f}",
        )
    except Exception as exc:
        return _row(image.name, "model1", "error", "가짜일 확률. 높을수록 가짜", str(exc), time.perf_counter() - started)


def _model2_row(image: Path, checkpoint: Path | None) -> dict:
    if checkpoint is None or not checkpoint.is_file():
        return _row(image.name, "model2", "missing_checkpoint", "가짜 확률 0~1", "체크포인트가 없어 추론하지 않았습니다.")
    return _row(
        image.name,
        "model2",
        "needs_batch_metadata",
        "가짜 확률 0~1",
        "모델 2는 메모 박스와 메타데이터가 있는 평가 배치로 실행합니다. 단일 파일 점수로 바꾸지 않았습니다.",
    )


def _model3_row(image: Path, reference: Path | None) -> dict:
    if reference is None or not reference.is_file():
        return _row(
            image.name,
            "model3",
            "missing_reference",
            "실제 사진 분포의 백분위. 높을수록 실제 사진에 가까움",
            "실제 사진 기준 파일(outputs/real_reference.json)이 없어 판정하지 않았습니다.",
        )
    return _row(
        image.name,
        "model3",
        "use_detect_py",
        "실제 사진 분포의 백분위. 높을수록 실제 사진에 가까움. 모델 1 확률과 방향이 반대",
        "기준 파일은 있습니다. 가중치 다운로드가 필요하므로 이 입구에서 대신 실행하지 않습니다. src/models/model3_TrainingFree/detect.py predict 를 사용하세요.",
    )


def score_images(images: list[Path], model1_checkpoint: Path | None, model2_checkpoint: Path | None, model3_reference: Path | None) -> pd.DataFrame:
    rows = []
    for image in images:
        rows.append(_model1_row(image, model1_checkpoint))
        rows.append(_model2_row(image, model2_checkpoint))
        rows.append(_model3_row(image, model3_reference))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def score(image: Path, out: Path, model1_checkpoint: Path | None, model2_checkpoint: Path | None, model3_reference: Path | None) -> int:
    images = _images(image)
    if not images:
        print(f"이미지를 찾지 못했습니다: {image}", file=sys.stderr)
        return 1
    frame = score_images(images, model1_checkpoint, model2_checkpoint, model3_reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"저장: {out}")
    print(frame[["filename", "model", "status", "score", "error"]].to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="인증샷 프로젝트 통합 실행")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("commands", help="기존 진입점 목록")
    sub.add_parser("combine-mapping", help="유형별 대응표를 fake_mapping.csv로 모음")
    check_parser = sub.add_parser("check-split", help="split.csv 누수를 읽고 보고만 함")
    check_parser.add_argument("--split", type=Path, default=SPLIT_CSV)
    score_parser = sub.add_parser("score", help="이미지 점수를 시도하고, 없는 모델은 오류로 남김")
    score_parser.add_argument("--image", type=Path, required=True)
    score_parser.add_argument("--out", type=Path, default=RESULTS / "pipeline_score.csv")
    score_parser.add_argument("--model1-checkpoint", type=Path)
    score_parser.add_argument("--model2-checkpoint", type=Path)
    score_parser.add_argument("--model3-reference", type=Path)
    args = parser.parse_args(argv)
    if args.command == "commands":
        print(command_text())
        return 0
    if args.command == "combine-mapping":
        return combine_mapping()
    if args.command == "check-split":
        return check_split(args.split)
    return score(args.image, args.out, args.model1_checkpoint, args.model2_checkpoint, args.model3_reference)


if __name__ == "__main__":
    raise SystemExit(main())
