# 통합 보고서

로컬 브랜치 `integration/final-project`에서만 작업했습니다. `origin/main`과 팀원 원격 브랜치는 수정하지 않았고, push와 Pull Request, main 병합은 하지 않았습니다.

기준은 `origin/main` `82e6ec0`입니다. 이 브랜치에는 upstream이 없습니다.

## 1. 포함된 브랜치와 커밋

병합 순서는 데이터 규약, 문서, 평가, 생성, 모델 순입니다.

| 순서 | 원격 브랜치 | 팁 커밋 | 통합 커밋 | 담당 |
|---|---|---|---|---|
| 1 | `feat/TaeiKim-preprocess-split` | `0776f0c` | `2e26cd6` | 후처리, split, 메타데이터 규약, Qwen 가짜 B 대응표 |
| 2 | `feat/TaeiKim-shooting-guide` | `548fe33` | `10a4828` | 촬영 가이드 |
| 3 | `feat/SangyounLee-evaluation` | `df2d40a` | `b3c9fd3` | 평가·분석 |
| 4 | `feat/GuenYoungKim-generation-a` | `e24228e` | `6bfdc05` | 가짜 A |
| 5 | `feat/ChangjunLee-generation-b` | `35ddd3f` | `e766558` | 가짜 B SDXL |
| 6 | `feat/ChangjunLee-generation-c` | `cc3be4a` | `f7d66bd` | 가짜 C |
| 7 | `feat/JaehwanYoo-model2` | `c5feda7` | `f76b2f6` | 모델 2 |
| 8 | `feat/GiwonCha-model1` | `e5ceee4` | `5e04f5e` | 모델 1 |
| 9 | `feat/SangYounLee-model3` | `6418afc` | `5e1eb30` | 모델 3 |

아홉 브랜치 모두 `origin/main`에서 갈라진 뒤의 커밋이며, 위 통합 커밋의 부모로 들어 있습니다.

## 2. 팀원 기능과 반영

| 기능 | 위치 | 반영 |
|---|---|---|
| 후처리, 메타데이터, split 검사 | `src/preprocess` | 유지. split 원본 파일은 덮어쓰지 않음 |
| 촬영 가이드 | `docs` | 유지 |
| 유형·후처리별 평가 | `src/evaluation` | 공개된 `df2d40a` 그대로 유지. 평가 로직은 고치지 않음 |
| 가짜 A Pillow | `src/generation/fakeA_SDXL_Pillow.ipynb`, `metadata/fake_mapping_A.csv` | 유지. 추가 열(각도, 붙인 위치)은 A 파일에만 남김 |
| 가짜 B SDXL | `src/generation/fakeB_SDXL.ipynb`, `metadata/fake_mapping_B.csv` | 유지. 360행 |
| 가짜 B Qwen | `metadata/fake_mapping_B_qwen.csv` | 유지. 331행. SDXL과 파일명이 겹치지 않음 |
| 가짜 C | 노트북, `src/generation/fakeC_SDXL.py`, `metadata/fake_mapping_C.csv` | 유지. C 대응표 360행을 별도 파일로 분리 |
| 모델 1 전체 이미지 | `src/models/model1_full_image` | 유지. 학습 구조와 임계값 로직은 변경하지 않음 |
| 모델 2 메모 영역 | `src/models/model2_memo` | 유지 |
| 모델 3 학습 없음 | `src/models/model3_TrainingFree` | 유지 |

모델 3 폴더는 원격 브랜치에 있던 `src/models/model3_TrainingFree`입니다. `moidel3_trainingfree`라는 오타 폴더는 만들지 않았습니다.

## 3. 디렉터리

기존 배치를 유지했습니다.

- `src/common`: 경로와 CSV 열
- `src/generation`: A, B, C 생성
- `src/preprocess`: 메타데이터, 후처리, 분할
- `src/models/model1_full_image`, `model2_memo`, `model3_TrainingFree`
- `src/evaluation`: 지표와 표
- `src/pipeline`: 새로 둔 실행 입구. 모델 알고리즘은 호출만 함
- `configs`, `metadata`, `data`, `outputs`, `tests`, `docs`

## 4. 실행 흐름

이미지는 `CVTP_DATA_ROOT` 아래에서 읽고, CSV는 레포의 `metadata/`와 `data/splits/`를 사용합니다.

1. 생성 담당이 유형별 대응표를 만듭니다.
2. `python -m src.pipeline combine-mapping`이 규약 열만 모아 `metadata/fake_mapping.csv`를 다시 씁니다. 유형별 원본 CSV는 지우지 않습니다.
3. 후처리와 `src.preprocess.split`이 같은 원본 그룹을 한 split에 넣습니다.
4. 모델 1·2는 각자 학습한 뒤 체크포인트로 추론합니다. 모델 3은 실제 사진 기준 분포와 비교합니다.
5. `src.evaluation.run`이 예측 CSV를 읽어 유형·후처리 표를 만듭니다.
6. `python -m src.pipeline score`는 가중치가 있을 때만 모델 1 확률을 기록합니다. 결합 점수는 비워 둡니다.

## 5. 추가·수정·삭제한 파일

병합으로 각 브랜치 파일이 들어왔습니다. 그 위에 통합 과정에서 바꾼 것은 아래입니다.

추가:

- `src/pipeline/__init__.py`, `mapping.py`, `__main__.py`
- `tests/test_integration.py`
- `metadata/fake_mapping_C.csv` (기존 C 대응표 360행)
- `metadata/real_metadata_legacy_changjun.csv` (충돌 해결 때 보존)
- `docs/INTEGRATION_REPORT.md`

수정:

- `metadata/fake_mapping.csv`: 규약 열만 합친 3451행 (A 2400, B 691, C 360)
- `README.md`: 모델 1·2·3 위치, 실행 명령, 데이터 경로

삭제: 팀원 코드를 통째로 지우지 않았습니다. 모델 알고리즘, 학습 루프, 가중치 로딩 방식은 바꾸지 않았습니다.

## 6. 공통으로 둔 것과 그대로 둔 것

대응표 합치기와 분할 점검, 점수 시도만 `src/pipeline`으로 모았습니다. 이미지 전처리와 정규화는 모델마다 목적이 달라 합치지 않았습니다.

- 모델 1은 전체 이미지를 letterbox 또는 native crop으로 넣습니다.
- 모델 2는 메모 박스와 Grounding DINO 위치를 사용하고, 설정에 따라 유형 B와 original이 아닌 후처리를 학습에서 뺍니다.
- 모델 3은 재구성 오차와 고주파 점수를 쓰고, 자기 폴더에서 `detector`를 import합니다.

같은 동작이라고 보고 하나를 고르지 않았습니다. 모델 1 확률은 높을수록 가짜이고, 모델 3 백분위는 높을수록 실제에 가깝습니다. 검증 없이 평균이나 가중 합을 최종 점수로 두지 않았습니다. `fused_score`는 항상 비어 있고 `fusion_status`는 `미검증: 모델마다 점수 의미와 범위가 달라 결합하지 않음`입니다.

## 7. Git 충돌

충돌은 가짜 C 병합의 `metadata/real_metadata.csv` 한 곳입니다.

전처리 브랜치는 이슈 #5에 따라 열을 `filename, photographer, object, memo, phone_model, width, height, taken_at`로 바꾸고, 파일명과 EXIF로 자동 생성합니다. 펜·종이·조명·배경은 공식 시트에 없습니다. 가짜 C 브랜치에는 예전 열로 손으로 적은 19행이 있었습니다.

공식 파일은 전처리 브랜치의 빈 헤더를 유지했습니다. 19행은 열을 바꾸지 않고 `metadata/real_metadata_legacy_changjun.csv`에 그대로 두었습니다. 두 스키마를 한 표에 섞지 않기 위해서입니다.

`.gitignore`와 `README.md`는 모델 1·3 병합에서 자동으로 합쳐졌습니다.

## 8. 모델별 학습과 추론

| 모델 | 학습 | 추론에 필요한 것 | 점수 |
|---|---|---|---|
| 1 | 필요. `python -m src.models.model1_full_image.train` | 체크포인트. 없으면 확률을 만들지 않음 | 가짜 확률. 높을수록 가짜 |
| 2 | 필요. `python -m src.models.model2_memo.train` | 체크포인트와 박스·메타데이터. 단일 파일만으로 점수를 만들지 않음 | 평가 CSV의 가짜 확률 |
| 3 | 가짜 사진으로 학습하지 않음 | `outputs/real_reference.json`과 외부 가중치(SD1.5 VAE, LPIPS, DINOv2). 이 통합에서는 받지 않음 | 백분위. 높을수록 실제. 5% 미만은 AI 의심, 5–20%는 애매, 20% 이상은 실제에 가까움 |

모델 3은 `src/models/model3_TrainingFree`에서 `python detect.py`로 실행합니다. 통합 입구는 기준 파일이 없으면 `missing_reference`만 기록하고 가중치를 내려받지 않습니다.

양성 클래스는 가짜(label 1)입니다. 평가 코드도 그 규약을 따릅니다.

## 9. 입력과 출력

공통 예측 규약 열은 `filename, postprocess, prob_fake`입니다. 모델 출력은 아직 이 세 열로 강제 변환하지 않았습니다. 변환하면 모델 2의 `postprocess`·`box_source`와 모델 3의 백분위 방향을 잃습니다.

- 모델 1 평가 CSV: `image_path, label, fake_type, fake_probability, prediction, source_id, domain`. 임계값은 `test_metrics.json`의 `overall.threshold`.
- 모델 2 평가 CSV: 모델 1 열에 `postprocess`, `box_source`가 더 있습니다.
- 모델 3: `detect.py`의 판정 문장과 백분위. 확률로 바꾸지 않았습니다.
- 통합 `score` CSV: `filename, model, status, prediction, score, score_meaning, threshold, seconds, error, fused_score, fusion_status`.

체크포인트가 없으면 `status`는 `missing_checkpoint`이고 `score`는 비어 있습니다. 모델 2는 체크포인트 경로가 있어도 `needs_batch_metadata`입니다.

## 10. 데이터셋 연결

이 컴퓨터의 사용자 폴더에서 Google Drive 동기화 경로를 찾지 못했습니다. 드라이브 구조, 이미지 매핑, 손상 파일, 실제·가짜 장수는 확인하지 못했습니다. 경로를 지어 넣지 않았습니다.

이미지 루트만 바꿉니다.

```powershell
$env:CVTP_DATA_ROOT = "공유드라이브의 data 폴더"
```

`data/splits/split.csv`와 `metadata/`는 레포 안을 사용합니다. 코드에 개인 PC 절대 경로를 넣지 않았습니다.

`split.csv`는 헤더만 있고 데이터 행이 0입니다. `python -m src.pipeline check-split`은 그 사실을 출력하고 파일을 수정하지 않았습니다. 원본과 파생 이미지가 같은 그룹인지, 학습과 테스트가 겹치는지는 미검증입니다. 테스트 집합으로 임계값이나 결합 가중치를 맞추지 않았습니다.

대응표 파일명 검사 결과, 물건 이름은 모두 `metadata/objects.csv`에 있습니다. 규약 정규식에 맞지 않는 이름은 420개입니다. A 400개는 `Yoojaehwan`처럼 대문자가 있고 파일명의 물건이 `headphone`인데 표의 object는 `headphones`입니다. B 20개도 `Yoojaehwan` 대문자입니다. 이미지 파일이 없어 이름을 바꾸면 연결이 끊기므로 그대로 두었습니다.

## 11. 의존성

루트 `requirements.txt`는 버전을 고정하지 않았고 pytest가 있습니다. 모델별 파일은 덮어쓰지 않았습니다.

- 모델 1: torch 2.5 이상 3 미만, pandas 3 미만, Pillow 13 미만, timm
- 모델 2: 문서상 torch 2.11.0+cu128, transformers 5 이상, pandas 3, Pillow 13
- 모델 3: torch 2.1 이상, diffusers, transformers 4.38 이상, lpips

Pillow와 transformers, pandas 범위가 겹치지 않습니다. 한 환경에 최신으로 맞추지 않았고, 필요할 때 해당 폴더 requirements를 따로 설치합니다.

이 컴퓨터 검증 환경은 Python 3.15.2, CPU torch입니다. Python 3.15용 PyYAML 휠이 없어, 사용자 site-packages에 순수 파이썬 yaml만 두었습니다. 저장소는 바꾸지 않았습니다.

## 12. 실행

```powershell
python -m src.pipeline commands
python -m src.pipeline combine-mapping
python -m src.pipeline check-split
python -m src.pipeline score --image 사진.jpg --model1-checkpoint 체크포인트.pth
```

개별 학습·평가 명령은 README의 실행 표와 `python -m src.pipeline commands` 출력에 있습니다.

## 13. 테스트

실행한 것만 적습니다. 통과하지 않은 항목은 통과로 적지 않았습니다.

| 검사 | 결과 |
|---|---|
| `tests/test_preprocess.py`, `tests/test_integration.py` | 26 passed |
| `tests/model1`, `tests/model2` | 143 passed, 3 skipped, subtest 3 passed. skip은 Apple MPS 없음, 모델 2 가중치 다운로드, CUDA 있음 조건 |
| `src/models/model3_TrainingFree/tests/test_scores.py` | 8 passed. 점수식만 확인. 가중치 다운로드와 이미지 판정은 하지 않음 |
| `python -m unittest src.evaluation.test_pipeline` | 7개 중 6 passed, 1 failed |
| 모델 1·2·3 import (`dataset`, `metrics`, `split`, `evaluation.run`) | import 성공 |
| 체크포인트 로딩, 단일 이미지 추론, 소규모·전체 테스트셋 평가 | 미검증. 팀 이미지와 학습된 가중치가 없음 |
| 병합 전후 성능 비교 | 미검증. 알고리즘을 바꾸지 않았고, 비교할 가중치와 데이터셋이 없음 |

평가 실패는 `test_demo_writes_notion_table_and_feedback`입니다. `pen=highlighter` 구간을 집중 오탐으로 기대하는데 데모 데이터가 그 조건을 만족하지 않습니다. 공개된 평가 브랜치의 기존 실패라 평가 식을 고쳐 맞추지 않았습니다.

`src/generation/fakeC_SDXL.py` 15행은 노트북의 `!pip`라 `compileall`이 SyntaxError를 냅니다. Colab에서 붙인 파일이므로 2000줄 스크립트로 다시 쓰지 않았습니다.

## 14. 병합 전후 성능

Accuracy, Precision, Recall, F1, AUROC, 혼동행렬, 유형별 탐지율, 이미지당 시간은 산출하지 못했습니다. 팀 데이터셋과 학습된 체크포인트가 이 컴퓨터에 없습니다. 원격 GPU 학습은 실행하지 않았습니다.

## 15. 남은 문제

- Google Drive 데이터 경로가 비어 있어 누수, 라벨, 손상 파일을 확인하지 못했습니다.
- `split.csv`에 데이터 행이 없습니다. 수정 분할 파일을 새로 만들지 않았습니다.
- 대응표 420개 파일명이 규약과 다릅니다. 이미지와 맞추기 전에는 이름을 바꾸지 않는 것이 맞습니다.
- 모델 점수를 하나로 합치는 규칙은 정하지 않았습니다.
- 모델 1·2·3을 한 Python 환경의 고정 버전으로 묶지 않았습니다.
- 평가 데모 테스트 1개가 실패합니다.
- `fakeC_SDXL.py`는 파이썬 모듈로 import할 수 없습니다.
- 모델 3 판정은 기준 분포와 외부 가중치가 있어야 하며, 그 다운로드는 하지 않았습니다.

## 16. 팀원이 볼 변경

- 공식 `real_metadata.csv`는 자동 생성용 빈 헤더입니다. 예전 19행은 `metadata/real_metadata_legacy_changjun.csv`에 있습니다.
- `metadata/fake_mapping.csv`는 A+B SDXL+B Qwen+C 합본입니다. 유형별 파일은 그대로입니다.
- 실행 입구는 `python -m src.pipeline`입니다. 각 모델 폴더의 학습 코드는 그대로 호출합니다.
- 가중치가 없으면 탐지 성공처럼 보이지 않게 `missing_checkpoint` 또는 `missing_reference`를 남깁니다.
- 모델 3 경로는 `src/models/model3_TrainingFree`입니다.
