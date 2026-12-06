# 인증샷 진위 판별 (Computer Vision Term Project)

중고거래 인증샷(물건 + 날짜·닉네임 손글씨 메모)이 실제 촬영인지, 생성형 AI로 만들거나 고친 것인지 판별합니다.

- 역할 분담과 주차별 체크리스트: [Issue #1](https://github.com/letsgojh/computer-vision-term-project/issues/1)
- 파일명·CSV 형식: [docs/data_contract.md](docs/data_contract.md)
- 브랜치·PR 규칙: [docs/branch_strategy.md](docs/branch_strategy.md)

## 가짜 유형

| 유형 | 만드는 방법 | 담당 |
|---|---|---|
| A | 진짜 사진의 **메모 글씨 영역**을 인페인팅 (SDXL inpainting) | 가짜 생성 A·B |
| B | 진짜 사진의 **제품 영역**을 인페인팅 (SDXL inpainting) | 가짜 생성 A·B |
| C | 처음부터 생성 (SDXL text-to-image) | 가짜 생성 C |

## 전체 흐름과 폴더

```
① 진짜 촬영 (전원)          → data/real/ + metadata/real_metadata.csv
② 가짜 생성 (A·B, C)        → data/fake/{A,B,C,masks}/ + metadata/fake_mapping.csv   [src/generation]
③ 후처리 · split            → data/processed/{original,kakao,resize,recapture}/ + data/splits/split.csv   [src/preprocess]
④ 모델 학습 (모델 1, 모델 2) → outputs/checkpoints/, outputs/predictions/   [src/models]
   모델 3은 학습 없이 점수로 판별 → src/models/model3_TrainingFree/
⑤ 평가 · 분석               → outputs/results/   [src/evaluation]
   실행 입구                 → python -m src.pipeline commands
⑥ 약한 유형 보강 → 재학습    → ②로 돌아가 train에만 추가
```

```
.
├── configs/            # 학습·생성 설정 (yaml)
├── data/               # 이미지 (Git 제외, 공유 드라이브에 같은 구조로 보관)
├── docs/               # 규약 문서, 파트별 문서
├── metadata/           # 메타데이터 시트, 원본 대응표, 물건 목록 (Git 관리)
├── notebooks/          # Colab 노트북
├── outputs/            # 체크포인트·예측·결과표 (Git 제외)
└── src/
    ├── common/         # 경로·스키마 (전원 공용)
    ├── generation/     # ② 가짜 생성
    ├── preprocess/     # ③ 후처리 · split
    ├── models/
    │   ├── model1_full_image/      # ④ 전체 이미지 분류. 학습 필요
    │   ├── model2_memo/            # ④ 메모 영역 중심. 학습 필요
    │   └── model3_TrainingFree/    # 학습 없이 재구성·고주파 점수로 판별
    ├── evaluation/     # ⑤ 평가 · 분석
    └── pipeline/       # 실행 입구. 모델 코드는 호출만 함
```

## 모델 3 (`src/models/model3_TrainingFree`)

AeroBlade 재구성 오차, RDD 디바이어싱, WaRPAD를 한 검사기로 묶었습니다. 가짜 사진으로 학습하지 않고, 실제 사진 점수 분포와 비교해 판정합니다. 실행 방법은 해당 폴더의 README를 봅니다.

추가된 파일:

- `src/models/model3_TrainingFree/detect.py`
- `src/models/model3_TrainingFree/requirements.txt`
- `src/models/model3_TrainingFree/README.md`
- `src/models/model3_TrainingFree/detector/__init__.py`
- `src/models/model3_TrainingFree/detector/haar.py`
- `src/models/model3_TrainingFree/detector/images.py`
- `src/models/model3_TrainingFree/detector/pipeline.py`
- `src/models/model3_TrainingFree/detector/rdd.py`
- `src/models/model3_TrainingFree/detector/scores.py`
- `src/models/model3_TrainingFree/detector/warpad.py`
- `src/models/model3_TrainingFree/tests/test_scores.py`

## 환경 설정

Python 3.10 이상. 공통 패키지는 루트 `requirements.txt`입니다. 모델마다 추가로 쓰는 버전은 각 폴더의 `requirements.txt`에 따로 있습니다. 한 환경에 최신 버전으로 덮어쓰지 마세요. 모델 1은 Pillow 13 미만, 모델 2는 Pillow 13과 transformers 5대를 적고 있어 서로 다릅니다.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r src/models/model1_full_image/requirements.txt
```

모델 2와 모델 3은 필요할 때 해당 폴더의 requirements를 따로 설치합니다. CUDA 빌드 PyTorch가 필요하면 그 폴더 README의 설치 명령을 먼저 실행합니다.

이미지는 Git에 올리지 않고 공유 Google Drive에 둡니다. 폴더 구조는 레포의 `data/`와 같습니다.

공유 폴더: https://drive.google.com/drive/folders/1rIGD5RvNu_tpUTF0Ur8osMmysbV56CHe

2026-12-06에 이 폴더의 파일 이름을 세었습니다. 이미지 파일은 13,634개이고, jpg 4,558개, png 9,076개입니다. 마스크 3,091개를 빼면 사진으로 볼 파일은 10,543개입니다. `processed`는 같은 사진을 후처리한 파일이라 원본과 따로 세었습니다. `external`과 `발표연습영상`에서는 이미지 파일을 찾지 못했고, 영상 1개(`.mov`)와 csv, json은 사진 수에 넣지 않았습니다.

| 폴더 | 이미지 수 |
|---|---|
| `real` | 720. 촬영자 6명. 119장 2폴더, 120장 3폴더, 122장 1폴더 |
| `fake/A` | 2,880 |
| `fake/A_qwen` | 589 |
| `fake/A_qwen_2` | 360 |
| `fake/B` | 989 |
| `fake/C` | 360 |
| `fake/masks` | 3,091. 마스크 파일이라 사진 장수에서 제외 |
| `processed/test_kakao` | 2,094 |
| `processed/test_resize` | 2,094 |
| `processed/test_recapture` | 33 |
| `agent/ChatGPT` | 76 |
| `agent/FluxContext` | 108 |
| `agent/Seedream` | 150 |
| `agent/nanobanana` | 90 |

이미지 위치는 환경 변수 `CVTP_DATA_ROOT`입니다. PC용 Google Drive로 위 폴더를 동기화한 뒤, `real/`과 `fake/`가 들어 있는 경로를 지정합니다. 지정하지 않으면 레포의 `data/`를 봅니다. CSV(`data/splits/`, `metadata/`)는 항상 레포 안을 사용합니다.

```powershell
$env:CVTP_DATA_ROOT = "동기화한 드라이브 폴더 경로"
```

Colab에서는 공유 폴더를 드라이브에 연결한 뒤 같은 변수를 바꿉니다.

```python
import os
os.environ["CVTP_DATA_ROOT"] = "/content/drive/MyDrive/동기화한 폴더"
```

## 실행

처음 볼 명령 목록:

```powershell
python -m src.pipeline commands
```

| 하고 싶은 일 | 명령 |
|---|---|
| 단일·폴더 채점 시도 | `python -m src.pipeline score --image 사진.jpg --model1-checkpoint 체크포인트.pth` |
| 모델 1 학습 / 추론 / 평가 | `python -m src.models.model1_full_image.train`, `predict`, `evaluate` |
| 모델 2 학습 / 평가 | `python -m src.models.model2_memo.train`, `evaluate` |
| 모델 3 기준 저장 후 판정 | `src/models/model3_TrainingFree`에서 `python detect.py calibrate`, `predict` |
| 데이터셋 평가표 | `python -m src.evaluation.run` |
| 후처리와 분할 | `python -m src.preprocess.metadata`, `postprocess`, `split` |

체크포인트나 모델 3의 실제 사진 기준 파일이 없으면 점수를 만들지 않고 오류로 남깁니다. 모델 1 확률(높을수록 가짜)과 모델 3 백분위(높을수록 실제)는 방향이 달라, 평균을 최종 점수로 쓰지 않습니다.

통합 과정과 아직 확인하지 못한 항목은 [docs/INTEGRATION_REPORT.md](docs/INTEGRATION_REPORT.md)에 있습니다.


## 모델 1 (전체 생성 판별)

중고거래 사진이 AI로 생성됐는지 판별합니다. 학습, 평가(CSV), Grad-CAM 히트맵, Gradio 데모 사용법은
[src/models/model1_full_image/README.md](src/models/model1_full_image/README.md)에 있습니다.
개발 과정과 실험 결과는 [DEVELOPMENT_LOG.md](src/models/model1_full_image/DEVELOPMENT_LOG.md)에 있습니다.
팀 데이터 학습 설정은 `configs/model1_team.yaml`입니다.

학습에 쓴 데이터 양이 많아 파라미터와 세부 가중치는 GitHub에 올리지 못했습니다. 그 실험은 로컬 환경에서 실행했고, 결과물은 이 로컬 실험을 바탕으로 만들었습니다.

## 모델 2 (메모 영역)

메모 글자 영역을 잘라 진짜와 가짜를 구분합니다. 학습과 평가에는 체크포인트와 박스 정보가 필요합니다. 사용법은 [src/models/model2_memo/README.md](src/models/model2_memo/README.md), 설정은 `configs/model2_memo.yaml`입니다.
