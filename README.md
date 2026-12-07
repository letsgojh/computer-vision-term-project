<div align="center">

# 🔍 인증샷 진위 판별

### Computer Vision Term Project

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
[![Dataset](https://img.shields.io/badge/Images-Google_Drive-34A853?style=for-the-badge&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1rIGD5RvNu_tpUTF0Ur8osMmysbV56CHe)

<br/>

**Real Photo · Fake A · Fake B · Fake C**
중고거래 인증샷이 실제 촬영인지, 생성형 AI로 만들거나 고친 것인지 판별하는 시스템

</div>

---

## 📌 Overview

본 프로젝트는 컴퓨터 비전 과목 팀 프로젝트로 만든
**중고거래 인증샷 진위 판별 시스템**입니다.

인증샷은 물건과 함께 날짜·닉네임을 손으로 적은 메모가 들어간 사진입니다.
이 사진이 카메라로 찍은 것인지, 메모나 제품만 고쳐졌는지, 처음부터 생성됐는지를 구분합니다.

사진은 공유 드라이브에 두고, 레포에는 생성·후처리·모델·평가 코드를 둡니다.
모델 1과 모델 2는 학습이 필요하고, 모델 3은 가짜 사진으로 학습하지 않습니다.

---

## 🎥 Demo Preview

<p align="center">
  <img src="docs/demo.gif" width="850" alt="팀 시연 영상">
</p>
<p align="center">
  <b>촬영 → 가짜 생성 → 탐지 모델 → 평가</b><br/>
  팀 시연 영상. GitHub README는 mp4를 재생하지 않아서 GIF로 보여 줍니다.<br/>
  원본 영상은 <a href="docs/demo.mp4">docs/demo.mp4</a>입니다.
</p>

---

## 🧭 Table of Contents

* [Overview](#-overview)
* [Key Features](#-key-features)
* [System Architecture](#-system-architecture)
* [Component Overview](#-component-overview)
* [Dataset](#-dataset)
* [Tech Stack](#-tech-stack)
* [Project Structure](#-project-structure)
* [Setup](#-setup)
* [Run](#-run)
* [Test](#-test)
* [Team](#-team)
* [Summary](#-summary)

---

## ✨ Key Features

인증샷이 카메라로 찍힌 것인지, 일부만 고쳐진 것인지, 처음부터 생성된 것인지를 데이터셋과 탐지 모델로 나눕니다.

### 데이터셋

| | 무엇을 담는지 |
| ----- | --- |
| 진짜 촬영 | 물건과 날짜·닉네임 손글씨 메모가 함께 있는 인증샷입니다. 촬영자별로 모아 둡니다. |
| 가짜 A | 진짜 사진에서 메모 글씨 영역만 인페인팅한 이미지입니다. 물건과 배경은 원본을 유지합니다. |
| 가짜 B | 진짜 사진에서 제품 영역만 인페인팅한 이미지입니다. 메모는 손글씨 그대로 둡니다. |
| 가짜 C | 인증샷 형태를 텍스트로부터 처음부터 생성한 이미지입니다. 대응되는 원본 사진이 없습니다. |
| 후처리 | 같은 사진을 원본, 카카오톡 압축, 리사이즈, 재촬영으로 다시 저장한 세트입니다. 배포된 뒤의 화질 차이를 보기 위한 데이터입니다. |

### 탐지 모델

| | 어떻게 판별하는가 |
| ---- | --- |
| 모델 1 | 사진 전체를 봅니다. 처음부터 생성된 사진은 CLIP으로, 일부만 고친 사진은 원본 해상도 타일로 점수화합니다. 학습된 가중치가 필요합니다. |
| 모델 2 | 메모 글자 영역만 잘라 진짜 손글씨와 고쳐진 글씨를 구분합니다. 박스와 학습된 가중치가 필요합니다. |
| 모델 3 | 가짜 사진으로 학습하지 않습니다. 재구성 오차와 고주파 흔적을 실제 사진 점수 분포와 비교합니다. |

### 평가

| | 무엇을 보는가 |
| --- | --- |
| 📊 유형별 성능 | 가짜를 양성으로 두고, 유형 A·B·C와 후처리 조건마다 정확도, 정밀도, 재현율, F1, AUC를 나눕니다. |

---

## 🏗️ System Architecture

진짜 촬영, 가짜 생성, 후처리는 서로 이어지는 단계가 아니라 각각 데이터셋입니다. 세 데이터셋이 모델 1, 모델 2, 모델 3에 한 번씩 들어갑니다.

```mermaid
flowchart LR
    R[진짜 촬영]
    G[가짜 생성<br/>A · B · C]
    P[후처리<br/>original / kakao / resize / recapture]
    M1[모델 1]
    M2[모델 2]
    M3[모델 3]

    R --> M1
    R --> M2
    R --> M3
    G --> M1
    G --> M2
    G --> M3
    P --> M1
    P --> M2
    P --> M3

    M1 --> E[평가]
    M2 --> E
    M3 --> E
```

모델 1의 가짜 확률은 높을수록 가짜입니다. 모델 3의 백분위는 높을수록 실제에 가깝습니다. 방향이 다르므로 두 점수를 평균 내어 최종 점수로 쓰지 않습니다.

### 모델 1 — CLIP과 v6

최종 판정은 `app/model1_demo.py`에서 두 결과 중 더 심각한 쪽입니다. CLIP은 `clip_detector.py`, 부분 편집은 `local_detector.py`와 `configs/model1_local_native_v6.yaml`을 따릅니다.

```mermaid
flowchart TB
    IMG[입력 사진]
    IMG --> CLIP
    IMG --> V6

    subgraph CLIP[전체 생성]
        C1[짧은 변을 224로 축소] --> C2[가운데와 긴 변 양끝 224 크롭]
        C2 --> C3[CLIP ViT-L/14 고정]
        C3 --> C4[임베딩 L2 정규화]
        C4 --> C5[선형 분류기 1로짓]
        C5 --> C6[세 로짓 평균 후 시그모이드]
    end

    subgraph V6[부분 편집]
        V1[원본 해상도 유지] --> V2[256 타일로 분할]
        V2 --> V3[EfficientNet-B0]
        V3 --> V4[타일 로짓의 최댓값]
    end

    C6 --> OUT[더 심각한 판정]
    V4 --> OUT
```

### 모델 2 — 메모 크롭 분류

메모 위치는 `locate.py`의 Grounding DINO 또는 수동 박스입니다. 크롭과 분류는 `dataset.py`, `model.py`, `configs/model2_memo.yaml`을 따릅니다.

```mermaid
flowchart TB
    IMG[입력 사진] --> FIND{메모 박스}
    FIND -->|탐지| DINO[Grounding DINO<br/>손글씨 노트 질의]
    FIND -->|있으면| MANUAL[수동 박스]
    DINO --> CROP[여백을 두고 크롭]
    MANUAL --> CROP
    CROP --> PAD[384 정사각으로 맞춤]
    PAD --> NET[EfficientNet-B0<br/>전역 평균 풀링]
    NET --> LOGIT[가짜 로짓 1개]
    LOGIT --> PROB[시그모이드]
```

### 모델 3 — 재구성 오차와 고주파

기본 설정은 `detector/pipeline.py`의 `use_latent=False`, `use_warpad=True`입니다. 잠재 디바이어싱은 켜져 있을 때만 백분위에 들어갑니다.

```mermaid
flowchart TB
    IMG[입력 사진]
    IMG --> VAE[SD1.5 VAE로 재구성]
    VAE --> LPIPS[VGG LPIPS]
    LPIPS --> SIMG[S_image<br/>원본, 저역통과, 90도 회전]
    IMG --> DINO[DINOv2-base<br/>변 448]
    DINO --> PATCH[224 패치]
    PATCH --> HAAR[Haar 고주파 제거]
    HAAR --> WARP[CLS 코사인 유사도]
    SIMG --> REF[실제 사진 점수 분포와 백분위]
    WARP --> REF
    REF --> FUSE[구한 백분위의 평균]
    FUSE --> VERDICT[5% 미만 AI 의심<br/>20% 미만 애매<br/>그 외 실제에 가까움]
```

---

## 🧩 Component Overview

| 🧠 모델 1 | 🔤 모델 2 | 🧪 모델 3 |
| --- | --- | --- |
| **전체 이미지 분류** | **메모 영역 분류** | **학습 없는 판별** |
| CLIP과 부분 편집 판별기로 사진 전체를 봅니다. 학습에 쓴 데이터와 세부 가중치가 커 GitHub에 올리지 못했고, 실험과 결과물은 로컬 환경에서 만들었습니다. | 메모 박스를 찾아 자른 뒤 분류합니다. 체크포인트와 박스 정보가 있어야 평가할 수 있습니다. | AeroBlade 재구성 오차, RDD, WaRPAD를 묶습니다. 가짜로 학습하지 않고 실제 사진 기준 분포와 비교합니다. |

### 🧠 모델 1

| 항목 | 내용 |
| --- | --- |
| 코드 | [src/models/model1_full_image/README.md](src/models/model1_full_image/README.md) |
| 실험 기록 | [DEVELOPMENT_LOG.md](src/models/model1_full_image/DEVELOPMENT_LOG.md) |
| 팀 설정 | `configs/model1_team.yaml` |
| 실행 | `python -m src.models.model1_full_image.train`, `predict`, `evaluate` |
| 가중치 | 학습량이 많아 파라미터와 세부 가중치는 저장소에 없습니다. 로컬에서 실험했고, 그 결과로 결과물을 만들었습니다. |

### 🔤 모델 2

| 항목 | 내용 |
| --- | --- |
| 코드 | [src/models/model2_memo/README.md](src/models/model2_memo/README.md) |
| 설정 | `configs/model2_memo.yaml` |
| 실행 | `python -m src.models.model2_memo.train`, `evaluate` |
| 입력 | 체크포인트, 메모 박스, 배치 메타데이터. 사진 파일 하나만으로는 점수를 만들지 않습니다. |

### 🧪 모델 3

| 항목 | 내용 |
| --- | --- |
| 코드 | [src/models/model3_TrainingFree/README.md](src/models/model3_TrainingFree/README.md) |
| 실행 위치 | `src/models/model3_TrainingFree` |
| 실행 | `python detect.py calibrate`, `predict` |
| 판정 | 백분위 5% 미만은 AI 의심, 5–20%는 애매, 20% 이상은 실제에 가깝습니다. |

### ✏️ 생성 · 후처리 · 평가

| 단계 | 하는 일 | 위치 |
| ----------- | --- | --- |
| 가짜 A | 메모 영역을 고칩니다. | `src/generation`, `metadata/fake_mapping_A.csv` |
| 가짜 B | 제품 영역을 고칩니다. SDXL과 Qwen 결과를 함께 둡니다. | `metadata/fake_mapping_B.csv`, `metadata/fake_mapping_B_qwen.csv` |
| 가짜 C | 텍스트로 이미지를 만듭니다. | `metadata/fake_mapping_C.csv` |
| 후처리 · split | 압축, 리사이즈, 재촬영과 데이터 분할을 만듭니다. | `src/preprocess` |
| 평가 | 예측 CSV로 유형·후처리 표를 만듭니다. 가짜가 양성입니다. | `src/evaluation` |
| 실행 입구 | 위 진입점을 한곳에서 안내하고, 가중치가 없으면 점수를 만들지 않습니다. | `python -m src.pipeline` |

---

## 📂 Dataset

이미지는 Git에 올리지 않습니다. 폴더 구조는 레포의 `data/`와 같고, 파일은 공유 드라이브에 있습니다.

공유 폴더: https://drive.google.com/drive/folders/1rIGD5RvNu_tpUTF0Ur8osMmysbV56CHe

2026-12-06에 파일 이름을 세었습니다. 이미지 파일은 13,634개이고 jpg 4,558개, png 9,076개입니다. 마스크 3,091개를 빼면 사진으로 볼 파일은 10,543개입니다. `processed`는 같은 사진을 후처리한 파일이라 원본과 따로 세었습니다.

| 폴더 | 이미지 수 |
| --- | --- |
| `real` | 720. 촬영자 6명. 119장 2폴더, 120장 3폴더, 122장 1폴더 |
| `fake/A` | 2,880 |
| `fake/A_qwen` | 589 |
| `fake/A_qwen_2` | 360 |
| `fake/B` | 989 |
| `fake/C` | 360 |
| `fake/masks` | 3,091. 마스크라 사진 수에서 제외 |
| `processed/test_kakao` | 2,094 |
| `processed/test_resize` | 2,094 |
| `processed/test_recapture` | 33 |
| `agent/ChatGPT` | 76 |
| `agent/FluxContext` | 108 |
| `agent/Seedream` | 150 |
| `agent/nanobanana` | 90 |

`external`과 `발표연습영상`에서는 이미지 파일을 찾지 못했습니다. 영상 1개와 csv, json은 사진 수에 넣지 않았습니다.

PC용 Google Drive로 위 폴더를 동기화한 뒤, `real/`과 `fake/`가 들어 있는 경로를 지정합니다. CSV는 항상 레포 안을 사용합니다.

```powershell
$env:CVTP_DATA_ROOT = "동기화한 드라이브 폴더 경로"
```

```python
import os
os.environ["CVTP_DATA_ROOT"] = "/content/drive/MyDrive/동기화한 폴더"
```

파일명과 CSV 형식은 [docs/data_contract.md](docs/data_contract.md)를 따릅니다.

---

## 🛠️ Tech Stack

| 항목 | 사용 |
| --- | --- |
| Language | Python 3.10 이상 |
| Deep Learning | PyTorch, torchvision, timm |
| Generation | Diffusers, Transformers |
| Image | OpenCV, Pillow, NumPy |
| Evaluation | scikit-learn |
| Config | PyYAML |

모델마다 라이브러리 범위가 다릅니다. 한 환경에 최신 버전으로 덮어쓰지 않습니다. 모델 1은 Pillow 13 미만, 모델 2는 Pillow 13과 transformers 5대를 사용합니다. 필요할 때 해당 폴더의 `requirements.txt`를 따로 설치합니다.

---

## 📁 Project Structure

```text
.
├── configs/                         # 학습·생성 설정
├── data/                            # 이미지 폴더 구조. 파일은 드라이브
├── docs/
│   ├── data_contract.md
│   ├── branch_strategy.md
│   ├── INTEGRATION_REPORT.md
│   └── demo.mp4                     # 시연 영상
├── metadata/                        # 대응표, 물건 목록
├── notebooks/
├── outputs/                         # 체크포인트·예측·결과. Git 제외
└── src/
    ├── common/
    ├── generation/
    ├── preprocess/
    ├── models/
    │   ├── model1_full_image/
    │   ├── model2_memo/
    │   └── model3_TrainingFree/
    ├── evaluation/
    └── pipeline/
```

역할 분담과 주차별 체크리스트는 [Issue #1](https://github.com/letsgojh/computer-vision-term-project/issues/1), 브랜치 규칙은 [docs/branch_strategy.md](docs/branch_strategy.md)에 있습니다.

---

## ⚙️ Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r src/models/model1_full_image/requirements.txt
```

모델 2와 모델 3은 실행 전에 각 폴더 README의 설치 명령을 사용합니다. CUDA 빌드 PyTorch가 필요하면 그 명령을 먼저 실행합니다.

---

## 🚀 Run

명령 목록:

```powershell
python -m src.pipeline commands
```

| 하고 싶은 일 | 명령 |
| --- | --- |
| 단일·폴더 채점 | `python -m src.pipeline score --image 사진.jpg --model1-checkpoint 체크포인트.pth` |
| 모델 1 학습 / 추론 / 평가 | `python -m src.models.model1_full_image.train`, `predict`, `evaluate` |
| 모델 2 학습 / 평가 | `python -m src.models.model2_memo.train`, `evaluate` |
| 모델 3 기준 저장 후 판정 | `src/models/model3_TrainingFree`에서 `python detect.py calibrate`, `predict` |
| 데이터셋 평가표 | `python -m src.evaluation.run` |
| 후처리와 분할 | `python -m src.preprocess.metadata`, `postprocess`, `split` |

체크포인트나 모델 3의 실제 사진 기준 파일이 없으면 점수를 만들지 않고 오류로 남깁니다.

통합 과정과 아직 확인하지 못한 항목은 [docs/INTEGRATION_REPORT.md](docs/INTEGRATION_REPORT.md)에 있습니다.

---

## 🧪 Test

```powershell
python -m pytest tests/test_preprocess.py tests/test_integration.py tests/model1 tests/model2 -q
python -m pytest src/models/model3_TrainingFree/tests/test_scores.py -q
```

모델 3 점수식 테스트는 `src/models/model3_TrainingFree`에서 실행합니다. 체크포인트 로딩과 전체 테스트셋 평가는 팀 이미지·가중치가 있는 환경에서만 확인할 수 있습니다.

---

## 👥 Team

| 역할 | 브랜치 |
| --- | --- |
| 모델 1, 전체 이미지 | `feat/GiwonCha-model1` |
| 모델 2, 메모 영역 | `feat/JaehwanYoo-model2` |
| 모델 3, 학습 없는 판별 | `feat/SangYounLee-model3` |
| 평가 · 분석 | `feat/SangyounLee-evaluation` |
| 가짜 A | `feat/GuenYoungKim-generation-a` |
| 가짜 B | `feat/ChangjunLee-generation-b` |
| 가짜 C | `feat/ChangjunLee-generation-c` |
| 후처리 · split | `feat/TaeiKim-preprocess-split` |
| 촬영 가이드 | `feat/TaeiKim-shooting-guide` |

확인용으로 모은 브랜치는 [`feat/SangyounLee-integration`](https://github.com/letsgojh/computer-vision-term-project/tree/feat/SangyounLee-integration)입니다. `main`에는 아직 합치지 않았습니다.

---

## 📊 Summary

| 항목 | 내용 |
| --- | --- |
| 과제 | 인증샷이 실제 촬영인지, AI로 만들거나 고친 것인지 판별 |
| 가짜 유형 | A 메모 수정, B 제품 수정, C 전체 생성 |
| 탐지 | 학습 모델 2개, 학습 없는 모델 1개 |
| 공유 이미지 | 13,634개. 마스크를 빼면 10,543개 |
| 코드 위치 | 통합 브랜치 `feat/SangyounLee-integration` |
| 이미지 위치 | [공유 드라이브](https://drive.google.com/drive/folders/1rIGD5RvNu_tpUTF0Ur8osMmysbV56CHe) |

<div align="center">

### 촬영하고, 가짜를 만들고, 세 모델로 가려 냅니다.

**Real · Fake A · Fake B · Fake C**

</div>
