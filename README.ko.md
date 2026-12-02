# Brain_Tensor — PPMI T2 MRI 기반 파킨슨병 진단 논문 재현

**언어 (Language):** 한국어 (현재 파일) · [English](README.md)

PPMI(Parkinson's Progression Markers Initiative) T2-weighted MRI 데이터를 이용해
3D-CNN·3D-ResNet 특징 추출, CCA 특징 융합, WOA(Whale Optimization Algorithm) 특징
선택, 다중 분류기 평가로 이어지는 논문의 파이프라인을 최대한 동일하게 재현하는
프로젝트입니다. 본 README는 저장소에 실제로 존재하는 코드와 문서만을 근거로
작성되었습니다.

## 목차

- [프로젝트 소개](#프로젝트-소개)
- [프로젝트 목표](#프로젝트-목표)
- [연구 배경](#연구-배경)
- [사용한 논문](#사용한-논문)
- [데이터셋 정보](#데이터셋-정보)
- [프로젝트 구조](#프로젝트-구조)
  - [전처리 (Preprocessing)](#전처리-preprocessing)
  - [Feature Engineering](#feature-engineering)
  - [모델 (Model)](#모델-model)
  - [학습 (Training)](#학습-training)
  - [추론 (Inference)](#추론-inference)
  - [결과 (Result)](#결과-result)
- [논문과 실제 구현의 차이점](#논문과-실제-구현의-차이점)
- [폴더 구조 설명](#폴더-구조-설명)
- [생성되는 결과 파일 설명](#생성되는-결과-파일-설명)
- [Requirements](#requirements)
- [설치 방법](#설치-방법)
- [실행 방법](#실행-방법)
- [프로젝트 Workflow](#프로젝트-workflow)
- [참고 문헌 (References)](#참고-문헌-references)
- [라이선스 (License)](#라이선스-license)

## 프로젝트 소개

이 저장소는 PPMI 코호트의 T2 강조 MRI 303례(Control 110 / Prodromal 58 / PD 135)를
대상으로, 논문에 기술된 전처리·모델링 절차를 재현하는 코드와 문서를 담고 있습니다.
DICOM 원본 변환부터 최종 분류기 평가까지 전 과정이 번호가 매겨진 폴더에 실행 순서
그대로 정리되어 있습니다.

## 프로젝트 목표

- 이 저장소의 raw data만 사용하여 전처리와 모델링을 수행하고, 논문의 실험 결과를
  최대한 동일하게 재현합니다.
- 전처리 실행 순서는 논문 Method를 우선 기준으로 하며, 기존 참고 코드와 다른 경우
  논문을 우선 적용하고 차이점을 기록합니다.
- 모델링도 논문의 실험 설정(데이터 분할, 하이퍼파라미터, 평가 지표)을 최대한
  동일하게 재현하는 것을 목표로 합니다.
- 논문에 명시되지 않아 자체적으로 결정한 모든 값은 반드시 근거를 남깁니다
  (`03_Model_Training/DEVIATIONS.md`).

## 연구 배경

파킨슨병(Parkinson's disease, PD)은 임상 척도만으로는 조기 진단이 어려워, MRI 같은
비침습적 영상 바이오마커를 이용한 보조 진단 연구가 활발합니다. 논문은 T2 강조 MRI에서
3D-CNN과 3D-ResNet 두 개의 딥러닝 백본으로 특징을 각각 추출한 뒤, CCA로 두 특징을
융합하고 WOA로 최적 특징 서브셋을 선택해, 전통적 분류기(SVM/KNN/GB/RF)로 Control /
Prodromal / PD 3-class를 분류하는 하이브리드 파이프라인을 제안합니다. 이 저장소는
해당 파이프라인을 PPMI 공개 데이터로 그대로 재구현하는 것을 목표로 합니다.

## 사용한 논문

> Priyadharshini, S. et al. "Automated Parkinson's disease diagnosis using T2-weighted
> MRI with hybrid deep learning and whale optimization." *Scientific Reports* 14, 23394
> (2024). https://doi.org/10.1038/s41598-024-74405-5

저작권상 논문 원문 PDF는 이 저장소에 포함하지 않습니다. 위 DOI로 원문을 확인하세요.
그 외 인용 문헌 목록은 [`07_Document/README.md`](07_Document/README.md) 참고.

## 데이터셋 정보

| 항목 | 내용 |
|---|---|
| 출처 | PPMI (Parkinson's Progression Markers Initiative) |
| 시퀀스 | T2-weighted MRI (FLAIR 계열 제외) |
| 전체 표본 | 303명 |
| Control | 110명 |
| Prodromal | 58명 |
| Parkinson's disease (PD) | 135명 |
| 최종 영상 규격 | 3D NIfTI(.nii.gz), 56×56×56 voxel, MNI152 정합 |
| 메타데이터 | `01_Preprocessing/data_0713.csv` |

`data_0713.csv`는 `sample_id, Subject, Image Data ID, Group, label, Sex, Age,
Visit, Description, Acq Date, raw_dicom_dir, dicom_file_count` 열로 구성되며,
`label`은 Control=0, Prodromal=1, PD=2 입니다. 원본 DICOM과 전처리 중간/최종 산출물
(`01_Preprocessing/전처리_0713/` 등)은 용량 문제로 `.gitignore`에 의해 이 저장소에는
포함되어 있지 않습니다. 저장소에는 코드·CSV 메타데이터·QC 이미지·문서만 포함됩니다.

## 프로젝트 구조

### 전처리 (Preprocessing)

`01_Preprocessing/`에 위치하며 6단계로 구성됩니다 (논문 Method 순서 우선 적용).

1. DICOM → 3D NIfTI 변환
2. FSL BET 뇌 추출 (두개골 제거)
3. ANTs N4 bias-field correction
4. FSL FLIRT 12-DOF affine, MNI152 표준 공간 정합
5. 0이 아닌 뇌 voxel z-score 정규화 후 [-5, 5] 클리핑
6. 56×56×56 리사이즈

위 6단계는 **원본(baseline) 파이프라인**(`scripts/preparing.py` +
`run_staged_preprocessing.py`, 산출물은 `past/전처리_0713/`) 기준이며, 논문
Methods 서술을 그대로 따릅니다. 실제로 **현재 채택된(adopted) 파이프라인**은
`scripts/preparing_ref21order_v1.py`(산출물 `전처리_ref21order_v1/`)이고,
`03_Model_Training`의 학습 스크립트들이 기본값으로 이걸 씁니다 — PD 특화
아틀라스 기반 ANTsPy 정합 + min-max 정규화를 쓰며, 원본보다 실측 성능이 더
좋아 채택됐습니다. 데이터 분할은 반드시 `Subject` 단위로 먼저 수행한 뒤 train
세트에만 증강을 적용해야 데이터 누출을 막을 수 있습니다. 두 파이프라인의
전체 비교와 정확한 실행 커맨드는 `01_Preprocessing/README.md` 참고.

### Feature Engineering

`04_Feature_Engineering/`에 위치하며 두 단계로 구성됩니다.

- `extract_features.py` — 학습된 Variant3/ResNet 체크포인트에서 FC-1/FC-2/FC-4 raw 출력 추출.
- `cca_feature_fusion.py` — CCA(Canonical Correlation Analysis)로 3D-CNN과
  3D-ResNet의 특징 벡터를 융합. `sklearn.cross_decomposition.CCA` 사용.
- `cca_ridge_J.py` / `build_ensemble_J_cca.py` — 또 다른 CCA 구현체
  (`IndependentPCARCCA`/`RidgeCCA`, 팀원 구현을 이식)와 이를 CNN+ResNet+CCA+WOA
  4개 모델 앙상블로 묶어 서비스용 아티팩트를 한 번에 생성하는 스크립트.
  `cca_feature_fusion.py`와의 관계는
  [`04_Feature_Engineering/README.md`](04_Feature_Engineering/README.md) 참고.
- `woa_feature_selection.py` — WOA(Whale Optimization Algorithm)로 융합된 특징에서
  이진 마스크 기반 최적 서브셋을 선택. Encircling prey, bubble-net(spiral) attack,
  exploration 세 단계를 포함하며 fitness는 `alpha*KNN오류율 + (1-alpha)*선택비율`.
- `run_real_pipeline.py` — 위 단계들을 실제 체크포인트 데이터로 이어붙여 한 번에
  실행, `fused_{train,val,test}.npz` 저장.

### 모델 (Model)

최종 채택된 백본은 `02_Model_Definition/final_cnn.py`(`CNN3D`, `CNN3D_Variant3`의
별칭)와 `final_resnet.py`(`ResNet3D`)에 정의되어 있습니다. Ablation 변형들
(`CNN3D_Base`, `CNN3D_Variant1`, `CNN3D_Variant1_Untuned`, `CNN3D_Variant2`,
`CNN3D_Variant3`)은 `ablation_models.py`에, 논문 Figure 2를 그대로 재현한 최초
버전은 `cnn3d_figure2.py`에 있습니다.

| 모델 | 구조 요약 | 출력 특징 |
|---|---|---|
| `CNN3D` (Model-1, 3D-CNN) | conv 7층(32→64→128→256→512→1024→512→256) + MaxPool 3회 + BatchNorm 3회, FC-1/FC-2 각 1000 | FV-3 (concat, 2000차원) |
| `ResNet3D` (Model-2, 3D-ResNet) | stem conv 2층(1→32→64) + Residual Block 5개(각 3 Residual Unit, 채널 64→128→256→512→512) + AdaptiveAvgPool, FC-4 | FC-4 (1000차원) |

두 백본의 특징을 CCA로 융합하면 Model-3(without optimization), WOA로 최적화하면
Model-4(with optimization)가 되며, 이 두 모델을 SVM/KNN/GB/RF로 분류·평가합니다
(`05_Model_Evaluation/ml_classifiers_kfold_eval.py`).

### 학습 (Training)

`03_Model_Training/`에 위치합니다.

- `dataset.py` — `PPMIT2Dataset`(56³ NIfTI 로더), `augment_volume_3d`(회전/flip/스케일/노이즈
  증강, train 세트 전용), `get_holdout_split`(70/15/15 피험자 단위 분할, 3D-CNN/3D-ResNet
  자체 학습용), `get_kfold_splits`(k=5/10/15 피험자 단위 stratified k-fold, Model-3/4 평가용).
- `train_cnn3d.py` / `train_resnet.py` / `train_ablation.py` — 백본 학습(LR=0.001 / 0.0001)
  → 특징 추출(FV-3, FC-4) → CCA 융합 → WOA 최적화 → k-fold(5/10/15) 평가까지 수행합니다.
  Optimizer=Adam, weight_decay=0.0001, Epoch=30(논문 Table 5). 배치는
  `--effective_batch_size`(기본 64, Table 3 Study2 Variant3 확인값)를
  `--batch_size`(기본 8, GPU에 실제로 올라가는 물리 배치)와 gradient accumulation으로
  재현합니다(예: 물리 8 × 누적 8회 = 유효 64).
- `checkpoints/` — 학습된 가중치 저장 위치(`.gitignore` 대상), `reports/`, `results/` —
  학습·평가 결과 저장 위치.

### 추론 (Inference)

`09_Service/inference.py`가 전처리 완료된 56³ 볼륨을 입력받아 추론을 수행하며,
CNN3D 계열과 `ResNet3D` 체크포인트를 둘 다 로드할 수 있습니다(생성자 시그니처가
달라 별도 분기 처리). `09_Service/gradcam3d.py`는 설명가능성(XAI)을 위한 3D
Grad-CAM을 제공하며, 모델 클래스별로 대상 레이어를 자동 선택합니다 — `ResNet3D`의
경우 마지막 Residual Block을 쓰면 CAM이 전부 0으로 나오는 문제가 검증 과정에서
발견되어, 더 앞쪽 블록을 사용하도록 되어 있습니다(자세한 검증 내용은
`gradcam3d.py`의 주석 참고).

모델 평가 자체는 k-fold 교차검증으로 수행되며, `05_Model_Evaluation/ml_classifiers_kfold_eval.py`의
`kfold_evaluate()`가 각 fold마다 분류기를 학습(`fit`)한 직후 곧바로 해당 fold의
테스트 데이터에 추론(`predict`)하고 지표를 계산합니다.

### 결과 (Result)

`03_Model_Training/results/`, `03_Model_Training/reports/`에 학습·평가 실행 결과
(JSON, 성능표 등)가 저장됩니다.

## 논문과 실제 구현의 차이점

**주의**: 아래 표는 GPU 학습을 실행해서 나온 "성능 결과 비교"가 아니라, 코드를 작성하는
시점에 이미 확정된 "설계값 비교"입니다. 논문이 값을 명시하지 않은 항목은 코드 작성 시
프로젝트가 자체적으로 값을 정해야 했고, 그 결정과 근거를 `03_Model_Training/DEVIATIONS.md`에
전부 기록해 두었습니다. 아래는 그중 주요 항목만 요약한 것이며, **"논문" 열은 논문
원문에 쓰인 내용**, **"실제 구현" 열은 이 저장소의 코드(`final_cnn.py`, `final_resnet.py`, `dataset.py` 등)에
실제로 작성된 값**입니다.

| 구성 요소 | 항목 | 논문 (원문 내용) | 실제 구현 (코드에 작성된 값) | 차이가 발생한 이유 |
|---|---|---|---|---|
| 3D-CNN | Conv Stride/Padding | 값 자체가 없음 (수치 미기재) | stride=1, padding=1 (SAME) | Figure 2의 단계별 출력 크기가 pool 전까지 불변으로 표기되어, 이를 만족하는 유일한 표준 조합을 채택 |
| 3D-CNN | Flatten 차원 | 12544로 명시하나, 직전 conv 출력(7×7×7×256=87808)과 산술이 맞지 않음 | AdaptiveAvgPool3d로 depth축만 1로 축소 → 7×7×256=12544 | 논문에 적힌 최종 수치(12544)를 재현 목표로 우선 채택 |
| 3D-CNN | FV-3 결합 방식 | 본문 Eq.2는 elementwise max(결과 1000차원)로 서술하나, Figure 1 라벨은 "FV-3 ×2000" | concatenation으로 결합(2000차원) | 최종 차원이 Figure 1의 2000과 일치하려면 concatenation이어야 함 |
| 3D-ResNet | 채널 폭(필터 수) | Figure 3에 수치가 전혀 없음 | 64→128→256→512→512 | 논문에 근거가 없어 표준 ResNet 채널 더블링 관행을 자체 적용 |
| CCA | 성분 개수(n_components) | 수치 미기재 | `min(n_samples-1, 100)` | 학습 샘플 수·두 특징 차원(2000, 1000)에 안전하게 맞춘 자체 결정 |
| WOA | fitness 가중치 alpha | 수치 미기재 | 0.99 | WOA 특징선택 문헌에서 흔히 쓰는 값(정확도에 절대 가중치) |
| 분류기 | SVM/KNN/GB/RF 하이퍼파라미터 | 전혀 언급 없음 | scikit-learn 기본값 | 논문에 근거가 없어 라이브러리 기본값을 그대로 사용 |
| 학습 | 3D-CNN 배치 크기 | **명시됨**: Table 3(Study 2, Variant 3, 3D-CNN 최고 성능 Accuracy 93.41%)가 Batch=64 사용 | 유효 배치 64 (물리 배치 8 × gradient accumulation 8회) | 56³ 입력에 채널 최대 1024까지 쓰는 구조라 배치 64를 그대로 GPU에 올리면 VRAM이 크게 부족할 수 있어, 물리 배치를 낮추고 누적으로 논문과 동일한 유효 배치를 재현 |
| 학습 | Grid Search 재실행 여부 | Grid Search로 최적 설정을 찾았다고 서술 | 그리드 서치를 다시 돌리지 않고, 논문이 보고한 최종 채택값(Adam, LR 0.001/0.0001)을 직접 사용 | 그리드 서치 전체 재실행은 계산 비용이 지나치게 크고, 논문이 이미 찾아낸 최적값을 재현하는 것이 프로젝트 목표에 부합 |

전처리 단계별 비교는 `07_Document/전처리비교_논문_vs_실제.xlsx`, 전체 파이프라인
비교는 `07_Document/파이프라인비교_논문_vs_실제.xlsx`에 정리되어 있습니다.

> 참고: 위 표는 어디까지나 "코드에 무엇을 작성했는가"의 비교입니다. "그 코드를 실제
> GPU로 학습시켰을 때 논문과 같은 정확도가 나오는가"는 `03_Model_Training/results/`,
> `03_Model_Training/reports/`에서 확인할 수 있습니다.

## 폴더 구조 설명

```
BRAINTENSOR/
├── 00_RawData/              원본 데이터 안내 (실제 원본은 저장소 미포함)
├── 01_Preprocessing/        전처리 6단계 코드·로그·메타데이터 CSV, past/(이전 버전 아카이브)
├── 02_Model_Definition/     3D-CNN, 3D-ResNet 구조 정의 (final_cnn.py, final_resnet.py)
├── 03_Model_Training/       데이터 분할·증강, 학습 오케스트레이션, 검증 문서
├── 04_Feature_Engineering/  CCA 융합, WOA 특징 선택
├── 05_Model_Evaluation/     SVM/KNN/GB/RF 학습·추론·k-fold 평가
├── 07_Document/             논문 인용, 비교 문서, 아키텍처 분석
├── 08_Visualization/        전처리 QC 시각자료
└── 09_Service/              Streamlit 추론 서비스
```

폴더 번호는 실제 실행 순서(00→09)에 맞춰 부여되어 있습니다. `02_Model_Definition`과
`03_Model_Training`을 분리한 이유는 "구조 정의"(재사용해도 바뀌지 않는 코드)와
"학습 실행"(실행할 때마다 달라지는 로그·체크포인트)을 구분하기 위함입니다.

## 생성되는 결과 파일 설명

| 파일 | 생성 위치/시점 | 내용 |
|---|---|---|
| `preprocessing_log.csv` 등 | 전처리 실행 시 | 303개 표본의 전처리 상태, 오류 메시지, 단계별 처리 시간 |
| `*_manifest_verification*.csv` | 전처리 검증 시 | 최종 리사이즈 결과의 shape·무결성 검증 로그 |
| `03_Model_Training/results/*.json` | 학습/평가 실행 시 | 백본 학습 이력(loss/acc), 특징 shape, WOA 선택 특징 수, k-fold 평가 지표 |
| `checkpoints/*.pt` | 학습 완료 후 | 학습된 3D-CNN/3D-ResNet 가중치 |

## Requirements

### Python 버전

`01_Preprocessing/scripts/requirements.txt` 상단 주석에 명시된 전처리 환경은
**Python 3.12.3** 입니다.

### 전처리 의존성 (`01_Preprocessing/scripts/requirements.txt`)

```
dicom2nifti==2.6.2
nibabel==5.4.2
numpy==2.4.6
pydicom==3.0.2
scipy==1.17.1
```

전처리를 처음부터 재실행하려면 pip 설치가 불가능한 외부 도구도 별도로 설치해야
합니다: **FSL 6.0**(BET, FLIRT), **ANTs 2.6.5**(N4BiasFieldCorrection),
**dcm2niix v1.0.20260416**(DICOM 변환 대체 경로).

### 모델링 의존성 (저장소 루트 `requirements.txt`)

`02_Model_Definition/`~`09_Service/` 코드가 실제로 import하는 라이브러리를 저장소
루트 [`requirements.txt`](requirements.txt)에 고정해뒀습니다.

```
torch==2.6.0      # nn.Conv3d/BatchNorm3d/MaxPool3d, autograd, optim.Adam — CUDA 12.4 빌드로 학습
numpy==2.4.6
scipy==1.17.1     # scipy.ndimage.rotate (증강)
nibabel==5.4.2    # NIfTI 로딩
scikit-learn==1.5.2  # CCA, KNeighborsClassifier, SVC, GradientBoosting/RandomForest, StratifiedKFold
joblib==1.4.2
openpyxl==3.1.5
streamlit>=1.38
```

- **PyTorch**: 실제 학습(CUDA)에는 `torch==2.6.0+cu124`를 사용했습니다
  (`03_Model_Training/devnotes/오류_수정_히스토리.md` 참고). CPU 환경에서의 코드
  동작 검증(스모크 테스트, `DEVIATIONS.md` 7절)에는 PyTorch 1.8.1(CPU 전용)을 쓴
  적이 있으나 이는 검증용일 뿐 학습 전용 버전으로 권장하지 않습니다. 본인 GPU/CUDA
  버전에 맞는 설치 커맨드는 `requirements.txt` 상단 주석을 참고하세요.
- **MONAI, TorchIO, SimpleITK, OpenCV, pandas, matplotlib**: 현재 코드 어디에서도
  import되지 않습니다. 이 저장소는 nibabel(NIfTI 입출력)과 scipy.ndimage(증강)만으로
  전처리 이후 파이프라인을 구현하고 있어, 위 라이브러리들은 설치가 필수는 아닙니다.

### 설치 방법

```bash
git clone https://github.com/yjson0509maymay/BRAINTENSOR.git
cd BRAINTENSOR

python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# 전처리 환경 (raw DICOM부터 재실행할 때만 필요)
pip install -r 01_Preprocessing/scripts/requirements.txt

# 모델링 + 서비스 환경
pip install -r requirements.txt
pip install -r 09_Service/requirements.txt
```

## 실행 방법

1. **데이터 준비**: PPMI 원본 DICOM을 준비하고 `01_Preprocessing/data_0713.csv`의
   `raw_dicom_dir` 열이 실제 경로를 가리키는지 확인합니다.
2. **전처리**: `01_Preprocessing/scripts/run_staged_preprocessing.py`를 실행해
   DICOM→NIfTI→BET→N4→FLIRT→정규화→56³ 리사이즈 6단계를 순서대로 수행합니다.
3. **학습 + Feature Engineering + 추론/평가**:
   ```bash
   python 03_Model_Training/train_cnn3d.py --data-csv 01_Preprocessing/data_0713.csv
   python 03_Model_Training/train_resnet.py --data-csv 01_Preprocessing/data_0713.csv
   python 04_Feature_Engineering/build_ensemble_J_cca.py
   python 05_Model_Evaluation/ml_classifiers_kfold_eval.py
   ```
4. **개별 모듈 단위 확인(선택)**: `dataset.py`, `cca_feature_fusion.py`,
   `woa_feature_selection.py`, `ml_classifiers_kfold_eval.py`는 각각 `__main__` 블록에
   자체 검증 예제를 포함하고 있어 `python <파일명>.py`로 단독 실행해 확인할 수 있습니다.
5. **결과 확인**: 실행이 끝나면 `03_Model_Training/results/`에 백본 학습 이력,
   특징 shape, WOA 선택 특징 수, k-fold 평가 지표(accuracy/precision/recall/f1)가
   저장됩니다.
6. **서비스 실행(선택)**: `streamlit run 09_Service/app.py`로 이 저장소 자체의
   추론 데모 UI를 띄울 수 있습니다.

> **공개 배포 데모에 대한 참고**: https://parkinslens.streamlit.app/ 는 이
> 저장소의 `09_Service/app.py`가 배포된 것이 **아닙니다**. 별도의 자매
> 프로젝트("ParkinsLens", 저장소: `yjson0509maymay/PACScan`)로, 원래
> 해커톤용으로 만든 임상 대시보드 스타일 UI이며, 이 저장소에서 학습된
> 체크포인트와 전처리 스크립트를 가져다 씁니다. 그 링크를 열었을 때 이
> 저장소의 코드와 다르게 보이는 이유입니다.

## 프로젝트 Workflow

```mermaid
flowchart TD
    A[PPMI DICOM 원본] --> B["01 전처리\nDICOM→NIfTI→BET→N4→FLIRT→정규화→56³ 리사이즈"]
    B --> C["56x56x56 NIfTI 303개"]
    C --> D["02/03 3D-CNN 학습\nModel-1, LR=0.001"]
    C --> E["02/03 3D-ResNet 학습\nModel-2, LR=0.0001"]
    D --> F["FV-3 특징 추출\n(FC-1+FC-2 concat, 2000d)"]
    E --> G["FC-4 특징 추출\n(1000d)"]
    F --> H["04 CCA 특징 융합\nModel-3 (without optimization)"]
    G --> H
    H --> I["04 WOA 특징 선택\nModel-4 (with optimization)"]
    H --> J["05 k-fold(5/10/15) 평가\nSVM/KNN/GB/RF"]
    I --> J
    J --> K["결과\nJSON: accuracy/precision/recall/f1"]
    K --> L["09 Streamlit 서비스\n추론 데모"]
```

## 참고 문헌 (References)

- Priyadharshini, S. et al. *Scientific Reports* 14, 23394 (2024).
  https://doi.org/10.1038/s41598-024-74405-5 (주논문, 원문 PDF는 저작권상 미포함)
- `07_Document/README.md` — ref.21/22/23/31을 포함한 전체 인용 문헌 목록 및 출처

## 라이선스 (License)

이 저장소의 코드는 [MIT License](LICENSE)를 따릅니다. 단, 이는 이 저장소에 직접
작성된 코드에만 적용되며 다음은 별도 조건을 따릅니다:
- **PPMI 데이터**: 자체 Data Use Agreement를 따릅니다(PPMI 웹사이트 참고). 이 저장소는
  원본 데이터를 포함하지 않습니다.
- **참조 논문 원문**: 저작권상 PDF를 포함하지 않으며, 위 참고 문헌의 DOI로 확인하세요.

## 추가 제안

README 작성을 위해 저장소를 검토하며 확인한, 개선하면 좋을 부분입니다.

**누락된 문서**
- `CONTRIBUTING.md`, 이슈/PR 템플릿이 없어 팀원 외 협업자가 참여하기 어렵습니다.

**`.gitignore` 개선 사항**
- `*.pth`, `*.pt`(모델 가중치 확장자)와 `*.json`(결과 파일, 원한다면) 패턴을
  명시적으로 추가해두면 대용량/개인 결과 파일이 실수로 커밋되는 일을 막을 수
  있습니다.

**폴더 구조 개선 사항**
- `02_Model_Definition`~`05_Model_Evaluation`이 서로 다른 폴더에 있어 `sys.path`를
  코드에서 직접 조작해 임포트합니다. 장기적으로는 이 폴더들을 하나의 Python
  패키지(예: `src/brain_tensor/`)로 묶고 `pip install -e .`로 설치하는 형태가
  임포트 안정성 측면에서 더 견고합니다.

**GitHub 공개용으로 개선하면 좋을 부분**
- PPMI 데이터는 자체 신청 절차가 필요한 통제 데이터이므로, README에 "이 데이터를
  얻으려면 PPMI(ppmi-info.org)에 별도로 데이터 사용 신청을 해야 한다"는 안내를
  추가하면 외부 방문자의 혼선을 줄일 수 있습니다.
