# 01_Preprocessing

PPMI 원본 DICOM을 주논문이 서술한 6단계 전처리(뇌 추출, N4 bias correction, MNI152 정합, 강도 정규화, 56³ 리사이즈)로 변환하는 코드와 결과물입니다.

## 구성

| 경로 | 내용 |
|---|---|
| `data_0713.csv` | 최종 303명 코호트 마스터 목록. `sample_id, Subject, Image Data ID, Group, label, Sex, Age, Visit, Description, Acq Date, raw_dicom_dir, dicom_file_count` |
| `scripts/run_staged_preprocessing.py`, `scripts/preparing.py` | **원본(baseline) 파이프라인**. 주논문 Methods 서술 순서를 그대로 따름(BET→N4→FLIRT+MNI152 정합→z-score 정규화→56³ 리사이즈). 산출물은 `past/전처리_0713/`(6.7GB, 용량 문제로 저장소 미포함 — `.gitignore` 참고) |
| `scripts/preparing_ref21order_v1.py` | **현재 채택된(adopted) 파이프라인** — `03_Model_Training`의 학습 스크립트들이 기본값으로 쓰는 입력(`전처리_ref21order_v1/`)을 만듭니다. BET→ANTsPy 정합(PD25 아틀라스)→min-max 정규화→56³ 리사이즈(N4 기본 비활성). 원본보다 실측 성능이 더 좋아 채택됨 — 근거는 `devnotes/전처리_ref21order_v1_상세기록.md`, `devnotes/전처리_변형_종합비교.md` 참고 |
| `전처리_ref21order_v1/` | 위 채택된 파이프라인의 산출물(303개 `.nii.gz`). 역시 용량 문제로 저장소 미포함 |
| `scripts/brainprep_pipeline.py` | 원본 파이프라인의 단계별 함수 구현(BET/N4/FLIRT/정규화/리사이즈) |
| `scripts/qc_check.py` | 전처리 결과 QC 도구 (수치 검사 + 컨택트시트 시각 검사 + 문제 단계 자동 추적) |
| `past/로그_QC_0713/` | 원본 파이프라인의 QC 로그 및 이슈 트래커 (`303_이슈트래커_및_최종명단.xlsx` 등) |
| `past/전처리_0713_개별파라미터조정.md` | 3건의 QC 문제 케이스(sub-4126, sub-40893, sub-71093)에 적용한 파라미터 조정 내역과 근거 |
| `devnotes/PPMI_작업리스트.txt` | 재실행 과정 메모 |

## 코호트 구성

Control 110 / Prodromal 58 / PD 135 = 303명, 전원 Baseline 방문, T2 계열 시퀀스. 주논문이 보고한 그룹 구성과 정확히 일치합니다.

## 원본 데이터 위치

`data_0713.csv`의 `raw_dicom_dir` 컬럼은 `../00_RawData/303_1713/303_0713_dataset/data/PPMI/...`를 가리킵니다. 원본 DICOM 자체는 용량 문제로 이 저장소에 포함되지 않았으므로, 처음부터 재실행하려면 `00_RawData/README.md`를 참고해 원본을 먼저 준비해야 합니다.

## 재실행 방법

**현재 채택된 파이프라인** (대부분의 경우 이쪽을 사용하세요 — `03_Model_Training`의
학습 스크립트들이 기본값으로 이 출력을 기대합니다):

```bash
python scripts/preparing_ref21order_v1.py \
  --from-nifti-dir past/전처리_0713/01_raw_nifti \
  --output-dir 전처리_ref21order_v1 \
  --atlas-path <MNIPD25-T1MPRAGE-template-1mm.nii.gz 경로>
```

**원본(baseline) 파이프라인** (논문 Methods 서술을 그대로 따른 버전, 참고/비교용):

```bash
python scripts/run_staged_preprocessing.py \
  --data-csv data_0713.csv \
  --output-root past/전처리_0713 \
  --mni-template <MNI152 템플릿 경로> \
  --preparing-path scripts/preparing.py
```

이미 존재하는 단계 출력은 건너뛰므로(`--overwrite` 미지정 시) 중단된 지점부터 이어서 실행됩니다.

## 알려진 배포 관행

주논문 자체 인용(ref.31=Smith 2002)에 따라 뇌 추출은 FSL BET을 사용했습니다. 논문에 미기재된 세부값(stride/padding 등)은 최상위 `PREPROCESSING_DEVIATIONS.md`에 근거와 함께 기록되어 있습니다.
