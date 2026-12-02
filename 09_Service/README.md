# 09_Service — BrainTensor 서비스 화면 프로토타입

NeuroLens 목업 2장(MRI 분석 대시보드 / XAI 분석 리포트)을 참고해 만든 Streamlit
데모입니다. 화면에 나오는 확률·히트맵은 `03_Model_Training/checkpoints`에 저장된
실제 학습 체크포인트로부터 계산한 값이며, 하드코딩된 값이 아닙니다.

## ⚠️ 먼저 알아야 할 것

- 지금까지 체크포인트로 남아있는 것 중 최고 test accuracy는 56.5%대(variant1,
  `03_Model_Training/checkpoints/`, `results/` 참조)로, 논문이 보고한 82~90%에
  크게 못 미칩니다. 클래스 붕괴(recall 0) 문제도 완전히 해결되지 않았습니다.
  이 화면은 **"XAI 파이프라인이 실제로 동작한다"는 것을 보여주는 연구
  프로토타입**이지, 신뢰할 수 있는 진단 도구가 아닙니다. 화면의 disclaimer
  문구는 지우지 마세요.
- 이 앱은 임의의 새 원본 MRI 업로드를 지원하지 않습니다. `01_Preprocessing`이
  이미 전처리(정합·두개골 제거·N4·리사이즈)를 마친 303명 데이터셋에서 환자(샘플)를
  골라 추론하는 방식입니다. 새 원본 파일을 지원하려면 `inference.py`에
  `01_Preprocessing` 파이프라인 호출 단계를 추가해야 합니다.

## 구성 파일

| 파일 | 역할 |
|---|---|
| `gradcam3d.py` | CNN3D 계열 5종(Base/Variant1/Variant1_Untuned/Variant2/Variant3)과 `ResNet3D` 각각에 맞춰 Grad-CAM 대상 레이어를 자동으로 골라 3D Grad-CAM을 계산. `ResNet3D`는 마지막 블록을 쓰면 CAM이 전부 0이 되는 문제가 발견되어 더 앞쪽 블록(block2)을 사용하도록 되어 있음(코드 내 주석 참고) |
| `inference.py` | 체크포인트 로드(CNN3D 계열과 `ResNet3D`는 생성자 시그니처가 달라 분기 처리), 샘플 목록/볼륨 로드, `predict_with_cam()`으로 확률+히트맵 반환 |
| `app.py` | Streamlit 앱 (사이드바에서 체크포인트/환자 선택 → 대시보드/리포트 화면 전환) |

## 실행 방법 (로컬 GPU 환경)

이 저장소의 개발 샌드박스는 torch DLL 문제로 실행 검증을 하지 못했습니다.
`train_ablation.py`와 동일하게 로컬 GPU 머신에서 실행하세요.

```bash
# 1) 체크포인트가 하나도 없다면 먼저 학습 (예: variant1, 약 15~20분)
cd 03_Model_Training
python train_ablation.py --variant variant1
# ResNet3D 체크포인트가 필요하면:
python train_resnet.py

# 2) 앱 의존성 설치 (nibabel/torch/scipy는 이미 설치돼 있다고 가정)
pip install streamlit

# 3) 앱 실행
cd ../09_Service
streamlit run app.py
```

브라우저가 자동으로 열리지 않으면 터미널에 출력되는 `http://localhost:8501`로
접속하세요. 사이드바에서 체크포인트와 환자(샘플)를 고르고 "분석 실행"을 누르면
실제 모델 추론 + Grad-CAM 결과가 두 화면(대시보드/리포트)에 반영됩니다.

## 체크포인트 저장 이력

`train_ablation.py`/`train_resnet.py`는 한동안 best-validation epoch의 가중치를
메모리에만 들고 있다가 평가에 쓰고 버렸습니다(`results/*.json`에는 지표만 저장).
이후 학습 스크립트 마지막에 `03_Model_Training/checkpoints/*.pt` 저장 코드가
추가되어, 현재는 `checkpoints/`에 19개 체크포인트(ablation 각 variant + cnn3d +
resnet3d)가 쌓여 있고 이 앱에서 바로 선택할 수 있습니다. 다만 그 이전에 실행된
일부 `results/*.json`(예: accuracy 60.9%로 기록된 가장 이른 ablation_base 실행)은
가중치 저장 코드 추가 전에 돌린 것이라 대응하는 체크포인트가 없습니다 — 이 앱에서
재현하려면 해당 설정으로 재학습이 필요합니다.
