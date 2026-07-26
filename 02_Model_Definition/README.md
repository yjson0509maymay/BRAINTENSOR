# 02_Model_Definition

주논문 Figure 2/3에 명시된 3D-CNN(Model-1), 3D-ResNet(Model-2) 아키텍처 재구현입니다.
학습 로직은 없고 `nn.Module` 클래스 정의만 있습니다 - 실제 학습은 `03_Model_Training`.

## 3D-CNN 파이프라인 단계 (2026-07-26 정리)

3D-CNN은 이 프로젝트에서 두 단계를 거쳐 최종 구조가 확정됐습니다. 어떤 클래스가
최종 모델인지 헷갈리지 않도록 아래처럼 정리합니다.

```
1차 모델(Stage 1)                    2차/최종 확정 모델(Stage 2)
CNN3D_Figure2Legacy                  CNN3D_Variant3
(models.py, Figure2 다이어그램        (ablation_models.py, Table3 Study2
 문자 그대로 재현)                     그리드서치 확정 구성 재현)
        │                                    │
        │                                    ▼
        │                          models.py의 CNN3D = 이 클래스의 별칭
        │                          ("최종 모델을 담는 파일" 요구사항 반영)
        ▼                                    ▼
train_cnn3d.py로 학습                train_ablation.py --variant variant3 로 학습
(참고용, 논문 비교 목표치 없음)         (현재 확정 체크포인트:
                                      checkpoints/ablation_variant3_20260726_035445_acc50.0.pt)
```

**왜 파일명에 `01_`/`02_`/`final_`을 안 붙였는가**: Python은 숫자로 시작하는 모듈명을
`import`할 수 없어서(`import 01_models`는 문법 오류), 파일명 대신 **클래스명**으로
단계를 표시합니다 — `CNN3D_Figure2Legacy`(1차) vs `CNN3D_Variant3`/`CNN3D`(최종).

## 구성

| 파일 | 내용 |
|---|---|
| `ablation_models.py` | Table 3 ablation 4종 전부 구현: `CNN3D_Base`(8계층), `CNN3D_Variant1`(9계층), `CNN3D_Variant1_Untuned`(Study1 튜닝전 재현용), `CNN3D_Variant2`(17계층), **`CNN3D_Variant3`(24계층, **최종 확정 모델**, Table3 Study2 그리드서치 결과 재현)** |
| `models.py` | `CNN3D_Figure2Legacy`(1차 모델, Figure2 다이어그램을 직접 재현 - 채널 32→64→128→256→512→1024→512→256, FC-1/FC-2 각 1000차원 → concat 2000차원) / **`CNN3D`(= `CNN3D_Variant3`의 별칭, 최종 모델)** / `ResNet3D`(15계층 = Residual Block 5개×3유닛, FC-4 1000차원, Variant3 논의와 무관한 별개 모델) |

**클래스 본체는 각 파일에 하나씩만 존재**합니다 — `models.py`의 `CNN3D`는 `ablation_models.py`의
`CNN3D_Variant3`를 import해서 이름만 다시 노출한 별칭이지, 코드를 복제한 게 아닙니다
(구조를 두 곳에 중복 정의하면 한쪽만 고치고 잊어버리는 사고가 나기 쉬워서 - 이
프로젝트에서 실제로 몇 번 겪은 문제입니다).

## ⚠️ "FV-3"라는 이름이 두 군데서 다른 뜻으로 쓰입니다 - 헷갈리지 말 것

1. **CNN3D 계열(`CNN3D_Figure2Legacy`, `CNN3D`/`CNN3D_Variant3`) 내부 FV-3(=fv3)**:
   각 모델 자기 자신의 SoftMax 분류기에 들어가는 값. FC-1(1000)+FC-2(1000)을
   **단순 concat**해서 2000차원. 이건 모델 구조 자체의 일부이고 두 모델 다 동일한
   방식(둘 다 `forward(return_features=True)`로 확인 가능).
2. **`04_Feature_Engineering/extract_features.py`가 만드는 FV-3**: CCA 융합(Model-3)
   입력용으로 별도 추출하는 값. 논문 Algorithm 1(원소별 max 선택)을 그대로 구현해서
   **1000차원**(concat 아님). 최종 모델(`CNN3D_Variant3`) 체크포인트에서 FC-1/FC-2를
   다시 뽑아 Algorithm1로 합친 것이라, 1번의 "모델 자체 분류용 FV-3"와는 별개 계산입니다.

즉 "CNN3D 모델 자신이 쓰는 FV-3(2000, concat)"과 "CCA 파이프라인에 넘기는 FV-3
(1000, Algorithm1)"은 이름만 같고 다른 값입니다 - 2026-07-24에 이 구분이 명확해짐.

## 논문에 없어서 자체 결정한 값 (근거는 파일 상단 docstring 참고)

- Conv3D stride=1, padding=1
- `CNN3D_Figure2Legacy`의 Flatten 차원을 논문 명시값(12544)에 맞추기 위한 depth-collapse 방식
- `ablation_models.py` Base/Variant1~3의 conv 채널 폭(논문이 개수만 명시, 폭은 미기재)
- 3D-ResNet 채널 폭(64→128→256→512→512, 논문 Figure 3에 수치 없음)

자세한 논문-vs-실제 비교는 `03_Model_Training/DEVIATIONS.md` 1·2·9번 섹션 참고.

## 빠른 확인

```bash
python models.py
# CNN3D_Figure2Legacy(1차) logits: torch.Size([2, 3]) | fv3: torch.Size([2, 2000]) | flatten_dim: 12544
# CNN3D(최종=Variant3)    logits: torch.Size([2, 3]) | fv3: torch.Size([2, 2000]) | gmp_dim: 256
# ResNet3D logits: torch.Size([2, 3]) | fc4: torch.Size([2, 1000])
```

## 최종 모델을 코드에서 쓰는 법

```python
from models import CNN3D          # = ablation_models.CNN3D_Variant3 (최종 모델)
from models import ResNet3D       # Model-2, 그대로

# 1차 모델(Figure2, 참고/재현용)을 명시적으로 쓰고 싶을 때만:
from models import CNN3D_Figure2Legacy
```
