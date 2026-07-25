# 02_Model_Definition

주논문 Figure 2/3에 명시된 3D-CNN(Model-1), 3D-ResNet(Model-2) 아키텍처 재구현입니다.
학습 로직은 없고 `nn.Module` 클래스 정의만 있습니다 - 실제 학습은 `03_Model_Training`.

## 구성

| 파일 | 내용 |
|---|---|
| `ablation_models.py` | Table 3 ablation 4종 전부 구현: `CNN3D_Base`(8계층), `CNN3D_Variant1`(9계층), `CNN3D_Variant1_Untuned`(Study1 튜닝전 재현용), `CNN3D_Variant2`(17계층), `CNN3D_Variant3`(24계층, Table3 Study2 그리드서치 결과 재현) |
| `models.py` | 최종모델 `CNN3D`(Figure2 다이어그램을 직접 재현 - 채널 32→64→128→256→512→1024→512→256, FC-1/FC-2 각 1000차원 → concat 2000차원, `CNN3D_Variant3`와는 별개 해석) / `ResNet3D`(15계층 = Residual Block 5개×3유닛, FC-4 1000차원) |

## ⚠️ "FV-3"라는 이름이 두 군데서 다른 뜻으로 쓰입니다 - 헷갈리지 말 것

1. **`models.py`의 `CNN3D` 내부 FV-3(=fv3)**: 이 모델 자기 자신의 SoftMax 분류기에
   들어가는 값. FC-1(1000)+FC-2(1000)을 **단순 concat**해서 2000차원. 이건 모델
   구조 자체의 일부이고 그대로 맞습니다.
2. **`04_Feature_Engineering/extract_features.py`가 만드는 FV-3**: CCA 융합(Model-3)
   입력용으로 별도 추출하는 값. 논문 Algorithm 1(원소별 max 선택)을 그대로 구현해서
   **1000차원**(concat 아님). CNN3D_Variant3 체크포인트에서 FC-1/FC-2를 다시 뽑아
   Algorithm1로 합친 것이라, 1번의 "모델 자체 분류용 FV-3"와는 별개 계산입니다.

즉 "CNN3D 모델 자신이 쓰는 FV-3(2000, concat)"과 "CCA 파이프라인에 넘기는 FV-3
(1000, Algorithm1)"은 이름만 같고 다른 값입니다 - 2026-07-24에 이 구분이 명확해짐.

## 논문에 없어서 자체 결정한 값 (근거는 파일 상단 docstring 참고)

- Conv3D stride=1, padding=1
- `models.py` CNN3D의 Flatten 차원을 논문 명시값(12544)에 맞추기 위한 depth-collapse 방식
- `ablation_models.py` Base/Variant1~3의 conv 채널 폭(논문이 개수만 명시, 폭은 미기재)
- 3D-ResNet 채널 폭(64→128→256→512→512, 논문 Figure 3에 수치 없음)

자세한 논문-vs-실제 비교는 `03_Model_Training/DEVIATIONS.md` 1·2·9번 섹션 참고.

## 빠른 확인

```bash
python models.py
# CNN3D  logits: torch.Size([2, 3]) | fv3: torch.Size([2, 2000]) | flatten_dim: 12544
# ResNet3D logits: torch.Size([2, 3]) | fc4: torch.Size([2, 1000])
```
