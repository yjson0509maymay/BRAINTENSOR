# -*- coding: utf-8 -*-
"""
models.py - 논문 사양 기반 3D-CNN / 3D-ResNet 아키텍처 재구현

[2026-07-26 추가 - 파일 구조 안내] 이 파일에는 3D-CNN 두 단계가 들어있음:
- 1차 모델(Stage 1): CNN3D_Figure2Legacy - Figure2 다이어그램을 문자 그대로 재현(Flatten=12544)
- 최종 모델(Stage 2/확정): CNN3D - ablation_models.py의 CNN3D_Variant3를 그대로 재노출한
  별칭(Table3 Study2 그리드서치 확정 구성 기준). "models.py = 최종 모델을 담는 파일"이 되도록
  파일 맨 아래에서 CNN3D_Variant3를 import해 CNN3D 이름으로 재노출함 - 실제 구조 정의는
  여전히 ablation_models.py 하나뿐(중복 없음). 상세 설명은 README.md 참조.
3D-ResNet(ResNet3D)은 이 Variant3 논의와 무관한 별개 모델(Model-2)로 그대로 유지.

근거 문서: 05_Document/모델_아키텍처_분석.md (Priyadharshini et al., Sci Rep 2024, 14:23394,
Figure 1-4, Table 5-8 전수 검토 결과)

이 파일은 이전 세션의 train_variant3_pd25_affine.py에 있던 Global Max Pooling 기반
축소 구조(Flatten=256차원)를 완전히 폐기하고, 논문 Figure 2/3에 명시된 채널 폭과
Flatten 차원을 그대로 따르도록 처음부터 다시 작성되었습니다.

[논문에 명시된 값 - 그대로 사용]
- 3D-CNN 필터 진행: 32-64-128-[pool]-[bn]-256-512-1024-[pool]-[bn]-512-256-[pool]-[bn]
- 3D-CNN 커널 크기: (3,3,3)
- 3D-CNN MaxPool size: (2,2,2), 총 3회
- 3D-CNN Flatten 차원: 12544 (Figure 2 원문 표기)
- 3D-CNN FC-1/FC-2: 각 1000개 특징 (본문 p.5)
- 3D-ResNet: 15 layers, Residual Block 5개(각 3 Residual Unit = 15 unit), Conv3D Block 2개(선행)
- 3D-ResNet FC-4: 1000개 특징 (본문 p.5 "1000 features are extracted from the 14th layer")
- Activation: ReLU, Eq.(1)
- Optimizer/LR/Epoch/k-fold/weight decay: Table 5 (train.py에서 사용)

[논문에 기재되지 않아 프로젝트에서 자체 결정한 값 - DEVIATIONS.md 참조]
- Stride, Padding (Conv3D 전 레이어): stride=1, padding=1 (SAME) 사용.
  근거: Figure 2의 단계별 출력 크기(56->56->56->28(pool)->...)가 pool 전에는
  공간크기가 변하지 않는 것으로 표기되어 있어, conv 자체는 크기를 보존해야 함.
  이를 만족하는 유일한 표준 조합이 stride=1, padding=1(3x3x3 커널 기준)이므로 채택.
- Flatten=12544를 만들기 위한 방법(depth_collapse): 최종 conv 출력(7,7,7,256)에서
  depth(D) 축만 AdaptiveAvgPool3d로 1로 축소 -> (1,7,7,256) -> flatten 12544.
  논문 자체의 산술 불일치(7*7*7*256=87808 != 12544)를 그대로 두는 대신,
  Figure 2에 명시된 최종 수치(12544)를 재현 목표로 우선시한 해석적 결정.
- FV-3(3D-CNN 내부 FC-1+FC-2 융합) 방식: concatenation 채택(2000차원).
  본문 Eq.2는 elementwise max로 서술되어 있으나 그 경우 결과 차원이 1000이 되어
  Figure 1의 "FV-3 x2000" 라벨과 모순되므로, 최종 차원이 2000이 되는 concatenation을
  채택하고 이유를 명시함(모델_아키텍처_분석.md 불일치사항 3 참조).
- 3D-ResNet 채널 폭/필터 수: 논문 Figure 3에 전혀 수치가 없어(전 항목 "논문에
  기재되지 않음"), 표준 ResNet 채널 더블링 관행(64->128->256->512->512)을
  자체 적용함. 커널 크기는 3D-CNN과 동일하게 (3,3,3)로 통일.
"""
import os
import sys
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from ablation_models import CNN3D_Variant3  # 파일 맨 아래 "최종 모델" 섹션에서 CNN3D 별칭으로 재노출


class CNN3D_Figure2Legacy(nn.Module):
    """1차 모델(Stage 1): 3D-CNN (Figure 2 사양 문자 그대로 재현)

    [2026-07-26 리네이밍] 이전엔 이 클래스 이름이 그냥 CNN3D였음. 파일/모델 구조를
    "1차 모델(Figure2) -> 2차/최종 확정 모델(Variant3)" 단계로 명확히 구분해달라는
    요청에 따라 CNN3D_Figure2Legacy로 개명(숫자 접두사 01_/02_는 Python import 문법상
    파일명에 못 씀 - 대신 클래스명으로 단계를 명시). 이 파일(models.py)의 CNN3D는
    이제 최종 모델(ablation_models.py의 CNN3D_Variant3) 별칭으로 바뀜 - 파일 맨 아래
    참조. 기존에 이 클래스로 학습된 체크포인트(cnn3d_20260724_015432_acc45.7.pt 등)를
    계속 불러오려면 CNN3D_Figure2Legacy를 명시적으로 써야 함(자세한 README:
    02_Model_Definition/README.md).

    [2026-07-23 추가] 중요 - 02_Model_Definition/ablation_models.py의 CNN3D_Variant3와
    이 클래스(CNN3D_Figure2Legacy)의 차이.

    둘 다 "24-layer 최종 모델"을 가리키지만 서로 다른 해석으로 재구현되어 있어 실제
    구현이 다름(사용자 제공 정리표 기준, C:\\Users\\user\\Pictures\\figure2add.png):

    | 항목                  | Figure2 실제(이 클래스, CNN3D_Figure2Legacy) | ablation_models.py CNN3D_Variant3      |
    |-----------------------|----------------------------------------------|------------------------------------------|
    | Conv 채널 진행        | 32-64-128-256-512-1024-512-256              | 32-64 / 128-256-512 / 512-256-128        |
    | Flatten 방식          | 직접 Flatten = 12544 (depth_collapse)        | Global Max Pooling -> 128                |
    | FC-1/FC-2 입력 차원   | 12544                                        | 128                                       |

    이 클래스(CNN3D_Figure2Legacy)는 논문 Figure 2 다이어그램의 채널 수/Flatten 차원(12544)을 문자
    그대로 재현하는 쪽을 택했고, CNN3D_Variant3는 논문 Table 3 Study 2가 Variant3에
    대해 명시한 그리드서치 결과("Flatten=Global max", 채널 512까지만 사용)를 재현하는
    쪽을 택함 - 두 파일 모두 각자 근거(다이어그램 vs 표)가 있는 별개의 해석이며, 어느
    한쪽이 "틀린" 것이 아님. 두 파일을 섞어 쓰지 말 것(예: 이 클래스의 체크포인트를
    CNN3D_Variant3 구조로 로드하면 shape mismatch 발생). 상세 근거는 DEVIATIONS.md
    1번/9번 섹션 참조.
    """

    def __init__(self, num_classes=3, in_channels=1, flatten_mode="depth_collapse"):
        super().__init__()
        self.conv0 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)   # Input Layer, Filter=32
        self.conv1 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)            # Conv3D-1, Filter=64
        self.conv2 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)           # Conv3D-2, Filter=128
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)                            # MaxPool: 56->28
        self.bn1 = nn.BatchNorm3d(128)

        self.conv3 = nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1)          # Conv3D-3, Filter=256
        self.conv4 = nn.Conv3d(256, 512, kernel_size=3, stride=1, padding=1)          # Conv3D-4, Filter=512
        self.conv5 = nn.Conv3d(512, 1024, kernel_size=3, stride=1, padding=1)         # Conv3D-5, Filter=1024
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)                            # MaxPool: 28->14
        self.bn2 = nn.BatchNorm3d(1024)

        self.conv6 = nn.Conv3d(1024, 512, kernel_size=3, stride=1, padding=1)         # Conv3D-6, Filter=512
        self.conv7 = nn.Conv3d(512, 256, kernel_size=3, stride=1, padding=1)          # Conv3D-7, Filter=256
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)                            # MaxPool: 14->7
        self.bn3 = nn.BatchNorm3d(256)

        self.relu = nn.ReLU(inplace=True)

        self.flatten_mode = flatten_mode
        if flatten_mode == "depth_collapse":
            self.spatial_collapse = nn.AdaptiveAvgPool3d((1, 7, 7))
            flatten_dim = 1 * 7 * 7 * 256   # = 12544, 논문 Figure 2 명시값과 일치
        elif flatten_mode == "full":
            self.spatial_collapse = nn.Identity()
            flatten_dim = 7 * 7 * 7 * 256   # = 87808, 산술적으로 정확하나 논문 표기와 불일치
        else:
            raise ValueError(f"Unknown flatten_mode: {flatten_mode}")

        self.flatten_dim = flatten_dim
        self.fc1 = nn.Linear(flatten_dim, 1000)   # FC-1: 1000 features (본문 p.5)
        self.fc2 = nn.Linear(flatten_dim, 1000)   # FC-2: 1000 features (본문 p.5)
        self.classifier = nn.Linear(2000, num_classes)  # FV-3(2000) -> Softmax(3)

    def forward(self, x, return_features=False):
        x = self.relu(self.conv0(x))
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool1(x)
        x = self.bn1(x)
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))
        x = self.pool2(x)
        x = self.bn2(x)
        x = self.relu(self.conv6(x))
        x = self.relu(self.conv7(x))
        x = self.pool3(x)
        x = self.bn3(x)

        x = self.spatial_collapse(x)
        x = torch.flatten(x, start_dim=1)

        fc1_feat = self.fc1(x)
        fc2_feat = self.fc2(x)
        fv3 = torch.cat([fc1_feat, fc2_feat], dim=1)

        logits = self.classifier(fv3)
        if return_features:
            return logits, {"fc1": fc1_feat, "fc2": fc2_feat, "fv3": fv3}
        return logits


class ResidualUnit3D(nn.Module):
    """Figure 3 Residual Unit: main path(conv-bn-relu-conv-bn) + skip path(conv-bn) -> add -> relu"""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm3d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + identity
        return self.relu(out)


class ResidualBlock3D(nn.Module):
    """Block = 3 Residual Unit (Figure 3: Block당 3 unit, 총 5 Block = 15 unit)"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.unit0 = ResidualUnit3D(in_ch, out_ch, stride=1)
        self.unit1 = ResidualUnit3D(out_ch, out_ch, stride=1)
        self.unit2 = ResidualUnit3D(out_ch, out_ch, stride=1)

    def forward(self, x):
        x = self.unit0(x)
        x = self.unit1(x)
        x = self.unit2(x)
        return x


class ResNet3D(nn.Module):
    """Model-2: Improved 3D-ResNet (Figure 3 사양, 15 layers = 5 Residual Block x 3 unit)"""

    def __init__(self, num_classes=3, in_channels=1):
        super().__init__()
        # Conv3D Block x2 (선행 stem, Figure 3 Stage 2-3)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )

        # 5 Residual Block, 각 뒤에 MaxPool3D (Figure 3 순서 그대로)
        self.block0 = ResidualBlock3D(64, 64)
        self.pool0 = nn.MaxPool3d(kernel_size=2, stride=2)      # 56->28
        self.block1 = ResidualBlock3D(64, 128)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)      # 28->14
        self.block2 = ResidualBlock3D(128, 256)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)      # 14->7
        self.block3 = ResidualBlock3D(256, 512)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)      # 7->3
        self.block4 = ResidualBlock3D(512, 512)
        # [2026-07-22 정정] 논문 원문("five residual blocks with max-pooling layers")은
        # 5개 블록 전부 max-pooling이라고 명시하는데 여기만 AdaptiveAvgPool3d를 썼던 것을
        # 발견 - MaxPool3d(kernel=2,stride=2)로 정정(3->1, floor(3/2)=1로 산술상 문제없음).
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)      # 3->1

        # [2026-07-22 재정정] 바로 전 커밋에서 Figure3 다이어그램의 "FV-4 x 2000" 라벨을
        # 근거로 1000->2000으로 바꿨었는데, 이후 "Feature extraction" 본문과 Algorithm 1
        # 의사코드(Feature concatenation)를 함께 재검토한 결과 그 판단이 틀렸음이 드러남.
        # 본문: "1000 features were extracted [CNN FC1/FC2에서]... Additionally, 1000
        # features are extracted from the 14th layer of an improved 3D ResNet. A total of
        # 2000 features are finally extracted from BOTH architectures." - 여기서 "2000"은
        # CNN 1000 + ResNet 1000 = 합계 2000이라는 뜻이지 ResNet 혼자 2000이라는 뜻이
        # 아니었음(CCA 절의 "2000 features from both the ResNet and CNN modules"도 같은
        # 의미). Figure2/3의 "FV-3/4 x 2000" 다이어그램 라벨이 이 문맥에서 오히려
        # 오기(誤記)로 판단 - 원래 값(1000)으로 되돌림.
        self.fc4 = nn.Linear(512, 1000)          # FC-4: 1000 features (본문 "Feature extraction" 절 기준)
        self.classifier = nn.Linear(1000, num_classes)

    def forward(self, x, return_features=False):
        x = self.stem(x)
        x = self.pool0(self.block0(x))
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.pool4(self.block4(x))
        x = torch.flatten(x, start_dim=1)

        fc4_feat = self.fc4(x)
        logits = self.classifier(fc4_feat)

        if return_features:
            return logits, {"fc4": fc4_feat}
        return logits


# ============================================================
# 최종 모델(Stage 2/확정) - ablation_models.py의 CNN3D_Variant3를 그대로 재노출
# ============================================================
# [2026-07-26 추가] "models.py가 최종 모델(Variant3)을 담는 파일이 되어야 한다"는 요청
# 반영. 클래스 본체를 여기 복제하지 않고 import 별칭만 두는 이유: 코드가 두 곳에
# 있으면 한쪽만 고치고 잊어버리는 사고가 나기 쉬움(이 프로젝트에서 실제로 여러 번
# 겪은 문제 - DEVIATIONS.md 참조) - 구조의 단일 소스는 항상 ablation_models.py 유지.
# class-weighted loss + WeightedRandomSampler + val_acc 체크포인트 기준으로 재학습해
# 클래스 붕괴를 해결한 버전(2026-07-26, Test Acc 50.00%, 3개 클래스 전부 recall>0%)이
# 이 최종 모델의 현재 확정 체크포인트: checkpoints/ablation_variant3_20260726_035445_acc50.0.pt
CNN3D = CNN3D_Variant3


if __name__ == "__main__":
    cnn_legacy = CNN3D_Figure2Legacy()
    cnn_final = CNN3D()  # = CNN3D_Variant3
    resnet = ResNet3D()
    x = torch.randn(2, 1, 56, 56, 56)
    logits_legacy, feats_legacy = cnn_legacy(x, return_features=True)
    logits_final, feats_final = cnn_final(x, return_features=True)
    logits_r, feats_r = resnet(x, return_features=True)
    print("CNN3D_Figure2Legacy(1차) logits:", logits_legacy.shape, "| fv3:", feats_legacy["fv3"].shape,
          "| flatten_dim:", cnn_legacy.flatten_dim)
    print("CNN3D(최종=Variant3)    logits:", logits_final.shape, "| fv3:", feats_final["fv3"].shape,
          "| gmp_dim:", cnn_final.gmp_dim)
    print("ResNet3D logits:", logits_r.shape, "| fc4:", feats_r["fc4"].shape)
