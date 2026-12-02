# -*- coding: utf-8 -*-
"""
final_resnet.py - Final adopted 3D-ResNet model (Model-2, Figure 3 spec).

[2026-07-27 split] Originally final_models.py held both the CNN3D alias and
ResNet3D together; split apart per the request to "separate the file into
final cnn and final resnet". See final_cnn.py for the final CNN.

Current adopted checkpoint: checkpoints/resnet3d_20260722_170643_acc54.3.pt
(original, no dropout/augmentation) / checkpoints/resnet3d_20260727_153304_acc45.7.pt
(dropout=0.5 + augmentation, selected by the val_acc checkpoint, the
overfitting-mitigation version - see
03_Model_Training/reports/Variant3_ResNet_CCA_WOA_결과요약.xlsx)

[Values specified in the paper - used as-is]
- 15 layers, 5 Residual Blocks (3 Residual Units each = 15 units), 2 preceding Conv3D Blocks
- FC-4: 1000 features (text, p.5: "1000 features are extracted from the 14th layer")
- Activation: ReLU, Eq. (1)

[Values not specified in the paper - decided independently]
- Channel width / number of filters: Figure 3 gives no numbers at all (every
  item is "not specified in the paper"), so the standard ResNet
  channel-doubling convention (64->128->256->512->512) was applied on our
  own. Kernel size is unified to (3,3,3), matching the 3D-CNN.
"""
import torch
import torch.nn as nn


class ResidualUnit3D(nn.Module):
    """Figure 3 Residual Unit: main path (conv-bn-relu-conv-bn) + skip path (conv-bn) -> add -> relu"""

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
    """Block = 3 Residual Units (Figure 3: 3 units per Block, 5 Blocks total = 15 units)"""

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
    """Model-2: Improved 3D-ResNet (Figure 3 spec, 15 layers = 5 Residual Blocks x 3 units)

    [2026-07-26 added] dropout - with 94,998,051 parameters and only 212
    training samples, overfitting was empirically confirmed (Train Acc 65.09%
    vs Val Acc 46.67%, see the Best Validation sheet). Table 5 (paper) has no
    dropout entry at all, so this is free to decide - added between FC-4 and
    the classifier (the most standard placement). Dropout has no learnable
    parameters, so it doesn't affect loading an existing checkpoint (one
    trained without dropout)."""

    def __init__(self, num_classes=3, in_channels=1, dropout=0.5):
        super().__init__()
        # Conv3D Block x2 (preceding stem, Figure 3 Stage 2-3)
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )

        # 5 Residual Blocks, each followed by MaxPool3D (exactly the Figure 3 order)
        self.block0 = ResidualBlock3D(64, 64)
        self.pool0 = nn.MaxPool3d(kernel_size=2, stride=2)      # 56->28
        self.block1 = ResidualBlock3D(64, 128)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)      # 28->14
        self.block2 = ResidualBlock3D(128, 256)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)      # 14->7
        self.block3 = ResidualBlock3D(256, 512)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2)      # 7->3
        self.block4 = ResidualBlock3D(512, 512)
        # [2026-07-22 correction] The paper's text ("five residual blocks with
        # max-pooling layers") states that all 5 blocks use max-pooling, but
        # this one was found using AdaptiveAvgPool3d instead - corrected to
        # MaxPool3d(kernel=2, stride=2) (3->1, floor(3/2)=1, so the arithmetic
        # is fine).
        self.pool4 = nn.MaxPool3d(kernel_size=2, stride=2)      # 3->1

        # [2026-07-22 re-correction] A previous commit changed this from
        # 1000->2000 based on the Figure 3 diagram's "FV-4 x 2000" label, but
        # re-reviewing the "Feature extraction" text together with the
        # Algorithm 1 pseudocode (feature concatenation) revealed that call
        # was wrong. The text: "1000 features were extracted [from the CNN's
        # FC1/FC2]... Additionally, 1000 features are extracted from the 14th
        # layer of an improved 3D ResNet. A total of 2000 features are
        # finally extracted from BOTH architectures." - here "2000" means
        # CNN's 1000 + ResNet's 1000 = 2000 total, not that the ResNet alone
        # produces 2000 (the CCA section's "2000 features from both the
        # ResNet and CNN modules" carries the same meaning). The Figure 2/3
        # diagram labels "FV-3/4 x 2000" are, in this context, judged to be
        # the actual mistake - reverted to the original value (1000).
        self.fc4 = nn.Linear(512, 1000)          # FC-4: 1000 features (per the "Feature extraction" section of the text)
        self.dropout = nn.Dropout(p=dropout)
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
        # [2026-07-26 added] Dropout is applied only right before the
        # classifier input - fc4_feat itself must be reused at its original
        # value elsewhere (e.g. CCA fusion in 04_Feature_Engineering), so the
        # pre-dropout value is what's returned via return_features.
        logits = self.classifier(self.dropout(fc4_feat))

        if return_features:
            return logits, {"fc4": fc4_feat}
        return logits


if __name__ == "__main__":
    resnet = ResNet3D()
    x = torch.randn(2, 1, 56, 56, 56)
    logits, feats = resnet(x, return_features=True)
    print("ResNet3D logits:", logits.shape, "| fc4:", feats["fc4"].shape)
