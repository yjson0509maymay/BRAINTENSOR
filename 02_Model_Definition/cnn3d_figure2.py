# -*- coding: utf-8 -*-
"""
cnn3d_figure2.py - First-pass model (Stage 1): 3D-CNN, a literal reproduction of the Figure 2 spec.

[2026-07-26 split] Originally this lived inside models.py as
CNN3D_Figure2Legacy, in the same file as the final model
(CNN3D_Variant3 in ablation_models.py); moved to this file per the
request to "keep the first-pass model in its own separate file". See
final_cnn.py (CNN3D = alias for CNN3D_Variant3) and final_resnet.py
(ResNet3D) for the final model.

Source document: 07_Document/모델_아키텍처_분석.md (Priyadharshini et al.,
Sci Rep 2024, 14:23394, results of a full review of Figure 2)

[Values specified in the paper - used as-is]
- 3D-CNN filter progression: 32-64-128-[pool]-[bn]-256-512-1024-[pool]-[bn]-512-256-[pool]-[bn]
- 3D-CNN kernel size: (3,3,3)
- 3D-CNN MaxPool size: (2,2,2), 3 times total
- 3D-CNN flatten dimension: 12544 (as stated in Figure 2)
- 3D-CNN FC-1/FC-2: 1000 features each (text, p.5)
- Activation: ReLU, Eq. (1)

[Values not specified in the paper - decided independently by this project; see DEVIATIONS.md]
- Stride, padding (for every Conv3D layer): stride=1, padding=1 (SAME) is
  used. Rationale: Figure 2's per-stage output sizes (56->56->56->28(pool)->...)
  show the spatial size as unchanged before pooling, so the conv itself must
  preserve size. The only standard combination satisfying that (for a 3x3x3
  kernel) is stride=1, padding=1, so that was adopted.
- Method for producing flatten=12544 (depth_collapse): from the final conv
  output (7,7,7,256), only the depth (D) axis is collapsed to 1 via
  AdaptiveAvgPool3d -> (1,7,7,256) -> flatten to 12544. Rather than leaving
  the paper's own arithmetic inconsistency as-is (7*7*7*256=87808 != 12544),
  this is an interpretive decision that prioritizes reproducing the final
  number stated in Figure 2 (12544).
- FV-3 (the 3D-CNN's internal FC-1+FC-2 fusion) method: concatenation is
  adopted (2000-d). The text's Eq. 2 describes elementwise max, but that
  would give a 1000-d result, contradicting Figure 1's "FV-3 x2000" label; so
  concatenation (which yields the final 2000-d) was adopted, with the
  rationale recorded (see Discrepancy 3 in 모델_아키텍처_분석.md).

[2026-07-23 added] Important - the difference between this class and
CNN3D_Variant3 in ablation_models.py.

Both refer to the "24-layer final model", but they were reimplemented under
different interpretations, so the actual implementations differ (based on a
comparison table provided by the user, C:\\Users\\user\\Pictures\\figure2add.png):

| Item                      | Figure2 actual (this class, CNN3D_Figure2) | ablation_models.py CNN3D_Variant3 |
|---------------------------|---------------------------------------------|---------------------------------------|
| Conv channel progression  | 32-64-128-256-512-1024-512-256              | 32-64 / 128-256-512 / 512-256-128      |
| Flatten method            | Direct flatten = 12544 (depth_collapse)     | Global Max Pooling -> 256              |
| FC-1/FC-2 input dimension | 12544                                        | 256                                    |

This class chose to literally reproduce the channel counts / flatten
dimension (12544) from the paper's Figure 2 diagram, while CNN3D_Variant3
chose to reproduce the grid-search result the paper's Table 3 Study 2 states
for Variant3 ("Flatten=Global max") - both files are separate, each with its
own basis (diagram vs. table), and neither is "wrong". Do not mix the two
classes (e.g. loading a checkpoint from this class into the CNN3D_Variant3
architecture will cause a shape mismatch). See DEVIATIONS.md sections 1 and
9 for the detailed rationale.

Checkpoint: checkpoints/cnn3d_20260724_015432_acc45.7.pt (trained via
train_cnn3d.py; not a Table 3 Study 2 grid-search target, so there's no
paper comparison target for it).
"""
import torch
import torch.nn as nn


class CNN3D_Figure2(nn.Module):
    """First-pass model (Stage 1): 3D-CNN (a literal reproduction of the Figure 2 spec). See the module docstring at the top of this file."""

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
            flatten_dim = 1 * 7 * 7 * 256   # = 12544, matches the value stated in Figure 2
        elif flatten_mode == "full":
            self.spatial_collapse = nn.Identity()
            flatten_dim = 7 * 7 * 7 * 256   # = 87808, arithmetically correct but doesn't match the paper's stated value
        else:
            raise ValueError(f"Unknown flatten_mode: {flatten_mode}")

        self.flatten_dim = flatten_dim
        self.fc1 = nn.Linear(flatten_dim, 1000)   # FC-1: 1000 features (text, p.5)
        self.fc2 = nn.Linear(flatten_dim, 1000)   # FC-2: 1000 features (text, p.5)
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


if __name__ == "__main__":
    cnn = CNN3D_Figure2()
    x = torch.randn(2, 1, 56, 56, 56)
    logits, feats = cnn(x, return_features=True)
    print("CNN3D_Figure2(first-pass) logits:", logits.shape, "| fv3:", feats["fv3"].shape, "| flatten_dim:", cnn.flatten_dim)
