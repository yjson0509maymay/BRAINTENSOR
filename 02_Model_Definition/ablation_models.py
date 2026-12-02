# -*- coding: utf-8 -*-
"""
ablation_models.py - 3D-CNN ablation variants reproducing the paper's Ablation Study (Table 3, Study 1)

Source: the reference paper (Priyadharshini et al., 2024, Sci Rep), the
"Ablation study" section of the text (lines 502-516 per pdftotext
extraction); 07_Document/모델_아키텍처_분석.md, the Table 3 citation.

The paper ran a 4-stage ablation study on the way to its finally adopted
model (Variant 3, 24-layer, CNN3D in models.py). This file implements
Base/Variant1/Variant2 of that study step by step (written in order starting
from Base, per the user's request).
[2026-07-20: Variant1 (CNN3D_Variant1, 9-layer) and Variant2 (CNN3D_Variant2,
17-layer) implementation complete - see below]

[Quoted verbatim from the paper - Base model, Stage 1]
"In stage 1, the base model was designed with 8 layers, starting with the input
layer, followed by two 3D-convolutional (3D-conv) layers, an activation layer,
a pooling layer, a Batch Normalization (BN) layer, a flattened layer, and a
fully connected SoftMax layer, which resulted in a model accuracy of 82.02%."

8-layer configuration (verbatim from the text):
  1. Input
  2-3. Conv3D x2
  4. Activation (ReLU)
  5. Pooling (MaxPool3D)
  6. BatchNorm3D
  7. Flatten
  8. Fully Connected + SoftMax (classifier)

[Values not specified in the paper - decided independently by this project; to be reflected in DEVIATIONS.md]
- Conv channel width (number of filters): the paper doesn't specify the
  channel counts for the Base model. Since the finally adopted model
  (Variant 3, CNN3D in models.py) progresses 32->64->128 in its first convs,
  the same channels (32->64) are used for the leading 2 convs here, to keep
  the progression consistent across variants.
- Conv stride/padding: same as models.py, stride=1, padding=1 (3x3x3 kernel,
  SAME) - to preserve spatial size across the conv (the same rationale as
  the Figure 2 interpretation).
- Pooling: kernel=2, stride=2 (56 -> 28). The paper's "pooling layer" only
  states the type (Max/Average) as a Table 3 Study 2 grid-search target, and
  doesn't record the Base model's own choice. MaxPool3d is used as the
  default, matching the finally adopted model.
- No separate hidden Dense layer (the 1000-d FC-1/FC-2) after Flatten -
  connects straight to the classifier. Since the paper states "flattened
  layer, and a fully connected SoftMax layer" without mentioning a hidden
  Dense layer, this is implemented literally as Flatten -> Linear(num_classes)
  (Variant 3's FC-1/FC-2/2000-d FV-3 structure doesn't apply to this Base
  model).
"""
import torch
import torch.nn as nn


class CNN3D_Base(nn.Module):
    """Ablation Study Stage 1 - Base model (8-layer, paper-reported accuracy 82.02%)

    Architecture: Conv3D(1->32) -> Conv3D(32->64) -> ReLU -> MaxPool3D(2) -> BatchNorm3D
          -> Flatten -> Linear(-> num_classes)

    Input: (N, 1, 56, 56, 56) (the final resized 56^3 preprocessing spec)
    """

    def __init__(self, num_classes=3, in_channels=1, input_size=56):
        super().__init__()
        self.input_size = input_size

        # Layers 2-3: Conv3D x2 (channels 32 -> 64), spatial size preserved (stride=1, padding=1)
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)

        # Layer 4: Activation (ReLU) - applied once, after both convs
        # (follows the paper's singular wording "two 3D-conv layers, an
        #  activation layer" literally - activation is applied once after
        #  conv1/conv2)
        self.relu = nn.ReLU(inplace=True)

        # Layer 5: Pooling
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)  # 56 -> 28

        # Layer 6: BatchNorm3D
        self.bn = nn.BatchNorm3d(64)

        # Layer 7: Flatten
        pooled_size = input_size // 2  # 56 -> 28
        self.flatten_dim = 64 * pooled_size * pooled_size * pooled_size  # 64*28*28*28 = 1,404,928
        self.flatten = nn.Flatten()

        # Layer 8: Fully Connected + SoftMax classifier
        # (SoftMax itself is built into nn.CrossEntropyLoss, so forward only returns logits)
        self.classifier = nn.Linear(self.flatten_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        """He initialization (suited to ReLU-family activations) - same project convention as models.py"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.bn(x)
        x = self.flatten(x)
        logits = self.classifier(x)
        return logits


class CNN3D_Variant1(nn.Module):
    """Ablation Study Stage 2 - Variant 1 (9-layer, paper-reported accuracy 85.75%)

    [Quoted verbatim from the paper - Variant 1, Stage 2]
    "In stage 2, a slightly modified version of the original base model, variant
    1 architecture was designed with a 9-layer architecture, with an input layer,
    three 3D-conv layers, an activation layer, a pooling layer, BN layer, a
    flattened dense layer, and a SoftMax layer, achieving a model accuracy of
    85.75%."

    9-layer configuration (verbatim from the text):
      1. Input
      2-4. Conv3D x3 (one more conv than Base - the only structural difference)
      5. Activation (ReLU)
      6. Pooling (MaxPool3D)
      7. BatchNorm3D
      8. Flatten
      9. Fully Connected + SoftMax (classifier)

    The only structural difference from Base (Study 1) is the number of conv
    layers (2->3) - exactly matching the Table 3 Study 1 table (only the conv
    layer count changes, 2->3; the pooling layer count stays at 1).

    [2026-07-20 update: directly (visually) checked the checkmarks in the
    Variant1 column of the Table 3 Study 2 table - confirmed that a different
    combination from Base was actually adopted. It had previously been
    tentatively assumed to match Base's combination (Pooling=Max,
    Flatten=Flatten, Batch=32, LR=0.01), but that was entirely a
    misjudgment - corrected to the values below]
    - **Pooling = Average** (Base is Max) -> changed to AvgPool3d
    - **Flatten = Global max** (Base is Flatten) -> this isn't a simple
      hyperparameter, it changes the architecture itself: instead of
      flattening the entire conv output, Global Max Pooling
      (AdaptiveMaxPool3d(1)) keeps only a single max value per channel across
      all of space -> the classifier's input shrinks from 2,809,856
      (128*28^3) to just **128** (the channel count). In the previous
      (incorrect) version, the classifier held 98.7% of the model's
      parameters, which was the core cause of training instability (class
      collapse); with Global max, the classifier shrinks to 128->3 (387
      parameters), which may fundamentally change that problem
      (see 03_Model_Training/devnotes/클래스_붕괴_분석_및_대응.md - that
      analysis was done against this incorrect architecture)
    - Activation = ReLU (same as Base), Batch size = **64** (Base is 32),
      Learning rate = **0.001** (Base is 0.01) - also reflected in
      train_ablation.py's hyperparameter comparison table

    [Values not specified in the paper - decided independently by this project]
    - Conv channel width: following Base's 32->64, the third conv extends it
      to 64->128 - kept consistent with the finally adopted model's
      (Variant 3, CNN3D in models.py) 32->64->128 progression (the same
      rationale as Base's 32->64 decision)
    - Conv stride/padding and the rest of the independent decisions apply the
      same rationale as Base (see the CNN3D_Base docstring above)

    Input: (N, 1, 56, 56, 56)
    """

    def __init__(self, num_classes=3, in_channels=1, input_size=56):
        super().__init__()
        self.input_size = input_size

        # Layers 2-4: Conv3D x3 (channels 32 -> 64 -> 128), spatial size preserved (stride=1, padding=1)
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)

        # Layer 5: Activation (ReLU) - applied once after all 3 convs, same as Base
        # (the paper's singular wording "three 3D-conv layers, an activation layer")
        self.relu = nn.ReLU(inplace=True)

        # Layer 6: Pooling - confirmed Average from the Table3 Study2 Variant1 column (Base is Max)
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2)  # 56 -> 28

        # Layer 7: BatchNorm3D
        self.bn = nn.BatchNorm3d(128)

        # Layer 8: Flatten -> confirmed Global max from the Table3 Study2 Variant1 column
        # (not a plain Flatten - a per-channel global max, shrinking the classifier input to 128-d)
        self.global_max_pool = nn.AdaptiveMaxPool3d(1)
        self.flatten = nn.Flatten()
        self.flatten_dim = 128  # only the channel count remains after global max pooling (spatial info is discarded)

        # Layer 9: Fully Connected + SoftMax classifier
        self.classifier = nn.Linear(self.flatten_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        """He initialization (suited to ReLU-family activations) - same project convention as CNN3D_Base"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.bn(x)
        x = self.global_max_pool(x)
        x = self.flatten(x)
        logits = self.classifier(x)
        return logits


class CNN3D_Variant1_Untuned(nn.Module):
    """Ablation Study Stage 2 - the "pre-tuning" (Study 1) version of Variant 1.

    [2026-07-21 background for adding this] The paper's Table 3 reports Study 1
    (architecture search, hyperparameters unspecified) and Study 2
    (hyperparameter grid search after the architecture is fixed) separately.
    To reproduce that distinction, the "pre-tuning" experiments for
    Base/Variant1/Variant2/Variant3 are all run with the same common default
    hyperparameters (Pooling=Max, Flatten=Flatten, Batch=64, LR=0.01, Adam,
    ReLU) - a decision made by the project, since the paper doesn't specify
    Study 1 hyperparameters. For Base and Variant2, this common default
    happens to match their Study 2 confirmed values, so they don't need a
    separate class; but Variant1 changes to Average pooling + Global max in
    Study 2, so its architecture is actually different - hence this separate
    class.

    The conv layer configuration (3 convs, channels 32->64->128) and the
    activation interpretation (singular, once after the 3 convs) are the same
    as CNN3D_Variant1 - the only differences are Pooling (Average->Max) and
    Flatten (Global max->plain Flatten). Because of this, the classifier's
    input grows from 128 (Global max) to 2,809,856 (128*28^3, plain Flatten) -
    effectively the same architecture as CNN3D_Variant1's "pre-correction"
    implementation.

    Input: (N, 1, 56, 56, 56)
    """

    def __init__(self, num_classes=3, in_channels=1, input_size=56):
        super().__init__()
        self.input_size = input_size

        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)  # 56 -> 28 (common default: Max)
        self.bn = nn.BatchNorm3d(128)

        pooled_size = input_size // 2
        self.flatten_dim = 128 * pooled_size * pooled_size * pooled_size  # 128*28^3 = 2,809,856
        self.flatten = nn.Flatten()  # common default: plain Flatten (not Global max)
        self.classifier = nn.Linear(self.flatten_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.bn(x)
        x = self.flatten(x)
        logits = self.classifier(x)
        return logits


class CNN3D_Variant2(nn.Module):
    """Ablation Study Stage 3 - Variant 2 (17-layer, paper-reported accuracy 88.76%)

    [Quoted verbatim from the paper - Variant 2, Stage 3]
    "In stage -3, Variant 2 was designed with a 17-layer architecture, including
    an input layer, two 3D-conv layers, activation layers, a pooling layer, a BN
    layer, three 3D-conv layers, activation layers, a pooling layer, a BN layer,
    a flatten dense layer, and a SoftMax layer, achieving an accuracy of 88.76%."

    [2026-07-20 rationale for the architecture interpretation] Base/Variant1
    wrote "an activation layer" (singular), but starting from Variant2 this
    changes to "activation layer**s**" (plural). Checking the layer counts
    directly:
      - Singular interpretation (1 activation per block, the Base/Variant1
        way) -> gives 14 layers, doesn't match 17
      - **Plural interpretation (1 activation per conv, the standard
        conv-ReLU-conv-ReLU pattern)** -> 1(input) +
        [2conv+2act+1pool+1BN=6] + [3conv+3act+1pool+1BN=8] + 1(flatten) +
        1(softmax) = **exactly 17** (matches)
    The plural interpretation exactly matches the 17 layers the paper states,
    so it's adopted. That is, starting from Variant2, the architecture
    switches to the standard practice of "applying ReLU after every single
    conv in a block" (note: computing Variant3's 24 layers the same way
    gives 23, a 1-layer discrepancy - judged to be yet another internal
    inconsistency in the paper itself, of the same nature as the other
    numeric inconsistencies recorded in DEVIATIONS.md; unrelated to the basis
    for adopting Variant2's interpretation).

    17-layer configuration:
      1. Input
      2-3. Conv3D x2 (Block 1, channels 1->32->64)
      4-5. Activation x2 (one per conv)
      6. Pooling (MaxPool3D)
      7. BatchNorm3D
      8-10. Conv3D x3 (Block 2, channels 64->128->256->512)
      11-13. Activation x3 (one per conv)
      14. Pooling (MaxPool3D)
      15. BatchNorm3D
      16. Flatten
      17. Fully Connected + SoftMax (classifier)

    [Values not specified in the paper - decided independently by this project]
    - Conv channel width: continues the finally adopted model's (Variant 3,
      CNN3D in models.py) channel progression 32->64->128->256->512->...
      (the same rationale as Base/Variant1) - Block 1 (2 convs) uses the same
      32->64 as Base, Block 2 (3 convs) continues with 128->256->512
    - Pooling: kernel=2, stride=2 per block (56->28->14) - same rationale as Base/Variant1
    - Conv stride/padding, no hidden Dense after Flatten, etc. follow the same rationale as Base

    Input: (N, 1, 56, 56, 56)
    """

    def __init__(self, num_classes=3, in_channels=1, input_size=56):
        super().__init__()
        self.input_size = input_size

        # Block 1: Conv3D x2 (channels 1 -> 32 -> 64), ReLU after each conv
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool3d(kernel_size=2, stride=2)  # 56 -> 28
        self.bn1 = nn.BatchNorm3d(64)

        # Block 2: Conv3D x3 (channels 64 -> 128 -> 256 -> 512), ReLU after each conv
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv3d(256, 512, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool3d(kernel_size=2, stride=2)  # 28 -> 14
        self.bn2 = nn.BatchNorm3d(512)

        self.relu = nn.ReLU(inplace=True)  # stateless module with no parameters - reusing it is fine

        pooled_size = input_size // 4  # 56 -> 28 -> 14 (pooled twice)
        self.flatten_dim = 512 * pooled_size * pooled_size * pooled_size  # 512*14*14*14 = 1,404,928
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(self.flatten_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        """He initialization (suited to ReLU-family activations) - same project convention as CNN3D_Base"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool1(x)
        x = self.bn1(x)

        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))
        x = self.pool2(x)
        x = self.bn2(x)

        x = self.flatten(x)
        logits = self.classifier(x)
        return logits


class CNN3D_Variant3(nn.Module):
    """Ablation Study Stage 4 - Variant 3 (24-layer, paper-reported accuracy 89.43%/93.41%)

    [Quoted verbatim from the paper - Variant 3, Stage 4]
    "Variant 3 comprises a 24-layer architecture, starting with an input layer, two
    3D-conv layers, activation layers, a pooling layer, a BN layer, three 3D-conv
    layers, activation layers, a pooling layer, BN layer, two 3D-conv layers,
    activation layers, a pooling layer, a BN layer, and finally a flatten dense
    layer followed by a SoftMax layer, achieving the highest accuracy of 89.43%."

    [2026-07-24 re-confirmed - "input layer" and "two/three/two 3D-conv
    layers" are separate items]
    Re-parsing the text: "an input layer" and "two 3D-conv layers" are
    separate clauses split by a comma - the input layer itself is 1 conv
    (1->32), and the following "two/three/two" is the count of *additional*
    convs **excluding the input**. Only when counted this way do both of the
    following line up exactly:

    1) Conv count: input (1, 1->32) + Block 1 "two" (2, 32->64->128) + Block 2
       "three" (3, 128->256->512->1024) + Block 3 "two" (2, 1024->512->256)
       = 8 actual convs total, exactly matching Table 3 Study 1's
       "two/three/two" (=7, excluding input). The 8 actual convs also exactly
       match the Figure 2 diagram's list of filter counts
       (32,64,128,256,512,1024,512,256 - 8 values).
    2) Total of 24 layers: input(1) + [Block 1: 2 conv + 2 activation +
       1 pool + 1 BN = 6] + [Block 2: 3 conv + 3 activation + 1 pool + 1 BN = 8]
       + [Block 3: 2 conv + 2 activation + 1 pool + 1 BN = 6] + FC-1(1) +
       FC-2(1) + SoftMax(1) = 1+6+8+6+1+1+1 = **exactly 24**.
       Note: no activation is applied to the input layer (conv1) itself
       (Figure 2's Input Layer box has no "+ReLU" label, only the
       Conv3D-1/2 boxes do - without this condition the total becomes 25,
       which doesn't match 24).

    [2026-07-23~24 history of this judgment call] The previous version
    (up to 2026-07-23) treated "input layer" as a non-computational, purely
    conceptual item, and counted conv1 as the first of the "two 3D-conv
    layers" (Block 1 = conv1,conv2, 2 convs, stopping at channel 32->64,
    Block 3 = 512->256->128). That version also superficially matched
    "two/three/two" with 7 total convs (2+3+2), but didn't match the Figure 2
    diagram's channel progression (32-64-128-256-512-1024-512-256, 8 filter
    values) - 7 convs can't hold 8 channel values. This interpretation, which
    splits out "input layer" as its own separate conv, both better fits the
    text's sentence structure (parallel clauses separated by commas) and
    fully matches Figure 2's channel count, so it replaces the previous one.
    (provided by the user as C:\\Users\\user\\Downloads\\ablation_models (1).py, 2026-07-24)

    [Remaining inconsistency] CNN3D_Base/Variant1/Variant2 still use the
    previous convention (input = conv1 itself, not split out separately) -
    whether to unify this is left for a later decision.

    [Table 3 Study 2 grid-search-confirmed hyperparameters - visually verified from the paper's table]
    Pooling=Average, Activation=ReLU, Batch size=32 (Base/V1/V2 use 64),
    Flatten=Global max, Optimizer=Adam, Learning rate=0.001, Epoch=30
    (Accuracy 93.41%, Precision 95.76%, Recall 88.98%, F1 91.68%)

    Warning: the 2026-07-24 architecture change makes the shape incompatible
    with the previous checkpoint (max channel 512, gmp_dim=128) - that
    checkpoint can't be reused, retraining is required.

    Input: (N, 1, 56, 56, 56)
    """

    def __init__(self, num_classes=3, in_channels=1, input_size=56):
        super().__init__()
        self.input_size = input_size

        # Input Layer(1->32) + Block 1: Conv3D x2(32->64->128), matches Figure2 Input+Conv3D-1,2
        self.conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1)   # Input Layer (no activation)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.AvgPool3d(kernel_size=2, stride=2)  # 56 -> 28 (Study2: Average)
        self.bn1 = nn.BatchNorm3d(128)

        # Block 2: Conv3D x3 (channels 128 -> 256 -> 512 -> 1024), matches Figure2 Conv3D-3,4,5
        self.conv3 = nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv3d(256, 512, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv3d(512, 1024, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.AvgPool3d(kernel_size=2, stride=2)  # 28 -> 14
        self.bn2 = nn.BatchNorm3d(1024)

        # Block 3: Conv3D x2 (channels 1024 -> 512 -> 256), matches Figure2 Conv3D-6,7
        self.conv6 = nn.Conv3d(1024, 512, kernel_size=3, stride=1, padding=1)
        self.conv7 = nn.Conv3d(512, 256, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.AvgPool3d(kernel_size=2, stride=2)  # 14 -> 7
        self.bn3 = nn.BatchNorm3d(256)

        self.relu = nn.ReLU(inplace=True)

        # Flatten -> uses AdaptiveMaxPool3d(1) per the Study2-confirmed value (Global max)
        self.global_max_pool = nn.AdaptiveMaxPool3d(1)
        self.flatten = nn.Flatten()
        self.gmp_dim = 256  # only Block 3's final channel count (256) remains

        # FC-1, FC-2 (1000 each) in parallel -> concat (2000) -> SoftMax classifier (exactly as diagrammed)
        self.fc1 = nn.Linear(self.gmp_dim, 1000)
        self.fc2 = nn.Linear(self.gmp_dim, 1000)
        self.classifier = nn.Linear(2000, num_classes)

        self._init_weights()

    def _init_weights(self):
        """He initialization (suited to ReLU-family activations) - same project convention as CNN3D_Base"""
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        """[2026-07-24 added] Calling with return_features=True returns
        (logits, {"fc1":..., "fc2":..., "fv3":...}) - the same convention as
        CNN3D/ResNet3D in models.py. This lets
        04_Feature_Engineering/extract_features.py reuse this same code path
        when extracting FC-1/FC-2 for CCA (previously it reimplemented a
        whole separate forward pass, duplicating the same logic in two
        places - now unified into this one).
        """
        x = self.conv1(x)             # Input Layer - the Figure2 box has no +ReLU label (no activation applied)
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv2b(x))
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

        x = self.global_max_pool(x)
        x = self.flatten(x)

        fc1_feat = self.fc1(x)
        fc2_feat = self.fc2(x)
        fv3 = torch.cat([fc1_feat, fc2_feat], dim=1)

        logits = self.classifier(fv3)
        if return_features:
            return logits, {"fc1": fc1_feat, "fc2": fc2_feat, "fv3": fv3}
        return logits


def _expected_shapes(input_size=56, batch_size=2, num_classes=3, out_channels=64, num_pools=1):
    """A pure function kept separate so the shape arithmetic can be checked even without torch installed (for self-checks)."""
    pooled = input_size // (2 ** num_pools)
    flatten_dim = out_channels * pooled ** 3
    return {
        "input": (batch_size, 1, input_size, input_size, input_size),
        "after_convs": (batch_size, out_channels, input_size, input_size, input_size),
        "after_pool": (batch_size, out_channels, pooled, pooled, pooled),
        "flatten_dim": flatten_dim,
        "output": (batch_size, num_classes),
    }


if __name__ == "__main__":
    # When run in an environment with torch installed (the user's local GPU machine), verify actual forward-pass shapes
    base_shapes = _expected_shapes(out_channels=64, num_pools=1)
    variant2_shapes = _expected_shapes(out_channels=512, num_pools=2)
    print("[computed] Base expected shape:", base_shapes)
    print("[computed] Variant1 expected flatten_dim: 128 (Global max pooling - only the channel count remains, spatial info discarded)")
    print("[computed] Variant2 expected shape:", variant2_shapes)
    try:
        dummy = torch.randn(2, 1, 56, 56, 56)

        model = CNN3D_Base(num_classes=3)
        out = model(dummy)
        print(f"[runtime check] Base input={tuple(dummy.shape)} -> output={tuple(out.shape)}")
        assert out.shape == (2, 3), "Base output shape doesn't match expected"
        print("[passed] CNN3D_Base forward pass works correctly.")

        model1 = CNN3D_Variant1(num_classes=3)
        out1 = model1(dummy)
        print(f"[runtime check] Variant1 input={tuple(dummy.shape)} -> output={tuple(out1.shape)}")
        assert out1.shape == (2, 3), "Variant1 output shape doesn't match expected"
        print("[passed] CNN3D_Variant1 forward pass works correctly.")

        model2 = CNN3D_Variant2(num_classes=3)
        out2 = model2(dummy)
        print(f"[runtime check] Variant2 input={tuple(dummy.shape)} -> output={tuple(out2.shape)}")
        assert out2.shape == (2, 3), "Variant2 output shape doesn't match expected"
        print("[passed] CNN3D_Variant2 forward pass works correctly.")

        model3 = CNN3D_Variant3(num_classes=3)
        out3 = model3(dummy)
        print(f"[runtime check] Variant3 input={tuple(dummy.shape)} -> output={tuple(out3.shape)}")
        assert out3.shape == (2, 3), "Variant3 output shape doesn't match expected"
        print("[passed] CNN3D_Variant3 forward pass works correctly.")
    except NameError:
        print("[note] torch is not installed in this environment. Only the computed values were checked.")
