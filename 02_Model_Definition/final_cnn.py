# -*- coding: utf-8 -*-
"""
final_cnn.py - Final adopted CNN model: CNN3D (= alias for CNN3D_Variant3 in ablation_models.py).

[2026-07-27 split] Originally final_models.py held both the CNN3D alias and
ResNet3D together; split apart per the request to "separate the file into
final cnn and final resnet". See final_resnet.py for ResNet3D.

[2026-07-26 cleanup] This project's 3D-CNN pipeline stages:
  First-pass model (Stage 1) = CNN3D_Figure2 in cnn3d_figure2.py (a literal
    reproduction of the Figure 2 diagram)
  Final model (Stage 2/adopted) = CNN3D_Variant3 in ablation_models.py
    (the Table 3 Study 2 grid-search-confirmed configuration - Pooling=Average,
     Flatten=Global max, parallel FC-1/FC-2 branches - adopted as the version
     with the highest fidelity to the paper's reproduction; see
     02_Model_Definition/README.md for the detailed comparison)

Reason for keeping only an import alias here instead of duplicating the class
body: when the same code lives in two places, it's easy to fix one and forget
the other (something this project has actually run into a few times) - the
single source of truth for the architecture always stays ablation_models.py.

Current adopted checkpoint: checkpoints/ablation_variant3_20260726_035445_acc50.0.pt
(retrained with class-weighted loss + WeightedRandomSampler, selected by the
val_acc checkpoint, resolving the class-collapse issue - Test Acc 50.00%,
Control/Prodromal/PD recall=65%/38%/43%)
"""
import os
import sys
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from ablation_models import CNN3D_Variant3

# ============================================================
# Final model (CNN3D) - re-exported as-is from ablation_models.py's CNN3D_Variant3
# ============================================================
CNN3D = CNN3D_Variant3


if __name__ == "__main__":
    cnn = CNN3D()  # = CNN3D_Variant3
    x = torch.randn(2, 1, 56, 56, 56)
    logits, feats = cnn(x, return_features=True)
    print("CNN3D(final=Variant3) logits:", logits.shape, "| fv3:", feats["fv3"].shape, "| gmp_dim:", cnn.gmp_dim)
