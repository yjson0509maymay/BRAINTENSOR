# -*- coding: utf-8 -*-
"""
inference.py - the inference layer used by 09_Service's Streamlit app (app.py).

[Runtime environment] Assumes the same local GPU/PyTorch environment as
03_Model_Training/train_ablation.py. The dev sandbox has a torch DLL loading
error, so direct execution couldn't be verified here.

[Prerequisite] At least one .pt checkpoint saved by train_ablation.py must
exist under 03_Model_Training/checkpoints/ (checkpoint saving was newly added
to train_ablation.py this round - earlier runs produced no .pt files).

[Input data scope - important] This demo doesn't yet have a pipeline for
uploading an arbitrary raw MRI and preprocessing it (registration/skull
stripping/N4/resizing). Since 01_Preprocessing is itself a separate pipeline
with multiple stages/versions (v1/v2/z-score), it isn't reimplemented here;
instead, "real model inference" is demonstrated by picking a subject from an
already-preprocessed 56^3 volume (01_Preprocessing's standard preprocessing
output folder). If raw-MRI upload support is needed, a preprocessing step
that calls the 01_Preprocessing pipeline directly should be added to this file.
"""
import csv
import os
import sys

import numpy as np
import torch
from scipy.ndimage import zoom

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
for _rel in ["02_Model_Definition", "03_Model_Training", "09_Service"]:
    _p = os.path.join(_ROOT, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ablation_models import CNN3D_Base, CNN3D_Variant1, CNN3D_Variant1_Untuned, CNN3D_Variant2, CNN3D_Variant3
from final_resnet import ResNet3D
from gradcam3d import GradCAM3D, get_target_layer

# [Added 2026-07-26] Added demo support for the final model (Variant3, the
# class-collapse-fixed version). Loading a checkpoint whose "variant" field is
# "variant3" automatically uses this class (matches the field name
# train_ablation.py saves exactly - do not rename the VARIANT_MODELS keys).
VARIANT_MODELS = {
    "base": CNN3D_Base,
    "variant1": CNN3D_Variant1,
    "variant1_untuned": CNN3D_Variant1_Untuned,
    "variant2": CNN3D_Variant2,
    "variant3": CNN3D_Variant3,
}
# [Added 2026-07-28] ResNet3D (Model-2) has a different constructor signature
# than the CNN family (no input_size argument, and its checkpoint has no
# "input_size" key either) - load_model() branches separately only when
# variant=="resnet3d" (same handling as analyze_split() in
# 05_Model_Evaluation/compute_confusion.py).
CLASS_NAMES = ["Control", "Prodromal", "PD"]

CHECKPOINT_DIR = os.path.join(_ROOT, "03_Model_Training", "checkpoints")
# Same default as train_ablation.py - the standard preprocessing output per 01_Preprocessing/README.md
DEFAULT_CSV = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
DEFAULT_IMAGE_DIR = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")


def list_checkpoints():
    """Returns the list of .pt files in checkpoints/, most recent first."""
    if not os.path.isdir(CHECKPOINT_DIR):
        return []
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".pt")]
    return sorted(files, reverse=True)


def load_model(checkpoint_filename, device="cpu"):
    """Loads checkpoints/<checkpoint_filename> and returns (model, checkpoint_dict)."""
    ckpt_path = os.path.join(CHECKPOINT_DIR, checkpoint_filename)
    checkpoint = torch.load(ckpt_path, map_location=device)
    variant = checkpoint["variant"]
    if variant == "resnet3d":
        model = ResNet3D(num_classes=checkpoint.get("num_classes", 3)).to(device)
    else:
        model_cls = VARIANT_MODELS[variant]
        model = model_cls(num_classes=checkpoint.get("num_classes", 3)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_sample_list(csv_path=DEFAULT_CSV, image_dir=DEFAULT_IMAGE_DIR):
    """Returns only the samples whose preprocessed volume file actually exists (for the dashboard's selection list)."""
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vol_path = os.path.join(image_dir, f"{row['sample_id']}.nii.gz")
            if os.path.exists(vol_path):
                rows.append(row)
    return rows


def load_volume(sample_id, image_dir=DEFAULT_IMAGE_DIR):
    """Loads a preprocessed 56^3 T2 volume. nibabel must be installed in the local environment."""
    import nibabel as nib
    path = os.path.join(image_dir, f"{sample_id}.nii.gz")
    return nib.load(path).get_fdata(dtype=np.float32)


def predict_with_cam(model, volume, device="cpu"):
    """Runs the model forward pass + Grad-CAM in one call.

    Returns a dict:
      - probs: {"Control": p0, "Prodromal": p1, "PD": p2}
      - pred_idx / pred_label
      - cam: a 0~1 heatmap resized to the same shape (56,56,56) as the original volume
    """
    model.eval()
    x = torch.tensor(volume, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,D,H,W)

    target_layer = get_target_layer(model)
    with GradCAM3D(model, target_layer) as cam_engine:
        cam, probs, pred_idx = cam_engine(x)

    zoom_factors = [s / c for s, c in zip(volume.shape, cam.shape)]
    cam_full = zoom(cam, zoom_factors, order=1)
    cam_full = np.clip(cam_full, 0.0, 1.0)

    return {
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
        "pred_idx": pred_idx,
        "pred_label": CLASS_NAMES[pred_idx],
        "cam": cam_full,
    }
