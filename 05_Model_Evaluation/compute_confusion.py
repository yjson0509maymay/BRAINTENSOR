import os
import sys
import json
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score

_ROOT = r"D:\new tensor"
sys.path.insert(0, os.path.join(_ROOT, "02_Model_Definition"))
sys.path.insert(0, os.path.join(_ROOT, "03_Model_Training"))

from ablation_models import CNN3D_Base, CNN3D_Variant1, CNN3D_Variant1_Untuned, CNN3D_Variant2, CNN3D_Variant3
from final_resnet import ResNet3D
from cnn3d_figure2 import CNN3D_Figure2 as CNN3D_Figure2Legacy
from train_ablation import build_loaders

VARIANT_MODELS = {
    "base": CNN3D_Base,
    "variant1": CNN3D_Variant1,
    "variant1_untuned": CNN3D_Variant1_Untuned,
    "variant2": CNN3D_Variant2,
    "variant3": CNN3D_Variant3,
}
# [2026-07-23 added] ResNet3D's constructor signature differs from the 5
# ablation models (no input_size argument, and the checkpoint doesn't store
# an "input_size" key either) - handled as a separate branch.
# [2026-07-24 added] The first-pass/Figure2 model is also handled as a
# separate branch for the same reason (no input_size argument - it's a
# distinct class in a different file from the CNN3D_* classes in
# ablation_models.py).
# [2026-07-26 file split, 2026-07-27 filename update] Originally the
# first-pass model and the final model lived together in one models.py, but
# this was split into cnn3d_figure2.py (first-pass) /
# final_cnn.py+final_resnet.py (final = CNN3D_Variant3 alias / ResNet3D).
# ckpt["variant"]=="cnn3d" (a first-pass/Figure2 model checkpoint) must be
# loaded via cnn3d_figure2.CNN3D_Figure2 - loading it with final_cnn.CNN3D
# (=Variant3) leaves a shape mismatch.


def analyze_split(ckpt_path, split="test"):
    """[2026-07-24 added] Picks one of split={"train","val","test"} and computes
    accuracy/precision/recall/f1 (macro+weighted)/confusion matrix/per-class
    prediction counts for that set. A generalized version of the previous
    analyze() (test-only) - used to fill in the val/train metrics that were
    "N/A" in the Best Validation sheet, by re-running inference with the
    saved checkpoint (best-epoch weights) rather than retraining."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be one of train/val/test (got: {split})")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    variant = ckpt["variant"]
    hp = ckpt["hyperparams"]
    class_names = ckpt["class_names"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if variant == "resnet3d":
        model = ResNet3D(num_classes=ckpt["num_classes"]).to(device)
    elif variant == "cnn3d":
        model = CNN3D_Figure2Legacy(num_classes=ckpt["num_classes"]).to(device)
    else:
        model_cls = VARIANT_MODELS[variant]
        model = model_cls(num_classes=ckpt["num_classes"], input_size=ckpt["input_size"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    csv_path = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
    image_dir = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")
    train_loader, val_loader, test_loader = build_loaders(csv_path, image_dir, hp["batch_size"], hp["seed"])
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[split]

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_labels.extend(y.numpy().tolist())

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    acc = accuracy_score(all_labels, all_preds)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
    pred_counts = {class_names[i]: all_preds.count(i) for i in range(len(class_names))}

    result = {
        "variant": variant,
        "checkpoint": ckpt_path,
        "split": split,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "accuracy": acc,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "f1_macro": f_macro,
        "precision_weighted": p_weighted,
        "recall_weighted": r_weighted,
        "f1_weighted": f_weighted,
        "pred_counts": pred_counts,
    }
    return result


def analyze(ckpt_path):
    """Kept for compatibility with existing callers (build_report.py, etc.) - analyzes the test split."""
    return analyze_split(ckpt_path, split="test")


if __name__ == "__main__":
    ckpt_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    result = analyze(ckpt_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
