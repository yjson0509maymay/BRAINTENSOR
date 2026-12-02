# -*- coding: utf-8 -*-
"""
train_resnet.py - training script for the Improved 3D-ResNet (Model-2, paper Figure 3)

Trains the ResNet3D (15-layer, 5 Residual Blocks x 3 units each) defined in
02_Model_Definition/models.py on the 303-subject PPMI T2 data. Uses the same
data/preprocessing as train_ablation.py (01_Preprocessing/전처리_ref21order_v1)
and the same training-stabilization techniques (gradient clipping, classifier
init-scale calibration, val_loss-based best-checkpoint/early-stopping).

[Direct quote from the paper - Figure 3]
"This neural network architecture is composed of 15 layers, including an input
layer, two conv3D blocks, five residual blocks with max-pooling layers, a fully
connected layer, and a SoftMax layer. Each 'conv3D block' consists of a 3D conv
layer, BN, and ReLU activation layers. The residual block contains three residual
units, each comprised of two 3D Conv layers, BN, and ReLU activation layers...
skip connection... adds the input to the output of the last ReLU layer."

[2026-07-22 correction] Belatedly discovered that paper Table 5 ("Comparison of
training and validation details for 3D CNN and 3D ResNet Models") specifies
ResNet-specific training settings - previously this project had just reused the
same lr (0.001) as CNN as its own decision, but the table separately specifies
the 3D ResNet's Learning rate as **0.0001** (10x smaller than CNN's 0.001). A
full 30-epoch run (~5.5 hours) at lr=0.001 suffered severe instability - val_loss
blew up to 26 million and train_acc stayed stuck in the 30%s for the entire 30
epochs - and this lr mistake was very likely one of the causes. Re-run after
correcting to lr=0.0001.
- Table 5 also specifies k-fold cross validation=5 (for both CNN and ResNet),
  which is a different methodology from what this project has used so far
  (single holdout 70/15/15 for everything including CNN) - whether to switch to
  k-fold needs a separate decision (not yet reflected in this script).
- batch_size=32 and weight_decay=0.0001 (matches Table 5's "L2 Regularization")
  are kept. batch_size itself is not specified in Table 5, so it remains this
  project's own choice.

[Paper target] Model-2 (ResNet, FC-4 features classified by Gradient Boosting) 90.0%
(Note: that figure is with a GB classifier, while this script measures the
ResNet's own SoftMax classification accuracy - not directly comparable, for
reference only)
"""
import argparse
import os
import sys
import json
import time

import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
for _rel in ["02_Model_Definition", "03_Model_Training"]:
    _p = os.path.join(_ROOT, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from final_resnet import ResNet3D
from train_ablation import (
    build_loaders, build_loaders_from_samples, calibrate_classifier_scale, run_epoch,
    evaluate_final, train_loop, _macro_prf,
)
from dataset import get_kfold_splits_with_val

PAPER_TARGET_ACC = 0.90  # Model-2, when using the GB classifier (reference only - not directly comparable)


def run_kfold_resnet(args):
    """[Added 2026-07-23] Same purpose as train_ablation.run_kfold() (reproducing
    Table 5's "k-fold CV=5") - kept as a separate function since ResNet doesn't use
    the VARIANT_MODELS dict structure. The training logic itself (train_loop) reuses
    the exact same function as CNN ablation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    fold_summaries = []
    fold_records = []
    kfold_t0 = time.time()

    for fold_idx, (train_samples, val_samples, test_samples) in enumerate(
        get_kfold_splits_with_val(args.csv_path, k=args.kfold, seed=args.seed)
    ):
        fold_no = fold_idx + 1
        print(f"\n{'='*20} [Fold {fold_no}/{args.kfold}] resnet3d {'='*20}")
        torch.manual_seed(args.seed + fold_idx)

        train_loader, val_loader, test_loader = build_loaders_from_samples(
            train_samples, val_samples, test_samples, args.image_dir, args.batch_size
        )

        model = ResNet3D(num_classes=3).to(device)
        n_params = sum(p_.numel() for p_ in model.parameters())

        loop_result = train_loop(
            model, train_loader, val_loader, device, lr=args.lr, weight_decay=args.weight_decay,
            epochs=args.epochs, grad_clip_norm=args.grad_clip_norm, patience=args.patience,
            min_epochs=args.min_epochs, calibrate_init=args.calibrate_init,
            log_prefix=f"  [Fold {fold_no}] ",
        )

        criterion = nn.CrossEntropyLoss()
        test_result = evaluate_final(model, test_loader, device, criterion, f"Fold {fold_no} Test")
        test_result["best_epoch"] = loop_result["best_epoch"]
        test_result["best_val_acc"] = loop_result["best_val_acc"]

        fold_summary = {
            "fold": fold_no, "n_params": n_params,
            "actual_epochs": loop_result["actual_epochs"], "best_epoch": loop_result["best_epoch"],
            "best_val_acc": round(loop_result["best_val_acc"], 4),
            "test_accuracy": round(test_result["accuracy"], 4),
            "test_precision_macro": round(test_result.get("precision_macro", float("nan")), 4),
            "test_recall_macro": round(test_result.get("recall_macro", float("nan")), 4),
            "test_f1_macro": round(test_result.get("f1_macro", float("nan")), 4),
            "elapsed_sec": round(loop_result["elapsed"], 1),
        }
        fold_summaries.append(fold_summary)
        fold_records.append({
            "fold": fold_no, "summary": fold_summary,
            "history": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in loop_result["history"]
            ],
        })
        print(f"  [Fold {fold_no} result] Acc={fold_summary['test_accuracy']*100:.2f}% "
              f"Precision={fold_summary['test_precision_macro']*100:.2f}% "
              f"Recall={fold_summary['test_recall_macro']*100:.2f}% "
              f"F1={fold_summary['test_f1_macro']*100:.2f}%  best_epoch={fold_summary['best_epoch']}")

        checkpoints_dir = os.path.join(_ROOT, "03_Model_Training", "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)
        ts_fs = time.strftime("%Y%m%d_%H%M%S")
        ckpt_path = os.path.join(
            checkpoints_dir,
            f"resnet3d_kfold{args.kfold}_fold{fold_no}_{ts_fs}_acc{fold_summary['test_accuracy']*100:.1f}.pt",
        )
        torch.save({
            "variant": "resnet3d", "model_state_dict": loop_result["best_state"],
            "num_classes": 3, "class_names": ["Control", "Prodromal", "PD"],
            "kfold": args.kfold, "fold": fold_no,
            "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                             "weight_decay": args.weight_decay, "grad_clip_norm": args.grad_clip_norm,
                             "calibrate_init": args.calibrate_init, "seed": args.seed},
            "test_accuracy": test_result["accuracy"],
            "test_precision_macro": test_result.get("precision_macro"),
            "test_recall_macro": test_result.get("recall_macro"),
            "test_f1_macro": test_result.get("f1_macro"),
            "best_epoch": loop_result["best_epoch"],
        }, ckpt_path)

    kfold_elapsed = time.time() - kfold_t0

    def _mean_std(key):
        vals = [fs[key] for fs in fold_summaries if fs[key] == fs[key]]
        if not vals:
            return float("nan"), float("nan")
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        return mean, var ** 0.5

    agg = {}
    for key in ["test_accuracy", "test_precision_macro", "test_recall_macro", "test_f1_macro"]:
        mean, std = _mean_std(key)
        agg[key + "_mean"] = round(mean, 4)
        agg[key + "_std"] = round(std, 4)

    print(f"\n{'='*20} [K-Fold(k={args.kfold}) aggregate result - resnet3d] {'='*20}")
    print(f"Accuracy : {agg['test_accuracy_mean']*100:.2f}% ± {agg['test_accuracy_std']*100:.2f}%p")
    print(f"Precision: {agg['test_precision_macro_mean']*100:.2f}% ± {agg['test_precision_macro_std']*100:.2f}%p")
    print(f"Recall   : {agg['test_recall_macro_mean']*100:.2f}% ± {agg['test_recall_macro_std']*100:.2f}%p")
    print(f"F1       : {agg['test_f1_macro_mean']*100:.2f}% ± {agg['test_f1_macro_std']*100:.2f}%p")
    print(f"Total elapsed: {kfold_elapsed:.1f}s ({kfold_elapsed/3600:.2f}h)")

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    timestamp_fs = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(_ROOT, "03_Model_Training", "results")
    os.makedirs(results_dir, exist_ok=True)
    acc_tag = f"{agg['test_accuracy_mean']*100:.1f}"
    out_path = os.path.join(results_dir, f"kfold_resnet3d_k{args.kfold}_{timestamp_fs}_acc{acc_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "timestamp": timestamp, "variant": "resnet3d", "kfold": args.kfold,
                "hyperparams": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                                 "weight_decay": args.weight_decay, "grad_clip_norm": args.grad_clip_norm,
                                 "calibrate_init": args.calibrate_init, "seed": args.seed,
                                 "patience": args.patience, "min_epochs": args.min_epochs},
                "n_folds": args.kfold, "elapsed_sec": round(kfold_elapsed, 1),
                **agg,
            },
            "fold_summaries": fold_summaries,
            "fold_records": fold_records,
        }, f, ensure_ascii=False, indent=2)
    print(f"K-Fold aggregate result JSON saved: {out_path}")


def main():
    p = argparse.ArgumentParser(description="Train the Improved 3D-ResNet (Model-2)")
    p.add_argument("--csv_path", type=str, default=os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv"))
    p.add_argument("--image_dir", type=str, default=os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--weight_decay", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_epochs", type=int, default=15)
    p.add_argument("--no_calibrate_init", action="store_false", dest="calibrate_init", default=True)
    # [Added 2026-07-26] Overfitting countermeasure (Best Validation sheet showed
    # Train Acc 65.09% vs Val Acc 46.67%) - trying Dropout + Data Augmentation
    # together. Neither is in paper Table 5, so both are this project's own
    # decisions and only take effect when explicitly enabled (no default-on).
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Dropout probability between ResNet3D's FC-4 and classifier (default 0=off). 0.5 recommended for overfitting countermeasure")
    p.add_argument("--augment", action="store_true", default=False,
                   help="Apply dataset.augment_volume_3d (rotation/flip/scale/noise) to train")
    # [Added 2026-07-27] This option already existed in train_ablation.py but was
    # missing from this script - confirmed by measurement (from a dropout+augment
    # re-training run) that val_acc swings wildly between 26-53% across the 30
    # epochs, and picking by lowest val_loss selects a mid-performance epoch
    # (46.67%) while passing over a better epoch (51.11%) - the same pattern
    # already seen with Variant3.
    p.add_argument("--checkpoint_metric", type=str, default="val_loss", choices=["val_loss", "val_acc"],
                   help="Criterion for selecting the best checkpoint. val_loss (default) or val_acc")
    # [Added 2026-07-23] Same purpose as train_ablation.py - reflects Table5's "k-fold CV=5"
    p.add_argument("--kfold", type=int, default=None, choices=[5, 10, 15],
                   help="If set, reproduces Table5's k-fold CV (trains per fold, aggregates results). If unset, uses the existing single holdout")
    args = p.parse_args()

    if args.kfold:
        run_kfold_resnet(args)
        return

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader = build_loaders(
        args.csv_path, args.image_dir, args.batch_size, args.seed,
        use_augmentation=args.augment,
    )

    model = ResNet3D(num_classes=3, dropout=args.dropout).to(device)
    if args.dropout > 0:
        print(f"[Dropout] p={args.dropout} between FC-4 and classifier")
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"[Model] resnet3d (ResNet3D), param count={n_params:,}")

    # [2026-07-23 refactor] Unified the training loop onto train_ablation.train_loop() -
    # per-epoch precision/recall/f1 (macro) are now also recorded (now comparable
    # with a teammate's training_history_ResNet.csv in the same format).
    loop_result = train_loop(
        model, train_loader, val_loader, device, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, grad_clip_norm=args.grad_clip_norm, patience=args.patience,
        min_epochs=args.min_epochs, calibrate_init=args.calibrate_init,
        checkpoint_metric=args.checkpoint_metric,
    )
    history = loop_result["history"]
    best_epoch = loop_result["best_epoch"]
    best_val_acc = loop_result["best_val_acc"]
    best_val_loss = loop_result["best_val_loss"]
    best_state = loop_result["best_state"]
    elapsed = loop_result["elapsed"]
    actual_epochs = loop_result["actual_epochs"]
    print(f"\nTotal training time: {elapsed:.1f}s")
    print(f"\n[Checkpoint selection] Best validation epoch = {best_epoch}/{actual_epochs} "
          f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}, {best_val_acc*100:.2f}%) - evaluating test with these weights")

    criterion = nn.CrossEntropyLoss()
    test_result = evaluate_final(model, test_loader, device, criterion, "Test")
    test_result["best_epoch"] = best_epoch
    test_result["best_val_acc"] = best_val_acc

    print("\n" + "=" * 60)
    print(f"Reference: paper Model-2 (ResNet FC-4 features -> Gradient Boosting classification) target accuracy = {PAPER_TARGET_ACC*100:.1f}%")
    print("(This script measures ResNet's own SoftMax classification result, not directly comparable to the GB result - for reference only)")
    print(f"Our ResNet SoftMax classification Accuracy = {test_result['accuracy']*100:.2f}%")
    print("=" * 60)

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    timestamp_fs = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(_ROOT, "03_Model_Training", "results")
    os.makedirs(results_dir, exist_ok=True)
    acc_tag = f"{test_result['accuracy']*100:.1f}"
    out_path = os.path.join(results_dir, f"resnet3d_{timestamp_fs}_acc{acc_tag}.json")

    summary = {
        "timestamp": timestamp,
        "model": "resnet3d",
        "hyperparams": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "grad_clip_norm": args.grad_clip_norm,
            "calibrate_init": args.calibrate_init, "seed": args.seed,
            "patience": args.patience, "min_epochs": args.min_epochs,
            "dropout": args.dropout, "augment": args.augment,
            "checkpoint_metric": args.checkpoint_metric,
        },
        "n_params": n_params,
        "actual_epochs": actual_epochs,
        "early_stopped": actual_epochs < args.epochs,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "test_accuracy": round(test_result["accuracy"], 4),
        "test_precision_macro": round(test_result.get("precision_macro", float("nan")), 4),
        "test_recall_macro": round(test_result.get("recall_macro", float("nan")), 4),
        "test_f1_macro": round(test_result.get("f1_macro", float("nan")), 4),
        "elapsed_sec": round(elapsed, 1),
        "paper_model2_gb_accuracy": PAPER_TARGET_ACC,
    }
    history_rounded = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in epoch_row.items()}
        for epoch_row in history
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "test_result": test_result, "history": history_rounded}, f,
                   ensure_ascii=False, indent=2)
    print(f"Detailed result JSON saved: {out_path}")

    checkpoints_dir = os.path.join(_ROOT, "03_Model_Training", "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoints_dir, f"resnet3d_{timestamp_fs}_acc{acc_tag}.pt")
    torch.save({
        "variant": "resnet3d",
        "model_state_dict": best_state,
        "num_classes": 3,
        "class_names": ["Control", "Prodromal", "PD"],
        "hyperparams": summary["hyperparams"],
        "test_accuracy": test_result["accuracy"],
        "test_precision_macro": test_result.get("precision_macro"),
        "test_recall_macro": test_result.get("recall_macro"),
        "test_f1_macro": test_result.get("f1_macro"),
        "best_epoch": best_epoch,
        "timestamp": timestamp,
    }, ckpt_path)
    print(f"Checkpoint saved (for feature extraction/inference): {ckpt_path}")


if __name__ == "__main__":
    main()
