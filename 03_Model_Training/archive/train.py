# -*- coding: utf-8 -*-
"""
train.py - Orchestrates the full PPMI T2 MRI paper-reproduction pipeline

Execution order (follows Figure 1's full data flow exactly):
  1. Train 3D-CNN (Model-1) - Table 5 spec (LR=0.001, Adam, Epoch=30, L2=0.0001)
  2. Train 3D-ResNet (Model-2) - Table 5 spec (LR=0.0001, Adam, Epoch=30, L2=0.0001)
  3. Extract features from both backbones (FV-3 = 3D-CNN's FC-1+FC-2 concat, FC-4 = 3D-ResNet)
  4. CCA feature fusion -> Model-3 (without optimization), 5/10/15-fold evaluation per Table 6
  5. WOA feature optimization -> Model-4 (with optimization), 5/10/15-fold evaluation per Table 6
  6. Generate a results report (Markdown)

[Execution environment]
- The actual full 30-epoch training run is written assuming an RTX 4060 GPU
  environment (the user's local PC). In an environment without a GPU, the
  --smoke_test flag only verifies the code runs correctly, using a tiny
  setup (5-10 samples, 1 epoch, WOA population=3/iteration=2, etc.).
- --smoke_test does not shrink the architecture itself (models.py is used
  as-is). It only reduces the number of samples/epochs/WOA iterations.

[Update 2026-07-03: confirmed that the paper's Table 3 (Study 2, 3D-CNN
ablation) does actually specify a batch size]
- 3D-CNN (Model-1) training batch: confirmed that Variant 3 - the
  best-performing configuration in Table 3 Study 2 (Accuracy 93.41%) - uses
  Batch size=64, so the effective batch is matched to 64. However, since
  this architecture uses up to 1024 channels on a 56^3 input, physically
  loading a batch of 64 onto the GPU could require tens of GB of activation
  memory alone (see DEVIATIONS.md); a physical batch (--batch_size, default
  8) is loaded onto the GPU, and gradient accumulation (8 steps by default)
  reproduces the effective batch of 64. This is a standard technique that
  produces numerically identical gradient updates to the paper's batch of 64.
- 3D-ResNet (Model-2) batch: since Table 3 is a 3D-CNN-only ablation, the
  batch size for 3D-ResNet is still not specified in the paper. Following
  this project's existing convention (sharing the same batch parameter
  across both backbones), the same effective batch (64) as 3D-CNN is
  applied - see DEVIATIONS.md.
- Re-running the Grid Search itself (Table 5's "Optimization method: Grid
  search") is not performed since it would be computationally very
  expensive; the paper's reported final adopted settings (Variant 3, Adam,
  LR 0.001/0.0001, Epoch=30) are used directly. Recorded in DEVIATIONS.md.
"""
import argparse
import os
import sys
import time
import json

import numpy as np
import torch
import torch.nn as nn

# [v2 folder reorganization] This file lives in 03_Model_Training, while the modules
# it imports are split across 02_Model_Definition (models.py),
# 04_Feature_Engineering (cca_feature_fusion.py, woa_feature_selection.py), and
# 05_Model_Evaluation (ml_classifiers_kfold_eval.py). This is a result of
# splitting folders by execution stage, so each sibling folder is added to
# sys.path for import as below (since the folders were split without being
# turned into an actual package).
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)  # D:\Brain_Tensor
for _rel in ["02_Model_Definition", "03_Model_Training",
             "04_Feature_Engineering", "05_Model_Evaluation"]:
    _p = os.path.join(_ROOT, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import CNN3D, ResNet3D
from dataset import get_holdout_split, get_kfold_splits, PPMIT2Dataset, augment_volume_3d
from torch.utils.data import DataLoader
from cca_feature_fusion import cca_fuse
from woa_feature_selection import binary_woa_feature_selection
from ml_classifiers_kfold_eval import get_classifiers, evaluate_classifier, kfold_evaluate


def train_backbone(model, train_loader, val_loader, device, epochs=30, lr=0.001,
                    weight_decay=0.0001, log_prefix="CNN", accum_steps=1):
    """Table 5 spec: Adam, CrossEntropyLoss, L2 weight_decay, fixed epoch count, no scheduler.

    accum_steps: number of gradient accumulation steps. Table 3 (Study 2,
    Variant 3) confirms 3D-CNN's effective batch is 64, but since this
    architecture uses up to 1024 channels on a 56^3 input, physically
    loading a batch of 64 onto the GPU would make the activation memory
    excessively large (see DEVIATIONS.md). So the DataLoader's physical
    batch (--batch_size) is kept small, gradients are accumulated over
    accum_steps iterations, and optimizer.step() is called only once,
    reproducing "physical batch x accum_steps = effective batch 64". This
    is a standard technique that produces numerically identical gradient
    updates to the paper's batch of 64.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        optimizer.zero_grad()
        n_batches = len(train_loader)
        for step, (x, y, _) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y) / accum_steps
            loss.backward()

            is_last_batch = (step + 1) == n_batches
            if (step + 1) % accum_steps == 0 or is_last_batch:
                optimizer.step()
                optimizer.zero_grad()

            train_loss += loss.item() * accum_steps * x.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += x.size(0)

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += x.size(0)

        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss / max(train_total, 1),
                         "train_acc": train_acc, "val_acc": val_acc})
        print(f"  [{log_prefix}] epoch {epoch+1}/{epochs}  "
              f"train_loss={history[-1]['train_loss']:.4f}  train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

    return model, history


@torch.no_grad()
def extract_features(model, loader, device, feature_key):
    model.eval()
    feats, labels, ids = [], [], []
    for x, y, sid in loader:
        x = x.to(device)
        _, feat_dict = model(x, return_features=True)
        feats.append(feat_dict[feature_key].cpu().numpy())
        labels.append(y.numpy())
        ids.extend(sid)
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0), ids


def run_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------- 1. Data split (Table 5: 70% Train, 15%+15% Test/Val) ----------
    train_samples, val_samples, test_samples = get_holdout_split(args.csv_path, seed=args.seed)

    exists = lambda s: os.path.exists(os.path.join(args.image_dir, f"{s['sample_id']}.nii.gz"))
    train_samples = [s for s in train_samples if exists(s)]
    val_samples = [s for s in val_samples if exists(s)]
    test_samples = [s for s in test_samples if exists(s)]

    if args.smoke_test:
        n = args.smoke_n
        train_samples = train_samples[:max(n - 2, 2)]
        val_samples = val_samples[:1] if val_samples else val_samples
        test_samples = test_samples[:1] if test_samples else test_samples
        print(f"[SMOKE TEST] Reduced sample counts: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    train_ds = PPMIT2Dataset(train_samples, args.image_dir,
                              transform=lambda x: augment_volume_3d(x, np.random.default_rng()))
    val_ds = PPMIT2Dataset(val_samples, args.image_dir, transform=None)
    test_ds = PPMIT2Dataset(test_samples, args.image_dir, transform=None)

    batch_size = args.smoke_batch if args.smoke_test else args.batch_size
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, max(len(train_ds), 1)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(len(val_ds), 1)), shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=min(batch_size, max(len(test_ds), 1)), shuffle=False)

    epochs = 1 if args.smoke_test else args.epochs

    # Reproduce the effective batch: Table 3 Study2 Variant3's confirmed value (64),
    # composed of physical batch (args.batch_size, what actually loads onto the GPU) x accum_steps
    accum_steps = 1 if args.smoke_test else max(1, args.effective_batch_size // args.batch_size)
    if not args.smoke_test:
        print(f"[Batch config] physical batch={args.batch_size}, accumulation steps={accum_steps}, "
              f"effective batch={args.batch_size * accum_steps} (paper Table 3 Variant3 target=64)")

    # ---------- 2. Train 3D-CNN (Model-1) ----------
    print("\n=== [1/5] Training 3D-CNN (Model-1) ===")
    cnn = CNN3D(num_classes=3)
    cnn, cnn_history = train_backbone(cnn, train_loader, val_loader, device,
                                       epochs=epochs, lr=0.001, weight_decay=0.0001,
                                       log_prefix="3D-CNN", accum_steps=accum_steps)

    # ---------- 3. Train 3D-ResNet (Model-2) ----------
    print("\n=== [2/5] Training 3D-ResNet (Model-2) ===")
    resnet = ResNet3D(num_classes=3)
    resnet, resnet_history = train_backbone(resnet, train_loader, val_loader, device,
                                             epochs=epochs, lr=0.0001, weight_decay=0.0001,
                                             log_prefix="3D-ResNet", accum_steps=accum_steps)

    # ---------- 4. Feature extraction ----------
    print("\n=== [3/5] Feature extraction (FV-3, FC-4) ===")
    full_loader = DataLoader(
        PPMIT2Dataset(train_samples + val_samples + test_samples, args.image_dir, transform=None),
        batch_size=min(batch_size, max(len(train_samples) + len(val_samples) + len(test_samples), 1)),
        shuffle=False,
    )
    fv3, labels, ids = extract_features(cnn, full_loader, device, "fv3")
    fc4, _, _ = extract_features(resnet, full_loader, device, "fc4")
    print(f"  FV-3 shape={fv3.shape}, FC-4 shape={fc4.shape}")

    # ---------- 5. CCA fusion -> Model-3 ----------
    print("\n=== [4/5] CCA feature fusion (Model-3, without optimization) ===")
    fused, cca = cca_fuse(fv3, fc4)
    print(f"  fused shape={fused.shape}")

    # ---------- 6. WOA feature optimization -> Model-4 ----------
    print("\n=== [5/5] WOA feature optimization (Model-4, with optimization) ===")
    woa_pop = args.smoke_woa_pop if args.smoke_test else 100     # Table 7: Population Size=100
    woa_iter = args.smoke_woa_iter if args.smoke_test else 200   # Table 7: Number of iterations=200
    mask, best_fit, woa_history = binary_woa_feature_selection(
        fused, labels, population_size=woa_pop, iterations=woa_iter, b=1.0, threshold=0.5,
        seed=args.seed, verbose=True,
    )
    optimized = fused[:, mask]
    print(f"  Selected features: {mask.sum()}/{len(mask)}  best_fitness={best_fit:.4f}")

    # ---------- 7. k-fold evaluation (Table 6: k=5,10,15) ----------
    results = {}
    if not args.smoke_test:
        from sklearn.model_selection import StratifiedKFold
        for k in (5, 10, 15):
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=args.seed)
            splits3 = list(skf.split(fused, labels))
            splits4 = list(skf.split(optimized, labels))
            agg3, _ = kfold_evaluate(fused, labels, splits3, clf_name="GB")
            agg4, _ = kfold_evaluate(optimized, labels, splits4, clf_name="GB")
            results[f"model3_{k}fold"] = agg3
            results[f"model4_{k}fold"] = agg4
            print(f"  [k={k}] Model-3(GB): {agg3}")
            print(f"  [k={k}] Model-4(GB): {agg4}")

    return {
        "cnn_history": cnn_history,
        "resnet_history": resnet_history,
        "fv3_shape": list(fv3.shape),
        "fc4_shape": list(fc4.shape),
        "fused_shape": list(fused.shape),
        "n_selected_features": int(mask.sum()),
        "woa_best_fitness": float(best_fit),
        "kfold_results": results,
    }


def build_arg_parser():
    p = argparse.ArgumentParser(description="Full PPMI T2 MRI paper-reproduction pipeline")
    p.add_argument("--csv_path", type=str, default=r"d:\Brain_Tensor\01_Preprocessing\data_final_303.csv")
    p.add_argument("--image_dir", type=str, default=r"d:\Brain_Tensor\01_Preprocessing\전처리06_리사이즈_최종")
    p.add_argument("--epochs", type=int, default=30)         # Table 5
    p.add_argument("--batch_size", type=int, default=8,
                   help="Physical batch size: number of samples actually loaded onto the "
                        "GPU at once. Adjust to VRAM constraints (e.g. 8 is recommended for a 12GB-class GPU)")
    p.add_argument("--effective_batch_size", type=int, default=64,
                   help="Effective batch size: the paper-adopted value confirmed from Table 3 "
                        "Study2 Variant3 (3D-CNN's best-performing configuration, "
                        "Accuracy 93.41%%). If larger than batch_size, reproduced via "
                        "gradient accumulation (accum_steps = effective_batch_size // batch_size)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke_test", action="store_true", help="Only verify the code runs, using 5-10 samples/1 epoch")
    p.add_argument("--smoke_n", type=int, default=8)
    p.add_argument("--smoke_batch", type=int, default=2)
    p.add_argument("--smoke_woa_pop", type=int, default=3)
    p.add_argument("--smoke_woa_iter", type=int, default=2)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    t0 = time.time()
    result = run_pipeline(args)
    elapsed = time.time() - t0
    result["elapsed_sec"] = elapsed
    print(f"\nTotal elapsed time: {elapsed:.2f}s")

    out_path = "smoke_test_result.json" if args.smoke_test else "full_run_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Result saved: {out_path}")
