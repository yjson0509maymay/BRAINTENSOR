# -*- coding: utf-8 -*-
"""
train_ablation.py - Training script for reproducing the Ablation Study (Table 3, Study 1)

Trains CNN3D_Base from 02_Model_Definition/ablation_models.py (8-layer, paper-reported
accuracy 82.02%) on the actual 303-subject PPMI T2 data (data_final_303.csv), and
prints Train/Val/Test accuracy and Precision/Recall/F1.

[Execution environment]
- This script is written assuming it will run on a local GPU (e.g. RTX 4060).
  The dev sandbox does not have PyTorch installed, so only shape calculations were
  verified here (see ablation_models.py) — the actual forward pass / training run
  was not verified.

[2026-07 update: confirmed that the paper's Table 3 (Study 2, Base model column)
does in fact specify the Base model hyperparameters — an earlier note had
incorrectly judged this as "not specified"]
[2026-07-21 re-correction] At the time of that first check, the batch size was read
as 32, but re-rendering the table at higher resolution and re-checking showed the
actual checkmark was **Base=64** (Variant3 is 32 — the two were misread as swapped).
Corrected values below:
- Re-checking the checkmarks in the Base model column of the paper's Table 3 Study 2:
  Pooling=Max, Activation=ReLU, **Batch size=64**, Flatten=Flatten (not Global max),
  Optimizer=Adam, **Learning rate=0.01**, Epoch=30 — all of these are in fact specified.
  Because of this misreading, every Base experiment had been running with the wrong
  batch=32 — needs correcting to batch=64 and re-running (see VARIANT_DEFAULT_HP).
- The accuracy comparison target also splits into two:
  · Study 1 (architecture search, before hyperparameter tuning): 82.02%
  · Study 2 (after the hyperparameter tuning above): 84.96%, Precision 87.34%, Recall 81.54%, F1 85.32%
  This script uses Study 2's tuned hyperparameters, so 84.96% is the more appropriate
  comparison target (82.02% only compares the pre-tuning architecture, with different
  hyperparameters).

[Values still unspecified by the paper, decided independently by this project]
- Data splitting reuses get_holdout_split() from dataset.py as-is
  (70/15/15, subject-level stratified, seed=42 fixed — for project-wide consistency).
- Weight decay (L2): Table 3 Study 2 has no such entry at all, still unspecified. Reused
  the value from Table 5 (Variant3 training settings) (0.0001) — weak justification, but
  kept for project-wide consistency.

[2026-07 addition: after observing logit/loss blowup (epoch-1 loss in the thousands) +
severe overfitting (train_acc 100%, test_acc 34.78% vs. the paper's Study 2 target of
84.96%) on the first base-variant run, the following was added]
- Gradient clipping (max_norm=1.0): not mentioned anywhere in the paper (not even
  whether it exists or not). In CNN3D_Base, the single giant classifier
  flatten(1,404,928) -> Linear(3) accounts for 98.7% of all parameters, so at
  lr=0.01 (the paper's stated Study 2 value), logits blow up easily from Adam
  updates alone (observed: epoch-1 val_loss=8172). The paper-specified
  hyperparameters (lr/batch/epoch, etc.) are left untouched; only an
  implementation detail for training stability was added — the same kind of
  "paper-unspecified, decided independently" item as weight_decay.
- Best-validation-checkpoint selection: even though the paper's Table 5 literally
  states "Selected the optimal hyperparameters based on best validation
  performance," the previous implementation used the last epoch's (30) weights
  as-is for testing — which actually contradicts the paper's stated procedure.
  Changed so the epoch with the highest val accuracy has its weights saved and
  that checkpoint is used to evaluate test — this improves how faithfully the
  paper is reproduced and is not a hyperparameter change.

[2026-07-19 addition: even after applying gradient clipping / checkpoint selection,
instability kept being observed where changing only the seed caused different classes
(Control, Prodromal, etc.) to alternately collapse to recall 0
(e.g. seed=42 Control collapses to acc 56.52%, seed=43 Prodromal collapses to acc
50.00%) — further measures addressing the root cause]
- Classifier output scale calibration (calibrate_classifier_scale): He (Kaiming)
  initialization computes variance under the assumption that inputs are
  independent (i.i.d.), but CNN3D_Base's classifier takes as input a
  1,404,928-dimensional vector (after conv+pool) that is spatially highly
  correlated, breaking this assumption — as a result, the initial logit variance
  is much larger than the theoretical value, causing epoch-1 loss to blow up into
  the thousands (observed in the item above), and this is presumed to be one of
  the reasons training trajectories are so sensitive to the seed. Right after
  training starts, the output standard deviation of the classifier is measured
  from a single actual train batch and classifier.weight/bias are rescaled
  post-hoc to match the target value (1.0) — an implementation detail that
  calibrates only the (already independently-decided) initialization scheme (He
  init), without changing the model architecture (Flatten->Linear->SoftMax, as
  specified by the paper) or hyperparameters like lr/batch/epoch at all. Can be
  turned off with --no_calibrate_init (on by default).
"""
import argparse
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

# [2026-07-21 addition] When stdout is redirected to a file (e.g. background runs), it
# is fully buffered by default, so with each epoch taking 3-4 minutes on this script,
# progress was never visible in real time — switched to line buffering the same way
# 01_Preprocessing/preparing_ref21order_v1.py does.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Path setup to import ablation_models.py from the sibling folder (02_Model_Definition)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)  # D:\Brain_Tensor
for _rel in ["02_Model_Definition", "03_Model_Training"]:
    _p = os.path.join(_ROOT, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ablation_models import CNN3D_Base, CNN3D_Variant1, CNN3D_Variant1_Untuned, CNN3D_Variant2, CNN3D_Variant3
from dataset import get_holdout_split, get_kfold_splits_with_val, PPMIT2Dataset, augment_volume_3d

try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


VARIANT_MODELS = {
    "base": CNN3D_Base,           # 8-layer, paper-reported 82.02%
    "variant1": CNN3D_Variant1,   # 9-layer (3 conv), Study 2 (post-tuning) paper-reported 88.25%
    # [2026-07-21 addition] For reproducing Study 1 (pre-tuning) — per a user decision to
    # distinguish "before/after tuning", the architecture (3 conv layers) is the same as
    # Variant1, but uses the common default hyperparameters shared across all variants
    # (Max/Flatten/64/0.01) instead of the grid-search result (Average/Global max/64/0.001).
    # Study 1 target is 85.75%.
    "variant1_untuned": CNN3D_Variant1_Untuned,
    "variant2": CNN3D_Variant2,   # 17-layer (2+3 conv, 2 pooling stages), paper-reported 88.76%
    "variant3": CNN3D_Variant3,   # 24-layer (2+3+2 conv, 3 pooling stages), paper-reported 89.43%
}

# [2026-07-21 correction] Re-rendering Table 3 Study 2 at higher resolution and
# re-checking by eye revealed that the earlier note "Base column check: batch=32" was a
# misreading. The actual checkmarks are Base=64, Variant1=64, Variant2=64, Variant3=32
# (Base and Variant3 are swapped from what was previously believed). Pooling/Flatten/LR
# were correct as previously recorded: Base(Max/64/Flatten/0.01),
# Variant1(Average/64/Global max/0.001), Variant2(Max/64/Flatten/0.01),
# Variant3(Average/32/Global max/0.001, implemented 2026-07-21). Because of this error,
# the Base experiment had been running with the wrong batch=32 throughout this session
# (and the previous one) — needs correcting to batch=64 and re-running. Variant2 had been
# tentatively assumed to be "same as Base", which turned out correct for Pooling/Flatten/LR
# but wrongly assumed batch=32.
VARIANT_DEFAULT_HP = {
    "base": {"batch_size": 64, "lr": 0.01},
    "variant1": {"batch_size": 64, "lr": 0.001},
    "variant1_untuned": {"batch_size": 64, "lr": 0.01},
    "variant2": {"batch_size": 64, "lr": 0.01},
    "variant3": {"batch_size": 32, "lr": 0.001},
}


def build_loaders_from_samples(train_samples, val_samples, test_samples, image_dir, batch_size,
                                use_weighted_sampler=False, use_augmentation=False):
    """Takes a list of sample dicts directly and builds 3 DataLoaders. Shared and reused
    by both the csv holdout split in build_loaders() and the k-fold split (run_kfold).

    [2026-07-25 addition] If use_weighted_sampler=True, only train_loader is switched to
    a WeightedRandomSampler so the minority class (Prodromal) is drawn more often — meant
    to be applied alongside class_weighted (loss weighting) (both are inverse-frequency
    based, but one weights the loss while the other adjusts the sampling frequency
    itself). val/test are excluded since they must be evaluated on the real distribution
    as-is.

    [2026-07-26 addition] If use_augmentation=True, dataset.augment_volume_3d() is applied
    to train_ds as an on-the-fly transform (rotation/flip/scale/noise, see dataset.py) —
    this was already implemented but no training script was actually using it. First
    real use is for addressing ResNet3D overfitting (alongside Dropout). val/test are
    always evaluated on the original, unaugmented data."""
    exists = lambda s: os.path.exists(os.path.join(image_dir, f"{s['sample_id']}.nii.gz"))
    train_samples = [s for s in train_samples if exists(s)]
    val_samples = [s for s in val_samples if exists(s)]
    test_samples = [s for s in test_samples if exists(s)]

    train_transform = (lambda x: augment_volume_3d(x, np.random.default_rng())) if use_augmentation else None
    if use_augmentation:
        print("[Augmentation] Applying augment_volume_3d to train only (rotation/flip/scale/noise)")
    train_ds = PPMIT2Dataset(train_samples, image_dir, transform=train_transform)
    val_ds = PPMIT2Dataset(val_samples, image_dir, transform=None)
    test_ds = PPMIT2Dataset(test_samples, image_dir, transform=None)

    if use_weighted_sampler:
        train_labels = [int(s["label"]) for s in train_samples]
        n_classes = max(train_labels) + 1
        class_counts = [train_labels.count(c) for c in range(n_classes)]
        sample_weights = [1.0 / class_counts[label] for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        print(f"[WeightedRandomSampler] train distribution={class_counts} -> resampling probability re-weighted by inverse frequency (with replacement)")
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[Data] Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}")
    return train_loader, val_loader, test_loader


def build_loaders(csv_path, image_dir, batch_size, seed, use_weighted_sampler=False, use_augmentation=False):
    train_samples, val_samples, test_samples = get_holdout_split(csv_path, seed=seed)
    return build_loaders_from_samples(train_samples, val_samples, test_samples, image_dir, batch_size,
                                       use_weighted_sampler=use_weighted_sampler,
                                       use_augmentation=use_augmentation)


@torch.no_grad()
def calibrate_classifier_scale(model, sample_x, device, target_std=1.0):
    """Calibrates the output scale of the classifier layer — see the 2026-07-19 item in
    the module docstring above. He initialization assumes the inputs are independent,
    but the classifier's input (flattened conv features) is spatially correlated, so the
    actual logit variance ends up larger than the theoretical value. Measures the output
    standard deviation from a single real train batch and scales classifier.weight/bias
    to match the target value."""
    if not hasattr(model, "classifier"):
        return None, None
    model.eval()
    logits = model(sample_x.to(device))
    current_std = logits.std().item()
    if current_std > 1e-8:
        scale = target_std / current_std
        model.classifier.weight.mul_(scale)
        if model.classifier.bias is not None:
            model.classifier.bias.mul_(scale)
    model.train()
    return current_std, target_std


def run_epoch(model, loader, device, criterion, optimizer=None, grad_clip_norm=None, progress_every=50):
    """Runs in training mode if optimizer is given, evaluation mode otherwise.

    [2026-07-21 addition] With batch=64, one epoch takes 3-4 minutes, during which the
    console stayed silent for a long time — now prints intermediate progress every
    progress_every (default 50) subjects processed during the train phase (skipped for
    val since it has few samples and finishes quickly). This is console output only and
    is not saved to training_log.txt/csv or the result JSON (those only record per-epoch
    summaries — history is kept in the JSON, but this intermediate progress line itself
    is never saved to any file).
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    next_progress_mark = progress_every

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += x.size(0)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.cpu().numpy().tolist())

            if is_train and total >= next_progress_mark:
                running_acc = correct / total
                print(f"    [progress] {total} subjects processed (batch_loss={loss.item():.4f}, "
                      f"cumulative_train_acc={running_acc:.4f})")
                next_progress_mark += progress_every

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc, all_preds, all_labels


def evaluate_final(model, loader, device, criterion, split_name):
    loss, acc, preds, labels = run_epoch(model, loader, device, criterion, optimizer=None)
    print(f"\n=== {split_name} final evaluation ===")
    print(f"  Loss={loss:.4f}  Accuracy={acc:.4f} ({acc*100:.2f}%)")

    result = {"loss": loss, "accuracy": acc}
    if _HAS_SKLEARN and len(set(labels)) > 1:
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        print(f"  Precision(macro)={precision:.4f}  Recall(macro)={recall:.4f}  F1(macro)={f1:.4f}")
        print(classification_report(labels, preds, target_names=["Control", "Prodromal", "PD"], zero_division=0))
        result.update({"precision_macro": precision, "recall_macro": recall, "f1_macro": f1})
    return result


def _macro_prf(labels, preds):
    """[2026-07-23 addition] A request to also record precision/recall/f1 (macro) per
    epoch — until now only val_acc/val_loss were kept in history, making it impossible
    to compare epoch-by-epoch against the teammate's training_history_ResNet.csv (which
    has train_f1_macro/val_precision_macro/val_recall_macro/val_f1_macro columns).
    Since run_epoch() already returns preds/labels, this can be computed directly with
    no extra forward pass."""
    if not _HAS_SKLEARN or len(set(labels)) < 2:
        return float("nan"), float("nan"), float("nan")
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return p, r, f1


def _weighted_prf(labels, preds):
    """[2026-07-24 addition] To fill in the Weighted metric cells of Epoch Metrics/Best
    Validation that were previously empty ("None"), also computes the weighted
    (support-proportional) version the same way as macro. Matches the column and format
    already present in the teammate's report (cnn_training_report (1).xlsx)."""
    if not _HAS_SKLEARN or len(set(labels)) < 2:
        return float("nan"), float("nan"), float("nan")
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return p, r, f1


def _pred_counts(preds, n_classes=3):
    """[2026-07-24 addition] Corresponds to the teammate's report's "Validation
    Prediction Counts" (per-class prediction counts) — shows class collapse at a glance
    (e.g. whether everything collapsed into a single class). Returns an index list
    ordered to match class_names (["Control","Prodromal","PD"])."""
    counts = [0] * n_classes
    for p in preds:
        counts[p] += 1
    return counts


def compute_class_weights(train_loader, n_classes, device):
    """[2026-07-25 addition] Inverse-frequency weights to mitigate class imbalance
    (Control=110/Prodromal=58/PD=135) (inverse frequency, weight_c = total / (n_classes
    * count_c)).

    [2026-07-25 fix] Originally counted labels by iterating train_loader batch-by-batch,
    but when used together with --sampler_weighted (WeightedRandomSampler), iterating the
    loader already yields the "resampled" distribution (observed: original [77,41,94] ->
    iterated result [70,77,65]), which was found mid-run to be a bug that made the
    weights nearly 1.0 and meaningless (caught during the first retraining attempt,
    stopped and fixed before entering epoch 1). Changed to count directly from
    loader.dataset.samples (the original sample list held by PPMIT2Dataset) — this
    always reflects the true original distribution regardless of whether a sampler is
    applied."""
    counts = [0] * n_classes
    for s in train_loader.dataset.samples:
        counts[int(s["label"])] += 1
    total = sum(counts)
    weights = [total / (n_classes * c) for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=device), counts


def train_loop(model, train_loader, val_loader, device, lr, weight_decay, epochs,
               grad_clip_norm, patience, min_epochs, calibrate_init, log_prefix="", class_weights=None,
               checkpoint_metric="val_loss"):
    """[2026-07-23 addition] Pulled main()'s training loop (epoch iteration +
    best-validation-loss checkpoint selection + early stopping) out into its own
    function — so the same logic can be reused by both the existing single-holdout run
    and the new run_kfold() (k-fold must not change the training method itself, so both
    use exactly the same code path). The return value maps 1:1 to the variables main()
    has been using as-is.

    [2026-07-25 addition] checkpoint_metric="val_loss" (default, keeps existing behavior)
    or "val_acc". The paper's Table 5 only says "best validation performance" and does
    not specify whether that means accuracy or loss (confirmed directly in the paper
    text — the table doesn't even have a Validation Accuracy column) — this project uses
    val_loss (a continuous value, so it reacts sensitively even with only 45 val samples;
    see the 2026-07-20 change rationale), while teammate J uses val_accuracy (tie-broken
    by val_loss) — both are different interpretations of this ambiguous wording. Passing
    "val_acc" allows comparison experiments using the same criterion as the teammate
    (highest val_acc, tie-broken by lowest val_loss)."""
    if calibrate_init:
        sample_x, _, _ = next(iter(train_loader))
        before_std, target_std = calibrate_classifier_scale(model, sample_x, device)
        if before_std is not None:
            print(f"{log_prefix}[init calibration] classifier output std: {before_std:.2f} -> scaled to {target_std:.2f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    no_improve_count = 0
    t0 = time.time()
    for epoch in range(epochs):
        epoch_t0 = time.time()
        train_loss, train_acc, train_preds, train_labels = run_epoch(
            model, train_loader, device, criterion, optimizer, grad_clip_norm=grad_clip_norm
        )
        val_loss, val_acc, val_preds, val_labels = run_epoch(model, val_loader, device, criterion, optimizer=None)
        train_p, train_r, train_f1 = _macro_prf(train_labels, train_preds)
        val_p, val_r, val_f1 = _macro_prf(val_labels, val_preds)
        train_pw, train_rw, train_f1w = _weighted_prf(train_labels, train_preds)
        val_pw, val_rw, val_f1w = _weighted_prf(val_labels, val_preds)
        val_counts = _pred_counts(val_preds)
        epoch_elapsed = time.time() - epoch_t0
        total_elapsed_so_far = time.time() - t0
        now_str = time.strftime("%H:%M:%S")
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
            "train_precision_macro": train_p, "train_recall_macro": train_r, "train_f1_macro": train_f1,
            "train_precision_weighted": train_pw, "train_recall_weighted": train_rw, "train_f1_weighted": train_f1w,
            "val_loss": val_loss, "val_acc": val_acc,
            "val_precision_macro": val_p, "val_recall_macro": val_r, "val_f1_macro": val_f1,
            "val_precision_weighted": val_pw, "val_recall_weighted": val_rw, "val_f1_weighted": val_f1w,
            "val_pred_counts": val_counts,
            "epoch_seconds": round(epoch_elapsed, 2), "timestamp": now_str,
        })
        print(f"{log_prefix}[{now_str}] [Epoch {epoch+1}/{epochs}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} ({train_acc*100:.2f}%) train_f1={train_f1:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} ({val_acc*100:.2f}%) val_f1={val_f1:.4f}  "
              f"elapsed={epoch_elapsed:.1f}s (cumulative {total_elapsed_so_far:.1f}s)")

        if checkpoint_metric == "val_acc":
            # Same criterion as teammate J: update if val_acc is higher; if tied, only update when val_loss is lower (tie-break)
            is_better = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        else:
            is_better = val_loss < best_val_loss

        if is_better:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1
            if epoch + 1 >= min_epochs and no_improve_count >= patience:
                metric_desc = f"val_acc={best_val_acc:.4f}" if checkpoint_metric == "val_acc" else f"val_loss={best_val_loss:.4f}"
                print(f"{log_prefix}[early stop] {checkpoint_metric} did not improve for {patience} consecutive epochs, "
                      f"stopping training at epoch {epoch+1} - using best epoch {best_epoch} weights (best {metric_desc})")
                break

    elapsed = time.time() - t0
    actual_epochs = len(history)
    model.load_state_dict(best_state)
    return {
        "history": history, "best_epoch": best_epoch, "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss, "best_state": best_state,
        "elapsed": elapsed, "actual_epochs": actual_epochs,
    }


def run_kfold(args):
    """[2026-07-23 addition] Reflects the paper's Table 5 ("k-fold CV=5") in the actual
    CNN/ResNet training. Trains independently with train_loop() per fold (same
    hyperparameters, reproducible via the same seed-based scheme), then saves per-fold
    results + mean/std into a single aggregate JSON. Kept the format as close as possible
    to the existing single-holdout result JSON (preserving the summary/history structure)
    so the report builder can read it as-is. See dataset.py's docstring for how
    get_kfold_splits_with_val() splits off val (nested holdout) — unspecified by the
    paper, decided independently."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model_cls = VARIANT_MODELS[args.variant]
    fold_summaries = []
    fold_records = []
    kfold_t0 = time.time()

    for fold_idx, (train_samples, val_samples, test_samples) in enumerate(
        get_kfold_splits_with_val(args.csv_path, k=args.kfold, seed=args.seed)
    ):
        fold_no = fold_idx + 1
        print(f"\n{'='*20} [Fold {fold_no}/{args.kfold}] variant={args.variant} {'='*20}")
        torch.manual_seed(args.seed + fold_idx)  # different init per fold (reproducibility kept via seed+fold)

        train_loader, val_loader, test_loader = build_loaders_from_samples(
            train_samples, val_samples, test_samples, args.image_dir, args.batch_size,
            use_weighted_sampler=getattr(args, "sampler_weighted", False),
        )

        model = model_cls(num_classes=3).to(device)
        n_params = sum(p_.numel() for p_ in model.parameters())

        fold_class_weights = None
        if getattr(args, "class_weighted", False):
            fold_class_weights, fold_counts = compute_class_weights(train_loader, n_classes=3, device=device)
            print(f"  [Fold {fold_no}] class weights (inverse frequency, distribution={fold_counts}): "
                  f"Control={fold_class_weights[0]:.4f} Prodromal={fold_class_weights[1]:.4f} PD={fold_class_weights[2]:.4f}")

        loop_result = train_loop(
            model, train_loader, val_loader, device, lr=args.lr, weight_decay=args.weight_decay,
            epochs=args.epochs, grad_clip_norm=args.grad_clip_norm, patience=args.patience,
            min_epochs=args.min_epochs, calibrate_init=args.calibrate_init,
            log_prefix=f"  [Fold {fold_no}] ", class_weights=fold_class_weights,
        )

        criterion = nn.CrossEntropyLoss()
        test_result = evaluate_final(model, test_loader, device, criterion, f"Fold {fold_no} Test")
        test_result["best_epoch"] = loop_result["best_epoch"]
        test_result["best_val_acc"] = loop_result["best_val_acc"]

        fold_summary = {
            "fold": fold_no,
            "n_params": n_params,
            "actual_epochs": loop_result["actual_epochs"],
            "best_epoch": loop_result["best_epoch"],
            "best_val_acc": round(loop_result["best_val_acc"], 4),
            "test_accuracy": round(test_result["accuracy"], 4),
            "test_precision_macro": round(test_result.get("precision_macro", float("nan")), 4),
            "test_recall_macro": round(test_result.get("recall_macro", float("nan")), 4),
            "test_f1_macro": round(test_result.get("f1_macro", float("nan")), 4),
            "elapsed_sec": round(loop_result["elapsed"], 1),
        }
        fold_summaries.append(fold_summary)
        fold_records.append({
            "fold": fold_no,
            "summary": fold_summary,
            "history": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in loop_result["history"]
            ],
        })
        print(f"  [Fold {fold_no} result] Acc={fold_summary['test_accuracy']*100:.2f}% "
              f"Precision={fold_summary['test_precision_macro']*100:.2f}% "
              f"Recall={fold_summary['test_recall_macro']*100:.2f}% "
              f"F1={fold_summary['test_f1_macro']*100:.2f}%  best_epoch={fold_summary['best_epoch']}")

        # Also save a per-fold checkpoint (may be needed for feature extraction etc., kept consistent with single holdout)
        checkpoints_dir = os.path.join(_ROOT, "03_Model_Training", "checkpoints")
        os.makedirs(checkpoints_dir, exist_ok=True)
        ts_fs = time.strftime("%Y%m%d_%H%M%S")
        ckpt_path = os.path.join(
            checkpoints_dir,
            f"ablation_{args.variant}_kfold{args.kfold}_fold{fold_no}_{ts_fs}_acc{fold_summary['test_accuracy']*100:.1f}.pt",
        )
        torch.save({
            "variant": args.variant, "model_state_dict": loop_result["best_state"],
            "num_classes": 3, "input_size": 56, "class_names": ["Control", "Prodromal", "PD"],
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
        vals = [fs[key] for fs in fold_summaries if fs[key] == fs[key]]  # exclude NaN (NaN != NaN check)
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

    print(f"\n{'='*20} [K-Fold(k={args.kfold}) aggregate result - {args.variant}] {'='*20}")
    print(f"Accuracy : {agg['test_accuracy_mean']*100:.2f}% ± {agg['test_accuracy_std']*100:.2f}%p")
    print(f"Precision: {agg['test_precision_macro_mean']*100:.2f}% ± {agg['test_precision_macro_std']*100:.2f}%p")
    print(f"Recall   : {agg['test_recall_macro_mean']*100:.2f}% ± {agg['test_recall_macro_std']*100:.2f}%p")
    print(f"F1       : {agg['test_f1_macro_mean']*100:.2f}% ± {agg['test_f1_macro_std']*100:.2f}%p")
    print(f"Total elapsed time: {kfold_elapsed:.1f}s ({kfold_elapsed/3600:.2f} hours)")

    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    timestamp_fs = time.strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(_ROOT, "03_Model_Training", "results")
    os.makedirs(results_dir, exist_ok=True)
    acc_tag = f"{agg['test_accuracy_mean']*100:.1f}"
    out_path = os.path.join(results_dir, f"kfold_{args.variant}_k{args.kfold}_{timestamp_fs}_acc{acc_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "timestamp": timestamp, "variant": args.variant, "kfold": args.kfold,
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
    p = argparse.ArgumentParser(description="Train an Ablation Study model + print accuracy")
    p.add_argument("--variant", choices=list(VARIANT_MODELS.keys()), default="base")
    # [2026-07-20 update] Found that the defaults were pointing at paths that don't exist
    # (data_final_303.csv, 전처리06_리사이즈_최종) — this went unnoticed because --csv_path/
    # --image_dir were always specified directly throughout this session. After comparing
    # several preprocessing variants (min-max without N4, with N4, z-score), min-max
    # without N4 (전처리_ref21order_v1) was the best and most stable, so it was adopted as
    # the standard (details: 01_Preprocessing/devnotes/전처리_ref21order_v1_상세기록.md,
    # devnotes/전처리_변형_종합비교.md).
    p.add_argument("--csv_path", type=str, default=os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv"))
    p.add_argument("--image_dir", type=str, default=os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1"))
    p.add_argument("--epochs", type=int, default=30)
    # [2026-07-20 change] Since the paper's grid-search optimum differs per variant (see
    # VARIANT_DEFAULT_HP), no fixed default is given here — left as None and filled in
    # from VARIANT_DEFAULT_HP once args.variant is known. Specifying --batch_size/--lr
    # directly takes priority (use this for a separate experiment rather than
    # reproducing the grid search).
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=0.0001)
    p.add_argument("--seed", type=int, default=42)
    # [2026-07 addition] Unspecified by the paper, decided independently for training stability — see the module docstring above
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    # [2026-07-20 addition] User request: if val_acc does not improve for N consecutive
    # epochs (a sign of overfitting), stop early instead of running out the remaining
    # epochs. Since test evaluation always uses the best-validation checkpoint anyway
    # (see the Table 5 quote above), the result itself doesn't change — this only saves
    # time that would otherwise be spent on later epochs that no longer improve.
    p.add_argument("--patience", type=int, default=5,
                   help="Stop early if validation loss does not improve for this many consecutive epochs")
    # [2026-07-20 addition] In combinations with few updates per epoch, like Variant1
    # (batch=64, 212 train subjects -> 4 batches per epoch), patience alone stopped
    # training too early (observed cases: best epoch 1-2, stopping after only 6-7
    # epochs) — so a minimum number of training epochs is enforced.
    p.add_argument("--min_epochs", type=int, default=15,
                   help="Do not allow early stopping before this many epochs have been completed")
    p.add_argument(
        "--no_calibrate_init", action="store_false", dest="calibrate_init", default=True,
        help="Disable classifier initialization output-scale calibration (on by default) - see the module docstring above",
    )
    # [2026-07-23 addition] A request to actually reflect the paper's Table 5 ("k-fold
    # CV=5") — until now this item had been interpreted as "for internal grid-search
    # validation" and only a single 70/15/15 holdout had been run (see DEVIATIONS.md
    # section 6). Passing --kfold 5 (or 10/15) runs a separate training per fold via
    # get_kfold_splits_with_val() and saves the results into a single aggregate JSON
    # (per-fold values + mean/std). If not specified (default None), behaves exactly
    # like the existing single-holdout method.
    p.add_argument("--kfold", type=int, default=None, choices=[5, 10, 15],
                   help="If given, reproduces Table 5's k-fold CV (trains per fold, aggregates results). If omitted, uses the existing single holdout")
    # [2026-07-25 addition] Addresses class collapse (minority-class recall 0%) — an item
    # not in the paper and decided independently, so defaults to off and only applies
    # when explicitly specified (preserves reproducibility of existing results).
    p.add_argument("--class_weighted", action="store_true", default=False,
                   help="Compute inverse-frequency weights from train_loader's actual class distribution and apply to CrossEntropyLoss (training only; test/val evaluation loss stays unweighted)")
    # [2026-07-25 addition] class_weighted (loss weighting) alone didn't move Prodromal
    # recall off 0%, so tried alongside it — re-weights the train sampling itself via
    # WeightedRandomSampler by inverse frequency (val/test are left untouched, kept at
    # the real distribution, for evaluation fairness). Off by default, applies only when
    # explicitly specified.
    p.add_argument("--sampler_weighted", action="store_true", default=False,
                   help="Build train_loader as a WeightedRandomSampler (inverse frequency, with replacement) - can be combined with class_weighted")
    # [2026-07-25 addition] For checkpoint-selection-criterion comparison experiments —
    # the paper's Table 5 ("best validation performance") doesn't specify whether that
    # means accuracy or loss, so this project has used val_loss, while teammate J uses
    # val_acc (tie-broken by val_loss) — this lets you switch to the same criterion for
    # comparison.
    p.add_argument("--checkpoint_metric", type=str, default="val_loss", choices=["val_loss", "val_acc"],
                   help="Best-checkpoint selection criterion. val_loss (default, existing behavior) or val_acc (same as teammate J, tie-broken by val_loss)")
    args = p.parse_args()

    default_hp = VARIANT_DEFAULT_HP[args.variant]
    if args.batch_size is None:
        args.batch_size = default_hp["batch_size"]
    if args.lr is None:
        args.lr = default_hp["lr"]

    if args.kfold:
        run_kfold(args)
        return

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader = build_loaders(
        args.csv_path, args.image_dir, args.batch_size, args.seed,
        use_weighted_sampler=args.sampler_weighted,
    )

    model_cls = VARIANT_MODELS[args.variant]
    model = model_cls(num_classes=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {args.variant} ({model_cls.__name__}), parameter count={n_params:,}")

    class_weights = None
    class_weight_values = None
    if args.class_weighted:
        class_weights, class_counts = compute_class_weights(train_loader, n_classes=3, device=device)
        class_weight_values = [round(w, 4) for w in class_weights.tolist()]
        print(f"[Class weights] train distribution (Control/Prodromal/PD)={class_counts} -> "
              f"weights Control={class_weight_values[0]:.4f} Prodromal={class_weight_values[1]:.4f} PD={class_weight_values[2]:.4f}")

    # [2026-07-23 refactor] Classifier initialization scale calibration is now performed
    # inside train_loop() (passed via calibrate_init=args.calibrate_init) - removed here
    # since calling it separately would apply it twice (a bug).
    # The training loop below (epoch iteration + best-validation-loss checkpoint
    # selection + early stopping + precision/recall/f1 recording) has been extracted into
    # train_loop() - run_kfold() calls the same function, so the single-holdout and
    # k-fold paths use exactly the same training logic.
    # [2026-07-20 change] Changed the best/early-stopping criterion from val_acc to
    # val_loss. With only 45 val samples, val_acc is a quantized metric that only moves in
    # steps of 1/45 (~2.2 pp), so it's easy to get the exact same value for several
    # consecutive epochs (observed in practice: both seed42/43 stayed fixed for 5 straight
    # epochs). val_loss is a continuous value, so even in the same situation it reflects
    # training progress much more sensitively.
    loop_result = train_loop(
        model, train_loader, val_loader, device, lr=args.lr, weight_decay=args.weight_decay,
        epochs=args.epochs, grad_clip_norm=args.grad_clip_norm, patience=args.patience,
        min_epochs=args.min_epochs, calibrate_init=args.calibrate_init, class_weights=class_weights,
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

    # Following the paper's Table 5 ("Selected the optimal hyperparameters based on best
    # validation performance"), test is evaluated using the best-validation epoch's
    # weights, not the last epoch's
    print(f"\n[Checkpoint selection] Best validation epoch = {best_epoch}/{actual_epochs} "
          f"(val_loss={best_val_loss:.4f}, val_acc={best_val_acc:.4f}, {best_val_acc*100:.2f}%) - evaluating test with this epoch's weights")

    criterion = nn.CrossEntropyLoss()
    test_result = evaluate_final(model, test_loader, device, criterion, "Test")
    test_result["best_epoch"] = best_epoch
    test_result["best_val_acc"] = best_val_acc

    # ============================================================
    # Paper Table 3 information (Study 1 architecture info + Study 2 hyperparameters +
    # 4 evaluation metrics)
    # Structured so paper values and our model's values can be compared side by side in
    # one table
    # ============================================================
    # [2026-07-20 addition] Registered Variant1 (9-layer, 3 conv). Study 1
    # architecture/accuracy (85.75%) confirmed by direct quote from the paper ("three
    # 3D-conv layers... 9-layer architecture... achieving a model accuracy of 85.75%",
    # see ablation_models.py CNN3D_Variant1). Study 2 accuracy/precision/recall/f1
    # (88.25/89.93/84.28/87.43) and the remaining grid-search items (Pooling/Flatten/
    # Batch/LR) were directly confirmed by eye in the Variant1 column of Table 3 Study 2
    # (see the "variant1" dict comment below) - no longer a tentative assumption.
    # [2026-07-20 addition] Registered Variant2 (17-layer, 2+3 conv, 2 pooling stages).
    # Study 1 architecture/accuracy (88.76%) confirmed by direct quote from the paper
    # ("two 3D-conv layers... three 3D-conv layers... 17-layer architecture... achieving
    # an accuracy of 88.76%", see ablation_models.py CNN3D_Variant2 - the conv/pooling
    # count notation uses the paper Table 3 Study 1 text's own "2+3"/"1+1" notation as-is).
    # Study 2 accuracy/precision/recall/f1 (90.28/91.83/87.72/90.81) confirmed in the
    # Table 3 citation in 모델_아키텍처_분석.md.
    # [2026-07-21 correction] Re-rendered Table 3 Study 2 at higher resolution and
    # re-checked all 4 columns (Base/Variant1/Variant2/Variant3). Found that Base's
    # batch_size had been misread as 32 (actually 64, with Variant3 at 32 - the two were
    # swapped). Variant2's batch_size had also been written as 32 under the "same as
    # Base" assumption, likewise corrected to 64 (Pooling=Max/Flatten=Flatten/LR=0.01
    # were correct as previously assumed - now finally confirmed by eye).
    paper_architecture = {
        "base": {"n_conv_layers": "2", "n_pooling_layers": "1", "test_acc": 0.8202, "finding": "Lowest accuracy"},
        "variant1": {"n_conv_layers": "3", "n_pooling_layers": "1", "test_acc": 0.8575, "finding": "Intermediate"},
        # variant1_untuned has the same conv/pooling counts (architecture) as variant1 - uses the same Study 1 target too
        "variant1_untuned": {"n_conv_layers": "3", "n_pooling_layers": "1", "test_acc": 0.8575, "finding": "Intermediate"},
        "variant2": {"n_conv_layers": "2+3", "n_pooling_layers": "1+1", "test_acc": 0.8876, "finding": "Intermediate"},
        # [2026-07-21 addition] Variant3 (24-layer, 2+3+2 conv, 3 pooling stages).
        # Architecture confirmed from the "Proposed 3D CNN" diagram the user provided (see
        # ablation_models.py CNN3D_Variant3) - conv blocks 2+3+2, Study 1 target 89.43% ("Highest").
        "variant3": {"n_conv_layers": "2+3+2", "n_pooling_layers": "1+1+1", "test_acc": 0.8943, "finding": "Highest"},
    }
    paper_study2 = {
        "base": {
            "pooling": "Max", "activation": "ReLU", "batch_size": 64, "flatten": "Flatten",
            "optimizer": "Adam", "lr": 0.01, "epochs": 30,
            "accuracy": 0.8496, "precision": 0.8734, "recall": 0.8154, "f1": 0.8532,
        },
        # [2026-07-20 correction] Directly confirmed by eye in the Table 3 Study 2
        # Variant1 column - previously tentatively assumed to match Base's values, but
        # turned out all different: Pooling=Average (Base=Max), Flatten=Global max
        # (Base=Flatten, the architecture itself differs - see ablation_models.py
        # CNN3D_Variant1), Batch=64 (same as Base - re-confirmed 2026-07-21),
        # LR=0.001 (Base=0.01). Activation=ReLU/Optimizer=Adam/Epoch=30 same as Base.
        "variant1": {
            "pooling": "Average", "activation": "ReLU", "batch_size": 64, "flatten": "Global max",
            "optimizer": "Adam", "lr": 0.001, "epochs": 30,
            "accuracy": 0.8825, "precision": 0.8993, "recall": 0.8428, "f1": 0.8743,
        },
        # [2026-07-21 confirmed by eye] Pooling=Max/Flatten=Flatten/LR=0.01 were correct
        # as previously assumed; only batch_size is corrected to 64 (32 was a misreading).
        "variant2": {
            "pooling": "Max", "activation": "ReLU", "batch_size": 64, "flatten": "Flatten",
            "optimizer": "Adam", "lr": 0.01, "epochs": 30,
            "accuracy": 0.9028, "precision": 0.9183, "recall": 0.8772, "f1": 0.9081,
        },
        # [2026-07-21 addition] For reproducing the "pre-tuning" (Study 1) version - per a
        # user decision, uses the common default hyperparameters shared across all
        # variants (Max/Flatten/64/0.01). Target accuracy is Study 1's 85.75% (the paper
        # does not report precision/recall/f1 for Study 1, so these are left as None -
        # shown as "N/A(Study1 미보고)" in the comparison table).
        "variant1_untuned": {
            "pooling": "Max", "activation": "ReLU", "batch_size": 64, "flatten": "Flatten",
            "optimizer": "Adam", "lr": 0.01, "epochs": 30,
            "accuracy": 0.8575, "precision": None, "recall": None, "f1": None,
        },
        # [2026-07-21 addition] Confirmed by eye in the Table 3 Study 2 Variant3 column.
        # Unlike Base/V1/V2, batch_size=32 (the other three are 64) - the one value that differs in the table.
        "variant3": {
            "pooling": "Average", "activation": "ReLU", "batch_size": 32, "flatten": "Global max",
            "optimizer": "Adam", "lr": 0.001, "epochs": 30,
            "accuracy": 0.9341, "precision": 0.9576, "recall": 0.8898, "f1": 0.9168,
        },
    }
    # The actual architecture description of our model, for the comparison table's
    # "experimental value" column (differs per variant - previously the Base text was
    # hardcoded and incorrectly shown for Variant1/2 too, now fixed)
    variant_arch_desc = {
        "base": {"conv": "2 (conv1, conv2)", "pool": "1 (MaxPool3d)",
                 "pool_type": "Max (MaxPool3d)", "flatten_type": "Flatten"},
        "variant1": {"conv": "3 (conv1~conv3)", "pool": "1 (AvgPool3d)",
                     "pool_type": "Average (AvgPool3d)", "flatten_type": "Global max (AdaptiveMaxPool3d)"},
        "variant1_untuned": {"conv": "3 (conv1~conv3)", "pool": "1 (MaxPool3d)",
                              "pool_type": "Max (MaxPool3d)", "flatten_type": "Flatten"},
        "variant2": {"conv": "2+3 (block1: 2 + block2: 3)", "pool": "1+1 (1 per block, MaxPool3d)",
                     "pool_type": "Max (MaxPool3d)", "flatten_type": "Flatten"},
        "variant3": {"conv": "2+3+2 (block1: 2 + block2: 3 + block3: 2)",
                     "pool": "1+1+1 (1 per block, AvgPool3d)",
                     "pool_type": "Average (AvgPool3d)",
                     "flatten_type": "Global max (AdaptiveMaxPool3d) + FC-1/FC-2"},
    }
    arch_desc = variant_arch_desc.get(args.variant, {"conv": "?", "pool": "?"})
    paper_acc_study1 = {k: v["test_acc"] for k, v in paper_architecture.items()}
    paper_acc_study2 = {k: v["accuracy"] for k, v in paper_study2.items()}
    paper_hyperparams = {k: {"epochs": v["epochs"], "batch_size": v["batch_size"], "lr": v["lr"]}
                          for k, v in paper_study2.items()}

    comparison_rows = []  # (item, paper value, our model's value, note)

    if args.variant in paper_architecture:
        arch = paper_architecture[args.variant]
        s2 = paper_study2[args.variant]

        actual_precision = test_result.get("precision_macro", float("nan"))
        actual_recall = test_result.get("recall_macro", float("nan"))
        actual_f1 = test_result.get("f1_macro", float("nan"))

        # -- Architecture (Study 1) --
        comparison_rows.append(("Conv layer 개수", str(arch["n_conv_layers"]), arch_desc["conv"], "일치"))
        comparison_rows.append(("Pooling layer 개수", str(arch["n_pooling_layers"]), arch_desc["pool"], "일치"))
        comparison_rows.append(("구조 단계 Test Accuracy (Study1, 튜닝 전)",
                                 f"{arch['test_acc']*100:.2f}%", "-", f"Finding: \"{arch['finding']}\""))

        # -- Hyperparameters (Study 2) --
        comparison_rows.append(("Pooling 종류", s2["pooling"], arch_desc["pool_type"],
                                 "일치" if s2["pooling"] in arch_desc["pool_type"] else "다름"))
        comparison_rows.append(("Activation", s2["activation"], "ReLU",
                                 "일치" if s2["activation"] == "ReLU" else "다름"))
        comparison_rows.append(("Flatten 방식", s2["flatten"], arch_desc["flatten_type"],
                                 "일치" if s2["flatten"] in arch_desc["flatten_type"] else "다름"))
        comparison_rows.append(("Optimizer", s2["optimizer"], "Adam",
                                 "일치" if s2["optimizer"] == "Adam" else "다름"))
        comparison_rows.append(("Batch size", str(s2["batch_size"]), str(args.batch_size),
                                 "일치" if s2["batch_size"] == args.batch_size else "다름 - 확인 필요"))
        comparison_rows.append(("Learning rate", str(s2["lr"]), str(args.lr),
                                 "일치" if s2["lr"] == args.lr else "다름 - 확인 필요"))
        comparison_rows.append(("Epoch", str(s2["epochs"]), str(actual_epochs),
                                 "일치" if s2["epochs"] == actual_epochs else
                                 (f"조기 종료(요청 {args.epochs}epoch 중 {actual_epochs}epoch)" if actual_epochs < args.epochs
                                  else "다름 - 확인 필요")))

        # -- 4 evaluation metrics (Study 2 basis, same hyperparameters as the paper) --
        # [2026-07 change] Does not write the difference (pp) into the table; experimental
        # value/paper value are just shown side by side in separate columns
        # [2026-07-21 addition] N/A handling for cases like variant1_untuned (Study 1
        # reproduction) where the paper didn't report precision/recall/f1
        fmt_pct = lambda v: f"{v*100:.2f}%" if v is not None else "N/A(Study1 미보고)"
        comparison_rows.append(("Accuracy", fmt_pct(s2["accuracy"]), f"{test_result['accuracy']*100:.2f}%", ""))
        comparison_rows.append(("Precision", fmt_pct(s2["precision"]), f"{actual_precision*100:.2f}%", ""))
        comparison_rows.append(("Recall", fmt_pct(s2["recall"]), f"{actual_recall*100:.2f}%", ""))
        comparison_rows.append(("F1-score", fmt_pct(s2["f1"]), f"{actual_f1*100:.2f}%", ""))

        # -- Finding comparison (the paper's relative ranking vs. our model's judgment against the target) --
        acc_diff_pct = (test_result["accuracy"] - s2["accuracy"]) * 100
        if acc_diff_pct >= -3:
            our_finding = f"논문 목표치({s2['accuracy']*100:.2f}%)와 근접 - 정상 재현으로 판단"
        elif acc_diff_pct >= -10:
            our_finding = "논문 대비 다소 낮음 - 재현 오차 범위 내일 수 있으나 확인 권장"
        else:
            our_finding = "논문 대비 상당히 낮음 - 전처리/학습 파이프라인 점검 필요"
        comparison_rows.append(("Finding (논문 상대순위)", f"\"{arch['finding']}\" (Base/V1/V2/V3 4개 비교 기준)",
                                 "-", "우리는 Base만 실행 - 상대순위는 V1~V3까지 만들어야 확정 가능"))
        comparison_rows.append(("Finding (우리 모델, 자동판정)", "-", our_finding,
                                 f"기준: Study2 목표({s2['accuracy']*100:.2f}%) 대비 차이 {acc_diff_pct:+.2f}%p"))

        # -- Elapsed time (not in the paper, for reference only) --
        comparison_rows.append(("총 소요 시간", "-", f"{elapsed:.1f}초 (약 {elapsed/60:.1f}분)", "논문 미기재"))
        comparison_rows.append(("Epoch당 평균 시간", "-", f"{elapsed/max(actual_epochs,1):.1f}초", "논문 미기재"))

        diff = test_result["accuracy"] - s2["accuracy"]

    # ---- Print as a table to the console ----
    # [2026-07 change] Puts the experimental-value column before the paper-value column
    # (per request: "experimental value, paper value, in that order"); the note column is
    # only used for things like match/mismatch or Finding, not the value itself (numeric
    # comparison rows leave the note empty above)
    print("\n========== [논문(Table 3) vs 우리 모델 비교표] ==========")
    if comparison_rows:
        col1_w = max(len(r[0]) for r in comparison_rows) + 2
        col2_w = max(len("실험값"), *(len(r[2]) for r in comparison_rows)) + 2
        col3_w = max(len("논문값"), *(len(r[1]) for r in comparison_rows)) + 2
        header = f"{'항목':<{col1_w}}{'실험값':<{col2_w}}{'논문값':<{col3_w}}비고"
        print(header)
        print("-" * len(header))
        for label, paper_v, model_v, note in comparison_rows:
            print(f"{label:<{col1_w}}{model_v:<{col2_w}}{paper_v:<{col3_w}}{note}")
    else:
        print("This model has no paper-reported value.")
    print("=" * 60)
    import csv

    # Append to the log file (TXT)
    log_path = os.path.join(_ROOT, "03_Model_Training", "training_log.txt")
    with open(log_path, "a", encoding="utf-8") as f:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        timestamp_fs = time.strftime("%Y%m%d_%H%M%S")  # for filenames (no colons etc., used in JSON filenames)
        # [2026-07-20 addition] A run with a small epoch count (<5) is usually a smoke
        # test for checking the wiring, not a proper 30-epoch comparison run - tagged so
        # it's immediately distinguishable in the log
        test_tag = " (스모크 테스트)" if args.epochs < 5 else ""
        # [2026-07-20 change] On early stopping, record the actual number of epochs run
        # (actual_epochs), and show "(early stop)" if it differs from the requested max
        # epochs (args.epochs), to avoid confusion
        early_stop_tag = f" (조기 종료, 요청 {args.epochs})" if actual_epochs < args.epochs else ""
        f.write(f"\n[{timestamp}] Variant: {args.variant}{test_tag} | Epochs: {actual_epochs}{early_stop_tag} | Batch: {args.batch_size} | 총 소요시간: {elapsed:.1f}s\n")
        # [2026-07 change] Write the experimental value first, then the paper value after; don't write the difference (pp) (per request)
        if args.variant in paper_acc_study2:
            p_ep = paper_hyperparams[args.variant]["epochs"]
            p_bs = paper_hyperparams[args.variant]["batch_size"]
            diff = test_result["accuracy"] - paper_acc_study2[args.variant]
            f.write(f"  - [실험값] Epochs: {actual_epochs}{early_stop_tag}, Batch: {args.batch_size} -> Acc: {test_result['accuracy']*100:.2f}%\n")
            f.write(f"  - [논문값(Study2)] Epochs: {p_ep}, Batch: {p_bs}, LR: {paper_hyperparams[args.variant]['lr']} "
                    f"-> Acc: {paper_acc_study2[args.variant]*100:.2f}% (참고: Study1 튜닝전 82.02%)\n")
        else:
            f.write(f"  - [실험값] Acc: {test_result['accuracy']*100:.2f}%\n")
            diff = 0.0
        f.write("-" * 50 + "\n")
    print(f"Log appended (TXT): {log_path}")

    # Append to the log file (CSV)
    # [2026-07 change] Puts the experimental-value column before the paper-value columns, and removes the Diff column (per request)
    csv_log_path = os.path.join(_ROOT, "03_Model_Training", "training_log.csv")
    csv_exists = os.path.isfile(csv_log_path)
    with open(csv_log_path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not csv_exists:
            writer.writerow(["Timestamp", "Variant", "Actual Epochs", "Actual Batch Size", "Elapsed Time (s)",
                              "Actual Acc (%)", "Paper Acc Study2 (%)", "Paper Acc Study1 (%)"])

        paper_acc_s1_val = paper_acc_study1[args.variant] * 100 if args.variant in paper_acc_study1 else ""
        paper_acc_s2_val = paper_acc_study2[args.variant] * 100 if args.variant in paper_acc_study2 else ""
        actual_acc_val = test_result['accuracy'] * 100

        writer.writerow([
            timestamp,
            args.variant,
            actual_epochs,
            args.batch_size,
            round(elapsed, 1),
            round(actual_acc_val, 2),
            paper_acc_s2_val,
            paper_acc_s1_val,
        ])
    print(f"Log appended (CSV): {csv_log_path}")

    # [2026-07 addition] Previously used a fixed filename (ablation_{variant}_result.json),
    # so re-running would overwrite and lose the previous run's detailed results
    # (especially the best-checkpoint-related history). Now includes the run timestamp +
    # accuracy in the filename under results/ so each run is preserved as its own file,
    # and results can be scanned just from the folder listing without opening files.
    results_dir = os.path.join(_ROOT, "03_Model_Training", "results")
    os.makedirs(results_dir, exist_ok=True)
    acc_tag = f"{test_result['accuracy']*100:.1f}"
    out_path = os.path.join(results_dir, f"ablation_{args.variant}_{timestamp_fs}_acc{acc_tag}.json")

    # Puts summary before history so the key results are visible as soon as the file is opened
    summary = {
        "timestamp": timestamp,
        "variant": args.variant,
        "hyperparams": {
            "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "grad_clip_norm": args.grad_clip_norm,
            "calibrate_init": args.calibrate_init, "seed": args.seed,
            "patience": args.patience, "min_epochs": args.min_epochs,
            "class_weighted": args.class_weighted, "class_weights": class_weight_values,
            "sampler_weighted": args.sampler_weighted, "checkpoint_metric": args.checkpoint_metric,
        },
        # [2026-07-20 addition] Explicitly records whether early stopping occurred - if
        # actual_epochs < epochs, it was stopped by patience (treated as a sign of
        # overfitting; the best checkpoint is always selected normally regardless)
        "actual_epochs": actual_epochs,
        "early_stopped": actual_epochs < args.epochs,
        "best_epoch": test_result.get("best_epoch"),
        "best_val_acc": round(test_result.get("best_val_acc", 0.0), 4),
        "test_accuracy": round(test_result["accuracy"], 4),
        "test_precision_macro": round(test_result.get("precision_macro", float("nan")), 4),
        "test_recall_macro": round(test_result.get("recall_macro", float("nan")), 4),
        "test_f1_macro": round(test_result.get("f1_macro", float("nan")), 4),
        "elapsed_sec": round(elapsed, 1),
        "vs_paper_study2_diff_pct": round(diff * 100, 2) if args.variant in paper_acc_study2 else None,
    }

    history_rounded = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in epoch_row.items()}
        for epoch_row in history
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": summary,
            "test_result": test_result,
            "paper_vs_model_comparison": [
                {"항목": label, "실험값": model_v, "논문값": paper_v, "비고": note}
                for label, paper_v, model_v, note in comparison_rows
            ],
            "n_params": n_params,
            "history": history_rounded,
        }, f, ensure_ascii=False, indent=2)
    print(f"Detailed result JSON saved: {out_path}")

    # [2026-07-21 addition] Until now the best-validation weights (best_state) were only
    # used for evaluation and never saved to disk, so they disappeared once training
    # finished (requiring retraining from scratch on every re-run). Saved so 09_Service's
    # actual inference/XAI demo can load and use this file.
    checkpoints_dir = os.path.join(_ROOT, "03_Model_Training", "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoints_dir, f"ablation_{args.variant}_{timestamp_fs}_acc{acc_tag}.pt")
    torch.save({
        "variant": args.variant,
        "model_state_dict": best_state,
        "num_classes": 3,
        "input_size": 56,
        "class_names": ["Control", "Prodromal", "PD"],
        "hyperparams": summary["hyperparams"],
        "test_accuracy": test_result["accuracy"],
        "test_precision_macro": test_result.get("precision_macro"),
        "test_recall_macro": test_result.get("recall_macro"),
        "test_f1_macro": test_result.get("f1_macro"),
        "best_epoch": best_epoch,
        "timestamp": timestamp,
    }, ckpt_path)
    print(f"Checkpoint saved (for 09_Service inference): {ckpt_path}")


if __name__ == "__main__":
    main()