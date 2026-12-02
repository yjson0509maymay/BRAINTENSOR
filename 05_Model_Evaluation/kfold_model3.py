# -*- coding: utf-8 -*-
"""
Model-3 (CCA fusion, before WOA) k-fold (5/10/15) evaluation - reproduces the paper's Table 6 method.

CNN (Variant3)/ResNet reuse their already-trained, fixed checkpoints purely
as feature extractors (no retraining - only a fresh forward pass is run each
time, over the per-fold train/test subjects produced by dataset.py's
get_kfold_splits). CCA is fit using only each fold's train data (refit fresh
for every fold - prevents test contamination, a genuine k-fold approach).
"""
import os
import sys
import time
import json
import numpy as np
import torch
from sklearn.cross_decomposition import CCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

CLASS_NAMES = ["Control", "Prodromal", "PD"]
SINGLE_HOLDOUT_BASELINE = {  # Previous single train/val/test (Eq7 summation) result - for comparison
    "accuracy": 0.4565, "precision_macro": 0.4744, "recall_macro": 0.4518, "f1_macro": 0.4467,
}

_ROOT = r"D:\new tensor"
sys.path.insert(0, os.path.join(_ROOT, "02_Model_Definition"))
sys.path.insert(0, os.path.join(_ROOT, "03_Model_Training"))
# [2026-07-24 moved] Added this path because extract_features.py moved to 04_Feature_Engineering
sys.path.insert(0, os.path.join(_ROOT, "04_Feature_Engineering"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import get_kfold_splits, PPMIT2Dataset
from torch.utils.data import DataLoader
# [2026-07-24 cleanup] Checkpoint loading and feature extraction reuse
# extract_features.py as-is (load_cnn/load_resnet; Algorithm1 is already
# applied inside extract_all) - this file doesn't duplicate model
# loading/forward-pass logic. However, extract_features.extract_all() takes
# a single DataLoader, while this file needs a fresh DataLoader per fold, so
# only extract_features_for_samples() is kept here (prepares the loader,
# then calls extract_all).
from extract_features import load_cnn, load_resnet, extract_all

CSV_PATH = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
IMAGE_DIR = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models():
    cnn, _ = load_cnn()
    resnet, _ = load_resnet()
    return cnn, resnet


def extract_features_for_samples(cnn, resnet, samples):
    exists = lambda s: os.path.exists(os.path.join(IMAGE_DIR, f"{s['sample_id']}.nii.gz"))
    samples = [s for s in samples if exists(s)]
    loader = DataLoader(PPMIT2Dataset(samples, IMAGE_DIR), batch_size=32, shuffle=False, num_workers=0)
    fv3_all, fv4_all, y_all, _ = extract_all(cnn, resnet, loader)
    return fv3_all, fv4_all, y_all


def run_kfold(cnn, resnet, k):
    fold_results = []
    t0 = time.time()
    for fold_idx, (train_samples, test_samples) in enumerate(get_kfold_splits(CSV_PATH, k=k, seed=42)):
        fv3_tr, fv4_tr, y_tr = extract_features_for_samples(cnn, resnet, train_samples)
        fv3_te, fv4_te, y_te = extract_features_for_samples(cnn, resnet, test_samples)

        # [fix] Using n_components all the way up to the fold's maximum size
        # causes sklearn CCA's power-iteration SVD to intermittently fail to
        # converge (becomes numerically unstable depending on a particular
        # fold's data conditions - not reproducible across every fold, only
        # some). Starts at 211 and retries with a smaller value on failure
        # (our own decision - prioritizes succeeding with as large an
        # n_components as possible over simply skipping the failed fold).
        n_components_try = min(fv3_tr.shape[1], fv4_tr.shape[1], len(y_tr) - 1, 211)
        wa_tr = wb_tr = wa_te = wb_te = None
        n_components = n_components_try
        while n_components >= 10:
            try:
                cca = CCA(n_components=n_components, max_iter=2000)
                cca.fit(fv3_tr, fv4_tr)
                wa_tr, wb_tr = cca.transform(fv3_tr, fv4_tr)
                wa_te, wb_te = cca.transform(fv3_te, fv4_te)
                break
            except np.linalg.LinAlgError:
                print(f"    [warning] SVD did not converge at n_components={n_components} - "
                      f"retrying with {n_components - 20}")
                n_components -= 20
        if wa_tr is None:
            print(f"    [failed] k={k} fold {fold_idx+1} - skipping this fold, CCA failed to converge (excluded from summary)")
            continue
        z_tr = wa_tr + wb_tr   # Eq(7) summation - the method verified to be better in the Eq6/7 comparison
        z_te = wa_te + wb_te

        clf = GradientBoostingClassifier(random_state=42)
        clf.fit(z_tr, y_tr)
        pred = clf.predict(z_te)
        acc = accuracy_score(y_te, pred)
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        # Per-class (non-macro) precision/recall/f1 - added to check whether
        # the pattern of Prodromal being especially weak also repeats in k-fold
        p_cls, r_cls, f1_cls, support_cls = precision_recall_fscore_support(
            y_te, pred, average=None, labels=[0, 1, 2], zero_division=0
        )

        fold_results.append({
            "fold": fold_idx, "n_train": len(y_tr), "n_test": len(y_te),
            "n_components": n_components,
            "accuracy": float(acc), "precision_macro": float(p),
            "recall_macro": float(r), "f1_macro": float(f1),
            "per_class": {
                CLASS_NAMES[i]: {
                    "precision": float(p_cls[i]), "recall": float(r_cls[i]),
                    "f1": float(f1_cls[i]), "support": int(support_cls[i]),
                } for i in range(3)
            },
            "y_true": y_te.tolist(), "y_pred": pred.tolist(),  # for the confusion matrix aggregated across all folds
        })
        print(f"  [k={k}, fold {fold_idx+1}/{k}] n_train={len(y_tr)} n_test={len(y_te)} "
              f"acc={acc:.4f} f1={f1:.4f}")

    elapsed = time.time() - t0
    accs = [r["accuracy"] for r in fold_results]
    f1s = [r["f1_macro"] for r in fold_results]
    ps = [r["precision_macro"] for r in fold_results]
    rs = [r["recall_macro"] for r in fold_results]
    n_skipped = k - len(fold_results)

    # Compute the confusion matrix over all folds' predictions combined
    # (the aggregated error pattern is clearer than looking at each fold separately)
    all_y_true = [v for r in fold_results for v in r["y_true"]]
    all_y_pred = [v for r in fold_results for v in r["y_pred"]]
    cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1, 2]).tolist()

    # Also aggregate per-class metrics as an average across all folds
    per_class_agg = {}
    for cls in CLASS_NAMES:
        per_class_agg[cls] = {
            "precision_mean": float(np.mean([r["per_class"][cls]["precision"] for r in fold_results])),
            "recall_mean": float(np.mean([r["per_class"][cls]["recall"] for r in fold_results])),
            "f1_mean": float(np.mean([r["per_class"][cls]["f1"] for r in fold_results])),
        }

    summary = {
        "k": k, "elapsed_sec": round(elapsed, 1),
        "n_folds_completed": len(fold_results), "n_folds_skipped": n_skipped,
        "accuracy_mean": float(np.mean(accs)), "precision_mean": float(np.mean(ps)),
        "recall_mean": float(np.mean(rs)), "f1_mean": float(np.mean(f1s)),
        "accuracy_std": float(np.std(accs)),
        "confusion_matrix": cm,  # 3x3, rows=true class, columns=predicted class (Control/Prodromal/PD order)
        "per_class_mean": per_class_agg,
        "vs_single_holdout_baseline": {
            k2: round(summary_val - SINGLE_HOLDOUT_BASELINE[k2], 4)
            for k2, summary_val in [
                ("accuracy", float(np.mean(accs))), ("precision_macro", float(np.mean(ps))),
                ("recall_macro", float(np.mean(rs))), ("f1_macro", float(np.mean(f1s))),
            ]
        },
        "folds": fold_results,
    }
    skip_note = f" ({n_skipped} fold(s) excluded due to CCA non-convergence)" if n_skipped else ""
    print(f"[k={k} summary] Accuracy={summary['accuracy_mean']:.4f}(+-{summary['accuracy_std']:.4f}) "
          f"Precision={summary['precision_mean']:.4f} Recall={summary['recall_mean']:.4f} "
          f"F1={summary['f1_mean']:.4f}  (elapsed {elapsed:.1f}s){skip_note}")
    print(f"  Per-class F1: Control={per_class_agg['Control']['f1_mean']:.4f} "
          f"Prodromal={per_class_agg['Prodromal']['f1_mean']:.4f} PD={per_class_agg['PD']['f1_mean']:.4f}")
    print(f"  Difference vs. single holdout: Accuracy {summary['vs_single_holdout_baseline']['accuracy']:+.4f}")
    return summary


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    cnn, resnet = load_models()
    print("Models loaded. Starting Model-3 (CCA+GB, before WOA) k-fold evaluation.\n")

    all_summaries = {}
    for k in (5, 10, 15):
        print(f"=== k={k} ===")
        all_summaries[k] = run_kfold(cnn, resnet, k)
        print()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model3_kfold_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print(f"Result saved: {out_path}")

    print("\n=== Compared with the paper's Table 6 (Model-3) ===")
    paper = {5: (0.916, 0.886, 0.935, 0.905), 10: (0.924, 0.882, 0.928, 0.918), 15: (0.948, 0.904, 0.956, 0.938)}
    for k in (5, 10, 15):
        s = all_summaries[k]
        pa, pr, pp, pf = paper[k]
        print(f"k={k}: ours Acc={s['accuracy_mean']:.3f}(paper {pa}) "
              f"Recall={s['recall_mean']:.3f}(paper {pr}) Precision={s['precision_mean']:.3f}(paper {pp}) "
              f"F1={s['f1_mean']:.3f}(paper {pf})")

    print("\n=== Per-class F1 (averaged over all folds) ===")
    for k in (5, 10, 15):
        pc = all_summaries[k]["per_class_mean"]
        print(f"k={k}: Control={pc['Control']['f1_mean']:.3f} "
              f"Prodromal={pc['Prodromal']['f1_mean']:.3f} PD={pc['PD']['f1_mean']:.3f}")

    print("\n=== Aggregated Confusion Matrix (rows=true, columns=predicted - Control/Prodromal/PD order) ===")
    for k in (5, 10, 15):
        print(f"k={k}:")
        for row_name, row in zip(CLASS_NAMES, all_summaries[k]["confusion_matrix"]):
            print(f"  true={row_name:9s} pred[Control={row[0]:3d} Prodromal={row[1]:3d} PD={row[2]:3d}]")

    print("\n=== k-fold average difference vs. single holdout (45.65%) ===")
    for k in (5, 10, 15):
        v = all_summaries[k]["vs_single_holdout_baseline"]
        print(f"k={k}: Accuracy {v['accuracy']:+.4f}, F1 {v['f1_macro']:+.4f}")
