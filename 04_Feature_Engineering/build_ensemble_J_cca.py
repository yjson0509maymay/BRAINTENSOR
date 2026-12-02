# -*- coding: utf-8 -*-
"""Final artifact-generation script that wires up the 4-model ensemble
(CNN Variant3=ours, ResNet=ours, CCA=teammate J's, WOA=ours) for the actual
service.

Everything runs as one continuous pass (feature extraction -> CCA fit -> WOA
-> final classifier training -> save). Previously the CCA transformer and WOA
were run separately in different processes, and floating-point error got
amplified over 200 WOA iterations, causing the mask to fail to reproduce
(2026-07-28); this script was unified into one to avoid that problem.

CCA uses teammate J's IndependentPCARCCA (ported into cca_ridge_J.py) -
applies J's grid-search-selected configuration as-is (pca_x=40, pca_y=10,
ridge=0.1, standardize=False, fusion=concat, n_components=10) to the features
extracted from our CNN/ResNet checkpoints.
WOA is run only once instead of 20 independent runs (20 runs take 2.4 hours,
and since it was already confirmed that average performance is lower than
CNN alone, the "pick the best" approach isn't used anyway - the single run
with seed=42 is adopted as the final result as-is)."""
import os
import sys
import time
import joblib
import numpy as np

_ROOT = r"D:\new tensor"
sys.path.insert(0, os.path.join(_ROOT, "02_Model_Definition"))
sys.path.insert(0, os.path.join(_ROOT, "03_Model_Training"))
sys.path.insert(0, os.path.join(_ROOT, "04_Feature_Engineering"))

from train_ablation import build_loaders
from extract_features import load_cnn, load_resnet, extract_all
from cca_ridge_J import IndependentPCARCCA
from woa_feature_selection import binary_woa_feature_selection

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

OUT_DIR = os.path.join(_ROOT, "04_Feature_Engineering")

# Configuration adopted from teammate J's cca_paper_performance_v3_results_J.xlsx Best_Config sheet
CCA_PARAMS = dict(pca_x=40, pca_y=10, standardize=False, ridge=0.1, seed=42, eigenvalue_tol=1e-12)
CCA_N_COMPONENTS = 10
CCA_FUSION = "concat"
WOA_SEED = 42


def evaluate(Xtr, ytr, Xte, yte):
    clf = GradientBoostingClassifier(random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    return clf, {"accuracy": float(acc), "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f1)}


def main():
    print("[1/5] Loading CNN(Variant3, ours)+ResNet(ours) and extracting features")
    cnn, _ = load_cnn()
    resnet, _ = load_resnet()
    csv_path = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
    image_dir = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")
    train_loader, val_loader, test_loader = build_loaders(csv_path, image_dir, 32, 42)
    fv3_train, fv4_train, y_train, _ = extract_all(cnn, resnet, train_loader)
    fv3_val, fv4_val, y_val, _ = extract_all(cnn, resnet, val_loader)
    fv3_test, fv4_test, y_test, _ = extract_all(cnn, resnet, test_loader)
    print(f"  train fv3={fv3_train.shape} fv4={fv4_train.shape}")

    print("[2/5] Fitting CCA (teammate J's IndependentPCARCCA implementation)")
    cca = IndependentPCARCCA(**CCA_PARAMS)
    cca.fit(fv3_train, fv4_train)
    print(f"  available_components={cca.available_components}")
    z_train = cca.transform_fused(fv3_train, fv4_train, CCA_N_COMPONENTS, CCA_FUSION)
    z_val = cca.transform_fused(fv3_val, fv4_val, CCA_N_COMPONENTS, CCA_FUSION)
    z_test = cca.transform_fused(fv3_test, fv4_test, CCA_N_COMPONENTS, CCA_FUSION)
    print(f"  z_train={z_train.shape} z_val={z_val.shape} z_test={z_test.shape}")

    print("[3/5] Evaluating Model-3 (before WOA)")
    _, m3_result = evaluate(z_train, y_train, z_test, y_test)
    print(f"  {m3_result}")

    print(f"[4/5] Running WOA feature selection once (seed={WOA_SEED}) - population=100, iterations=200...")
    t0 = time.time()
    mask, best_fit, hist = binary_woa_feature_selection(z_train, y_train, seed=WOA_SEED)
    elapsed = time.time() - t0
    print(f"  Done: selected={mask.sum()}/{len(mask)} fitness={best_fit:.4f} elapsed={elapsed:.1f}s")

    print("[5/5] Training and saving the final classifier")
    clf, m4_result = evaluate(z_train[:, mask], y_train, z_test[:, mask], y_test)
    print(f"  Model-4 (after WOA): {m4_result}")

    joblib.dump(cca, os.path.join(OUT_DIR, "ensemble_J_cca_transformer.joblib"))
    np.save(os.path.join(OUT_DIR, "ensemble_J_woa_mask.npy"), mask)
    joblib.dump(clf, os.path.join(OUT_DIR, "ensemble_J_final_classifier.joblib"))
    import json
    summary = {
        "cca_source": "동료 J의 IndependentPCARCCA (cca_ridge_J.py)",
        "cca_params": CCA_PARAMS,
        "cca_n_components": CCA_N_COMPONENTS,
        "cca_fusion": CCA_FUSION,
        "woa_seed": WOA_SEED,
        "woa_n_selected": int(mask.sum()),
        "woa_fitness": float(best_fit),
        "model3_before_woa": m3_result,
        "model4_after_woa": m4_result,
        "cnn_checkpoint": "ablation_variant3_20260726_035445_acc50.0.pt",
        "resnet_checkpoint": "resnet3d_20260722_170643_acc54.3.pt",
    }
    with open(os.path.join(OUT_DIR, "ensemble_J_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved: ensemble_J_cca_transformer.joblib, ensemble_J_woa_mask.npy, ensemble_J_final_classifier.joblib, ensemble_J_summary.json")


if __name__ == "__main__":
    main()
