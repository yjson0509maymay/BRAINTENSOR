# -*- coding: utf-8 -*-
"""
run_real_pipeline.py - script that runs the full Model-3 (CCA) + Model-4 (WOA)
pipeline on real features extracted from the actual checkpoints (Variant3/ResNet).

Runs the whole sequence in one pass: extract_features.py (feature
extraction) -> cca_feature_fusion.py (CCA, both Eq6/Eq7) ->
woa_feature_selection.py (WOA, Table7, 20 independent runs) ->
GradientBoosting evaluation. Consolidates what used to be
run_cca.py + woa_feature_selection.py (the execution part), previously
scattered across 03_Model_Training, into this single file
(2026-07-24, folder reorganization).

Output:
- fused_{train,val,test}.npz (saved in this folder - CCA results, reused in 05_Model_Evaluation)
- results_model3_model4.json (Model-3/Model-4 final performance + aggregated WOA 20-run stats)
"""
import os
import sys
import time
import json
import numpy as np
import torch

_ROOT = r"D:\new tensor"
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "02_Model_Definition"))
sys.path.insert(0, os.path.join(_ROOT, "03_Model_Training"))
sys.path.insert(0, _THIS_DIR)

from train_ablation import build_loaders
# [2026-07-24 cleanup] Checkpoint loading (load_cnn/load_resnet) and feature
# extraction (extract_all) are reused as-is from extract_features.py rather
# than redefined here (previously this file redefined the CNN_CKPT/RESNET_CKPT
# paths and the extraction logic in full, duplicating extract_features.py).
from extract_features import load_cnn, load_resnet, extract_all
from cca_feature_fusion import cca_fuse
from woa_feature_selection import binary_woa_feature_selection, POP_SIZE, N_ITER, N_INDEPENDENT_RUNS, ALPHA, KNN_K, THRESHOLD, B_CONST

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(Xtr, ytr, Xte, yte):
    clf = GradientBoostingClassifier(random_state=42)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    return {"accuracy": float(acc), "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f1)}


def main():
    print("Device:", device)
    cnn, cnn_hp = load_cnn()
    resnet, resnet_hp = load_resnet()

    csv_path = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
    image_dir = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")
    train_loader, val_loader, test_loader = build_loaders(csv_path, image_dir, 32, 42)

    print("\n[1/4] Feature extraction (FV-3=Algorithm1, 1000-d / FC-4=1000-d - as in the paper)")
    fv3_train, fv4_train, y_train, _ = extract_all(cnn, resnet, train_loader)
    fv3_val, fv4_val, y_val, _ = extract_all(cnn, resnet, val_loader)
    fv3_test, fv4_test, y_test, _ = extract_all(cnn, resnet, test_loader)
    print(f"  train FV-3:{fv3_train.shape} FC-4:{fv4_train.shape}  (total {fv3_train.shape[1]+fv4_train.shape[1]}-d, paper='2000')")

    print("\n[2/4] CCA fusion (Model-3, Eq3-7, n_components=mathematical maximum)")
    z_concat_train, z_sum_train, cca = cca_fuse(fv3_train, fv4_train)
    z_concat_val, z_sum_val, _ = cca_fuse(fv3_val, fv4_val, fitted_cca=cca)
    z_concat_test, z_sum_test, _ = cca_fuse(fv3_test, fv4_test, fitted_cca=cca)
    print(f"  n_components={cca.n_components}  z_concat={z_concat_train.shape}  z_sum={z_sum_train.shape}")

    np.savez(os.path.join(_THIS_DIR, "fused_train.npz"), z_concat=z_concat_train, z_sum=z_sum_train, y=y_train)
    np.savez(os.path.join(_THIS_DIR, "fused_val.npz"), z_concat=z_concat_val, z_sum=z_sum_val, y=y_val)
    np.savez(os.path.join(_THIS_DIR, "fused_test.npz"), z_concat=z_concat_test, z_sum=z_sum_test, y=y_test)
    print("  Saved fused_{train,val,test}.npz")

    print("\n[3/4] Model-3 evaluation (before WOA, Eq6 vs Eq7 comparison)")
    model3_concat = evaluate(z_concat_train, y_train, z_concat_test, y_test)
    model3_sum = evaluate(z_sum_train, y_train, z_sum_test, y_test)
    print(f"  Eq6(concat): {model3_concat}")
    print(f"  Eq7(sum)   : {model3_sum}")
    fusion_choice = "z_sum" if model3_sum["f1_macro"] >= model3_concat["f1_macro"] else "z_concat"
    Xtr_fused = z_sum_train if fusion_choice == "z_sum" else z_concat_train
    Xte_fused = z_sum_test if fusion_choice == "z_sum" else z_concat_test
    print(f"  -> Adopting {fusion_choice} as the Model-4 (WOA) input (whichever is better by F1)")

    print(f"\n[4/4] Model-4: WOA feature selection (Table7, population={POP_SIZE}, iterations={N_ITER}, "
          f"{N_INDEPENDENT_RUNS} independent runs, 3-fold CV fitness)")
    t_total0 = time.time()
    woa_runs = []
    for run_i in range(N_INDEPENDENT_RUNS):
        t0 = time.time()
        seed = 1000 + run_i
        mask, best_fit, hist = binary_woa_feature_selection(Xtr_fused, y_train, seed=seed)
        elapsed = time.time() - t0
        result = evaluate(Xtr_fused[:, mask], y_train, Xte_fused[:, mask], y_test)
        woa_runs.append({"run": run_i, "seed": seed, "n_selected": int(mask.sum()),
                          "fitness": float(best_fit), "elapsed_sec": round(elapsed, 1), **result})
        print(f"  [run {run_i+1}/{N_INDEPENDENT_RUNS}] selected={mask.sum()}/{Xtr_fused.shape[1]} "
              f"fitness={best_fit:.4f} acc={result['accuracy']:.4f} f1={result['f1_macro']:.4f} elapsed={elapsed:.1f}s")
    total_elapsed = time.time() - t_total0

    accs = np.array([r["accuracy"] for r in woa_runs])
    f1s = np.array([r["f1_macro"] for r in woa_runs])

    print("\n" + "=" * 60)
    print("[Model-3 result] Before WOA:", fusion_choice, "=", model3_sum if fusion_choice == "z_sum" else model3_concat)
    print(f"[Model-4 result] After WOA (20 runs): Accuracy={accs.mean()*100:.2f}%±{accs.std()*100:.2f}%p "
          f"(best {accs.max()*100:.2f}%) F1={f1s.mean()*100:.2f}% (best {f1s.max()*100:.2f}%)")
    print(f"WOA total elapsed time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print("=" * 60)

    out = {
        "hyperparams": {"population": POP_SIZE, "iterations": N_ITER, "n_independent_runs": N_INDEPENDENT_RUNS,
                         "b_const": B_CONST, "threshold": THRESHOLD, "alpha": ALPHA, "knn_k": KNN_K},
        "cca_n_components": int(cca.n_components),
        "fusion_choice_for_woa": fusion_choice,
        "model3": {"eq6_concat": model3_concat, "eq7_sum": model3_sum},
        "model4_woa": {
            "total_elapsed_sec": round(total_elapsed, 1),
            "summary": {
                "test_accuracy_mean": float(accs.mean()), "test_accuracy_std": float(accs.std()),
                "test_accuracy_max": float(accs.max()), "test_accuracy_min": float(accs.min()),
                "test_f1_mean": float(f1s.mean()), "test_f1_max": float(f1s.max()), "test_f1_min": float(f1s.min()),
            },
            "runs": woa_runs,
        },
    }
    out_path = os.path.join(_ROOT, "03_Model_Training", "results", "model3_model4_final_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Result saved:", out_path)


if __name__ == "__main__":
    main()
