# -*- coding: utf-8 -*-
"""
woa_feature_selection.py - WOA (Whale Optimization Algorithm) based binary feature selection (Model-4)

Basis: the reference paper (07_Document, Priyadharshini et al., 2024, Sci Rep),
"WOA for feature selection" section (Eq.8-17), Table 7 (hyperparameters).
- Constant(b)=1, Threshold(thres)=0.5, Population Size=100, Number of iterations=200,
  Search bounds=[0,1], No. of independent runs=20 (exactly as in Table 7)
- Fitness function Eq.17: f = alpha*R(D) + (1-alpha)*|R|/|N|
  R(D) = KNN classification error rate, |R| = number of selected features, |N| = total number of features
- WOA is applied to the CCA fusion result (fused feature) - per the paper's
  text (Model-4 section): "applies... WOA to select the **optimal fused
  features**" (meaning it's applied to the post-CCA result, not the original
  2000-d features before CCA - confirming the CCA->WOA order).

[Values not specified in the paper, decided by this project]
- alpha (fitness weight): no value given in Table 7. Adopted alpha=0.99, the
  value commonly used in feature-selection WOA literature (near-absolute
  weight on accuracy, with reducing the feature count as a secondary goal).
- K for KNN: not specified in the paper. Uses K=5 (scikit-learn's approximate default).
- Binarization (continuous->binary) method: Table 7 states "Lower and upper
  bound = 0 and 1" - meaning the search space itself is fixed to [0,1].
  [2026-07-24, one round of trial and error] At one point a sigmoid
  transform was added, following standard Binary WOA literature (the
  Mirjalili & Lewis line, which usually squashes unbounded/symmetric-range
  position values through a sigmoid), but it was found that sigmoid(x) is
  always >=0.5 whenever x>=0, so when position values are already restricted
  to [0,1], this pushes values past threshold=0.5 and biases everything
  toward "always selected" (confirmed in a dummy-data self-test, where all
  40/40 features got selected). It's more sound to interpret Table 7's
  stated bounds=[0,1] as meaning the position value itself is already used
  like a [0,1] probability, so this was reverted to comparing the position
  value directly against the threshold, without a sigmoid.
- Fitness evaluation protocol (how train/test is split when computing
  R(D)): the paper only says "the classification error rate of a KNN
  classifier" without specifying the concrete protocol (fixed holdout vs.
  cross-validation). [2026-07-24 decision] Since every other stage of this
  project (Table3/5's "grid search and cross-validation," the 15-fold CV in
  Model-3/4's final evaluation, the 5/10/15-fold in Table6) uses
  cross-validation as the standard, 3-fold cross-validation
  (cross_val_score) was adopted here too for consistency with the paper's
  overall methodology - when a fixed train/val split was tried in
  03_Model_Training, performance after applying WOA was actually worse than
  baseline (judged to be a sign of overfitting), but switching to 3-fold CV
  showed an improvement over baseline on actual data (see
  03_Model_Training/results/04pipeline_real_data_20runs_result.json).
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

# ---- Table 7 hyperparameters (exactly as in the paper) ----
POP_SIZE = 100
N_ITER = 200
LB, UB = 0.0, 1.0
B_CONST = 1.0
THRESHOLD = 0.5
N_INDEPENDENT_RUNS = 20

# ---- Not specified in the paper, decided by this project ----
ALPHA = 0.99
BETA = 1 - ALPHA
KNN_K = 5


def _fitness(mask, X, y, alpha=ALPHA, knn_k=KNN_K, cv=3):
    n_total = X.shape[1]
    n_selected = int(mask.sum())
    if n_selected == 0:
        return 1.0  # If no features are selected, treat as the worst possible fitness (100% error rate)
    X_sel = X[:, mask.astype(bool)]
    knn = KNeighborsClassifier(n_neighbors=min(knn_k, len(y) - 1))
    try:
        scores = cross_val_score(knn, X_sel, y, cv=min(cv, len(np.unique(y))))
        acc = scores.mean()
    except Exception:
        acc = 0.0
    error_rate = 1.0 - acc
    return alpha * error_rate + (1 - alpha) * (n_selected / n_total)


def binary_woa_feature_selection(X, y, population_size=POP_SIZE, iterations=N_ITER,
                                  b=B_CONST, threshold=THRESHOLD, alpha=ALPHA, seed=42,
                                  verbose=False):
    """
    Selects the optimal feature subset from X(N, D) using binary WOA (a single run).
    Returns: best_mask(D,) bool array, best_fitness(float), history(list, best fitness per iteration)
    """
    rng = np.random.default_rng(seed)
    n_features = X.shape[1]

    positions = rng.uniform(LB, UB, size=(population_size, n_features))

    def to_binary(pos):
        return (pos > threshold).astype(np.float64)

    fitness = np.array([_fitness(to_binary(positions[i]), X, y, alpha=alpha)
                         for i in range(population_size)])
    best_idx = np.argmin(fitness)
    best_pos = positions[best_idx].copy()
    best_fit = fitness[best_idx]
    history = [best_fit]

    for t in range(iterations):
        a = 2 - t * (2 / iterations)  # a: linearly decreases 2 -> 0 (Eq.9)
        for i in range(population_size):
            r1, r2 = rng.random(), rng.random()
            A = 2 * a * r1 - a
            C = 2 * r2
            p = rng.random()
            l = rng.uniform(-1, 1)

            if p < 0.5:
                if abs(A) < 1:
                    # Encircling prey (Eq.8-10)
                    D = np.abs(C * best_pos - positions[i])
                    positions[i] = best_pos - A * D
                else:
                    # Exploration: search relative to a randomly chosen individual (Eq.14-16)
                    rand_idx = rng.integers(0, population_size)
                    D = np.abs(C * positions[rand_idx] - positions[i])
                    positions[i] = positions[rand_idx] - A * D
            else:
                # Bubble-net attack: spiral update (Eq.11-13)
                D_prime = np.abs(best_pos - positions[i])
                positions[i] = D_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + best_pos

            positions[i] = np.clip(positions[i], LB, UB)

        fitness = np.array([_fitness(to_binary(positions[i]), X, y, alpha=alpha)
                             for i in range(population_size)])
        gen_best_idx = np.argmin(fitness)
        if fitness[gen_best_idx] < best_fit:
            best_fit = fitness[gen_best_idx]
            best_pos = positions[gen_best_idx].copy()
        history.append(best_fit)
        if verbose and (t % max(1, iterations // 10) == 0):
            print(f"  [WOA] iter {t}/{iterations}  best_fitness={best_fit:.4f}")

    best_mask = (best_pos > threshold).astype(bool)
    return best_mask, best_fit, history


def run_independent_trials(X, y, n_runs=N_INDEPENDENT_RUNS, seed_base=1000, **kwargs):
    """Reproduces Table 7's "No. of independent runs=20" - calls
    binary_woa_feature_selection() repeatedly with a different seed per run
    and returns a list of results."""
    results = []
    for run_i in range(n_runs):
        mask, best_fit, history = binary_woa_feature_selection(X, y, seed=seed_base + run_i, **kwargs)
        results.append({"run": run_i, "seed": seed_base + run_i, "mask": mask,
                         "fitness": best_fit, "history": history})
    return results


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 40))
    y = rng.integers(0, 3, size=60)
    mask, fit, hist = binary_woa_feature_selection(
        X, y, population_size=5, iterations=3, verbose=True
    )
    print("selected features:", mask.sum(), "/", len(mask), "best_fitness:", fit)
