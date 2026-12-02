# -*- coding: utf-8 -*-
"""
dataset.py - PPMI T2 MRI dataset loader and paper-spec evaluation splits

Basis: 모델_아키텍처_분석.md (model architecture analysis doc) Table 5
(3D-CNN/3D-ResNet training: 70% Train, 15%+15% Test/Val, k-fold=5),
Table 6 (Model 3/4: 5-fold, 10-fold, 15-fold cross validation).

Replaces the earlier session's dataset.py (which supported only a single
70/15/15 hold-out). This version provides both split strategies:

  1. get_holdout_split()  - for standalone 3D-CNN/3D-ResNet training (Table 5
     spec: 70% Train, remaining 30% as Test/Validation. The paper does not
     specify the exact split between those two, so this keeps the project's
     existing convention of an even 15%/15% split - see DEVIATIONS.md)
  2. get_kfold_splits()   - for evaluating Model 3/4 (ML classifiers after
     CCA fusion + WOA optimization) (Table 6 spec: supports k=5, 10, 15)

All splits are performed at the subject level, so that multiple scans from
the same subject never leak across train/val/test (an existing project
principle, kept as-is).
"""
import os
import csv
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import rotate


def _load_samples(csv_path):
    samples = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)
    return samples


def _group_by_subject(samples):
    subject_to_samples = {}
    for s in samples:
        subject_to_samples.setdefault(s["Subject"], []).append(s)
    return subject_to_samples


def _subject_labels(subject_to_samples):
    subjects = list(subject_to_samples.keys())
    labels = [int(subject_to_samples[s][0]["label"]) for s in subjects]
    return subjects, labels


class PPMIT2Dataset(Dataset):
    """56x56x56 T2 MRI volume dataset (based on 전처리06_리사이즈_최종 / 06_resized)"""

    def __init__(self, samples, image_dir, transform=None, cache=False):
        self.samples = samples
        self.image_dir = image_dir
        self.transform = transform
        self.cache = cache
        if cache:
            self.cached_data = {}
            for s in samples:
                sid = s["sample_id"]
                path = os.path.join(image_dir, f"{sid}.nii.gz")
                self.cached_data[sid] = nib.load(path).get_fdata(dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sid = s["sample_id"]
        label = int(s["label"])

        if self.cache:
            data = self.cached_data[sid].copy()
        else:
            path = os.path.join(self.image_dir, f"{sid}.nii.gz")
            data = nib.load(path).get_fdata(dtype=np.float32)

        if self.transform:
            data = self.transform(data)

        data = np.expand_dims(data, axis=0)  # (1,56,56,56)
        return torch.tensor(data, dtype=torch.float32), torch.tensor(label, dtype=torch.long), sid


def augment_volume_3d(data, rng=None, use_rotation=True):
    """Applied on-the-fly to the train set only. The paper does not specify the
    concrete technique - these are the project's own parameters (see DEVIATIONS.md)"""
    if rng is None:
        rng = np.random.default_rng()
    aug = data.copy()
    if use_rotation:
        angle = float(rng.uniform(-8.0, 8.0))
        axes = [(0, 1), (0, 2), (1, 2)][int(rng.integers(0, 3))]
        aug = rotate(aug, angle=angle, axes=axes, reshape=False, order=1, mode="nearest")
    if rng.random() < 0.5:
        axis = int(rng.integers(0, 3))
        aug = np.flip(aug, axis=axis)
    scale = float(rng.uniform(0.95, 1.05))
    shift = float(rng.uniform(-0.05, 0.05))
    noise = rng.normal(0.0, 0.01, size=aug.shape)
    aug = aug * scale + shift + noise
    return aug.astype(np.float32)


def get_holdout_split(csv_path, seed=42, train_frac=0.70, val_frac=0.15):
    """
    Split for standalone 3D-CNN / 3D-ResNet training (Table 5: 70% Train, 15%+15% Test/Val)
    Subject-level stratified split.
    """
    rng = np.random.default_rng(seed)
    samples = _load_samples(csv_path)
    subject_to_samples = _group_by_subject(samples)
    subjects, labels = _subject_labels(subject_to_samples)

    label_to_subs = {}
    for sub, lab in zip(subjects, labels):
        label_to_subs.setdefault(lab, []).append(sub)

    train_subs, val_subs, test_subs = [], [], []
    for lab, subs in label_to_subs.items():
        subs = np.array(subs)
        rng.shuffle(subs)
        n = len(subs)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        train_subs.extend(subs[:n_train])
        val_subs.extend(subs[n_train:n_train + n_val])
        test_subs.extend(subs[n_train + n_val:])

    def expand(subs):
        out = []
        for sub in subs:
            out.extend(subject_to_samples[sub])
        return out

    return expand(train_subs), expand(val_subs), expand(test_subs)


def get_kfold_splits(csv_path, k=5, seed=42):
    """
    K-fold split for evaluating Model 3/4 (CCA fusion + WOA optimization) (Table 6: supports k=5, 10, 15)
    Subject-level stratified k-fold. Each fold yields a (train_samples, test_samples) tuple.
    """
    if k not in (5, 10, 15):
        raise ValueError(f"Paper Table 6 only uses k=5,10,15 (requested: {k})")

    samples = _load_samples(csv_path)
    subject_to_samples = _group_by_subject(samples)
    subjects, labels = _subject_labels(subject_to_samples)

    label_to_subs = {}
    for sub, lab in zip(subjects, labels):
        label_to_subs.setdefault(lab, []).append(sub)

    rng = np.random.default_rng(seed)
    # Shuffle subjects within each label, then distribute evenly into k folds (stratified k-fold, subject-level)
    label_folds = {}
    for lab, subs in label_to_subs.items():
        subs = np.array(subs)
        rng.shuffle(subs)
        label_folds[lab] = np.array_split(subs, k)

    for fold_idx in range(k):
        test_subs = []
        train_subs = []
        for lab in label_folds:
            for i, chunk in enumerate(label_folds[lab]):
                if i == fold_idx:
                    test_subs.extend(chunk)
                else:
                    train_subs.extend(chunk)

        def expand(subs):
            out = []
            for sub in subs:
                out.extend(subject_to_samples[sub])
            return out

        yield expand(train_subs), expand(test_subs)


def get_kfold_splits_with_val(csv_path, k=5, seed=42, val_frac=0.15):
    """
    For k-fold cross validation of the 3D-CNN/3D-ResNet training itself (Table 5: "k-fold CV=5").
    Unlike get_kfold_splits(), this yields a 3-way (train, val, test) split, because
    training needs a validation set for early stopping / checkpoint selection.

    [Added 2026-07-23, project's own decision] Paper Table 5 only specifies "k-fold
    CV=5" and does not state where, within the fold structure, to carve out the
    validation set used for the training run's own early stopping / checkpoint
    selection. This reuses the exact same fold-splitting logic as get_kfold_splits()
    (used for Model-3/4 evaluation, for reproducibility), and additionally carves out
    val_frac per label from the remaining train portion - a nested holdout approach.
    This avoids making the sample too small, since the dataset is already small
    (303 subjects) and creating yet another separate validation fold would shrink
    it further.
    """
    if k not in (5, 10, 15):
        raise ValueError(f"Paper Table 6 only uses k=5,10,15 (requested: {k})")

    samples = _load_samples(csv_path)
    subject_to_samples = _group_by_subject(samples)
    subjects, labels = _subject_labels(subject_to_samples)

    label_to_subs = {}
    for sub, lab in zip(subjects, labels):
        label_to_subs.setdefault(lab, []).append(sub)

    rng = np.random.default_rng(seed)
    label_folds = {}
    for lab, subs in label_to_subs.items():
        subs = np.array(subs)
        rng.shuffle(subs)
        label_folds[lab] = np.array_split(subs, k)

    def expand(subs):
        out = []
        for sub in subs:
            out.extend(subject_to_samples[sub])
        return out

    for fold_idx in range(k):
        test_subs = []
        remain_by_label = {}
        for lab in label_folds:
            remain = []
            for i, chunk in enumerate(label_folds[lab]):
                if i == fold_idx:
                    test_subs.extend(chunk)
                else:
                    remain.extend(chunk)
            remain_by_label[lab] = remain

        # Split off val_frac per label from `remain` (= train+val candidates). Shuffle with
        # a different seed per fold so val composition doesn't overlap across folds
        # (reproducibility is kept via seed+fold_idx).
        fold_rng = np.random.default_rng(seed * 1000 + fold_idx)
        train_subs, val_subs = [], []
        for lab, subs in remain_by_label.items():
            subs = np.array(subs)
            fold_rng.shuffle(subs)
            n_val = max(1, int(round(len(subs) * val_frac)))
            val_subs.extend(subs[:n_val])
            train_subs.extend(subs[n_val:])

        yield expand(train_subs), expand(val_subs), expand(test_subs)


def get_dataloaders(csv_path, image_dir, batch_size=8, seed=42):
    train_samples, val_samples, test_samples = get_holdout_split(csv_path, seed=seed)

    exists = lambda s: os.path.exists(os.path.join(image_dir, f"{s['sample_id']}.nii.gz"))
    train_samples = [s for s in train_samples if exists(s)]
    val_samples = [s for s in val_samples if exists(s)]
    test_samples = [s for s in test_samples if exists(s)]

    train_ds = PPMIT2Dataset(train_samples, image_dir,
                              transform=lambda x: augment_volume_3d(x, np.random.default_rng()))
    val_ds = PPMIT2Dataset(val_samples, image_dir, transform=None)
    test_ds = PPMIT2Dataset(test_samples, image_dir, transform=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Holdout Split: Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}")
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    csv_path = r"d:\Brain_Tensor\01_Preprocessing\data_final_303.csv"
    for k in (5, 10, 15):
        folds = list(get_kfold_splits(csv_path, k=k))
        sizes = [(len(tr), len(te)) for tr, te in folds]
        print(f"k={k}: fold sizes (train,test) = {sizes}")
