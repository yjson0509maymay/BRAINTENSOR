# Brain_Tensor — Reproducing a PPMI T2 MRI-based Parkinson's Disease Diagnosis Paper

**Language:** English (this file) · [한국어](README.ko.md)

This project reproduces, as faithfully as possible, a published pipeline that
uses PPMI (Parkinson's Progression Markers Initiative) T2-weighted MRI data:
3D-CNN/3D-ResNet feature extraction, CCA feature fusion, WOA (Whale
Optimization Algorithm) feature selection, and evaluation with multiple
classifiers. This README is written strictly from the code and documents that
actually exist in this repository.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Goals](#project-goals)
- [Research Background](#research-background)
- [Reference Paper](#reference-paper)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
  - [Preprocessing](#preprocessing)
  - [Feature Engineering](#feature-engineering)
  - [Model](#model)
  - [Training](#training)
  - [Inference](#inference)
  - [Results](#results)
- [Differences from the Paper](#differences-from-the-paper)
- [Folder Structure](#folder-structure)
- [Generated Output Files](#generated-output-files)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project Workflow](#project-workflow)
- [References](#references)
- [License](#license)

## Project Overview

This repository contains the code and documentation used to reproduce the
preprocessing and modeling procedure described in the reference paper, on 303
T2-weighted MRI scans from the PPMI cohort (Control 110 / Prodromal 58 /
PD 135). The entire pipeline — from raw DICOM conversion to final classifier
evaluation — is organized into numbered folders that match execution order.

## Project Goals

- Reproduce the paper's reported results as closely as possible, using only
  the raw data available through this repository's pipeline.
- Follow the paper's Methods section as the primary source for preprocessing
  order; where it conflicts with other reference code, the paper takes
  priority, and the discrepancy is documented.
- Reproduce the paper's experimental setup (data splits, hyperparameters,
  evaluation metrics) for modeling as closely as possible.
- Record the rationale for every value this project had to decide on its own
  because the paper did not specify it
  (`03_Model_Training/DEVIATIONS.md`).

## Research Background

Parkinson's disease (PD) is difficult to diagnose early from clinical scales
alone, which motivates research into non-invasive imaging biomarkers such as
MRI. The reference paper proposes a hybrid pipeline that extracts features
from T2-weighted MRI using two deep learning backbones (3D-CNN and
3D-ResNet), fuses the two feature sets with CCA, selects an optimal feature
subset with WOA, and classifies Control / Prodromal / PD (3-class) with
traditional classifiers (SVM/KNN/GB/RF). This repository aims to reproduce
that pipeline using the publicly available PPMI dataset.

## Reference Paper

> Priyadharshini, S. et al. "Automated Parkinson's disease diagnosis using T2-weighted
> MRI with hybrid deep learning and whale optimization." *Scientific Reports* 14, 23394
> (2024). https://doi.org/10.1038/s41598-024-74405-5

The original paper PDF is **not included** in this repository for copyright
reasons — please use the DOI above. See
[`07_Document/README.md`](07_Document/README.md) for the full list of cited
references.

## Dataset

| Item | Detail |
|---|---|
| Source | PPMI (Parkinson's Progression Markers Initiative) |
| Sequence | T2-weighted MRI (FLAIR series excluded) |
| Total subjects | 303 |
| Control | 110 |
| Prodromal | 58 |
| Parkinson's disease (PD) | 135 |
| Final image format | 3D NIfTI (.nii.gz), 56×56×56 voxels, registered to MNI152 |
| Metadata | `01_Preprocessing/data_0713.csv` |

`data_0713.csv` has the columns `sample_id, Subject, Image Data ID, Group,
label, Sex, Age, Visit, Description, Acq Date, raw_dicom_dir,
dicom_file_count`, where `label` is Control=0, Prodromal=1, PD=2. The raw
DICOM data and intermediate/final preprocessing outputs
(`01_Preprocessing/전처리_0713/`, etc.) are excluded from this repository via
`.gitignore` due to their size. Only code, CSV metadata, QC images, and
documentation are included here.

## Project Structure

### Preprocessing

Located in `01_Preprocessing/`, consisting of 6 stages (following the paper's
Methods order).

1. DICOM → 3D NIfTI conversion
2. FSL BET brain extraction (skull stripping)
3. ANTs N4 bias-field correction
4. FSL FLIRT 12-DOF affine registration to MNI152 standard space
5. Z-score normalization over non-zero brain voxels, clipped to [-5, 5]
6. Resize to 56×56×56

The steps above describe the **original (baseline)** pipeline
(`scripts/preparing.py` + `run_staged_preprocessing.py`, output in
`past/전처리_0713/`), which follows the paper's Methods text literally. In
practice, the **currently adopted** pipeline is `scripts/preparing_ref21order_v1.py`
(output in `전처리_ref21order_v1/`), which the `03_Model_Training` scripts
default to — it uses ANTsPy registration against a PD-specific atlas and
min-max normalization instead, and was adopted because it measurably
outperformed the baseline. Data splitting must be done at the `Subject`
level *before* augmentation is applied (and only to the train split), to
avoid data leakage. See `01_Preprocessing/README.md` for the full
comparison and exact commands for both.

### Feature Engineering

Located in `04_Feature_Engineering/`, consisting of two stages.

- `extract_features.py` — Extracts raw FC-1/FC-2/FC-4 outputs from the
  trained Variant3/ResNet checkpoints.
- `cca_feature_fusion.py` — Fuses the 3D-CNN's and 3D-ResNet's feature
  vectors with CCA (Canonical Correlation Analysis), using
  `sklearn.cross_decomposition.CCA`.
- `cca_ridge_J.py` / `build_ensemble_J_cca.py` — an alternative CCA
  implementation (`IndependentPCARCCA`/`RidgeCCA`, ported from a
  teammate's work) and the single-pass script that wires it into the
  4-model ensemble (CNN + ResNet + this CCA + WOA) for the service; see
  [`04_Feature_Engineering/README.md`](04_Feature_Engineering/README.md)
  for how this relates to `cca_feature_fusion.py`.
- `woa_feature_selection.py` — Selects an optimal subset from the fused
  features using a binary-mask WOA (Whale Optimization Algorithm), including
  the encircling-prey, bubble-net (spiral) attack, and exploration phases.
  Fitness is `alpha * KNN_error_rate + (1 - alpha) * selection_ratio`.
- `run_real_pipeline.py` — chains the above into one run against real
  checkpoint data, saving `fused_{train,val,test}.npz`.

### Model

The final adopted backbones are defined in `02_Model_Definition/final_cnn.py`
(`CNN3D`, an alias for `CNN3D_Variant3`) and `final_resnet.py` (`ResNet3D`).
Ablation variants (`CNN3D_Base`, `CNN3D_Variant1`, `CNN3D_Variant1_Untuned`,
`CNN3D_Variant2`, `CNN3D_Variant3`) are defined in `ablation_models.py`, and
the original literal reproduction of the paper's Figure 2 architecture is in
`cnn3d_figure2.py`.

| Model | Architecture summary | Output feature |
|---|---|---|
| `CNN3D` (Model-1, 3D-CNN) | 7 conv layers (32→64→128→256→512→1024→512→256) + 3 MaxPool + 3 BatchNorm, FC-1/FC-2 (1000 each) | FV-3 (concat, 2000-d) |
| `ResNet3D` (Model-2, 3D-ResNet) | 2-layer stem (1→32→64) + 5 Residual Blocks (3 Residual Units each, channels 64→128→256→512→512) + AdaptiveAvgPool, FC-4 | FC-4 (1000-d) |

Fusing both backbones' features with CCA yields Model-3 (without
optimization); applying WOA on top yields Model-4 (with optimization). Both
models are classified and evaluated with SVM/KNN/GB/RF
(`05_Model_Evaluation/ml_classifiers_kfold_eval.py`).

### Training

Located in `03_Model_Training/`.

- `dataset.py` — `PPMIT2Dataset` (56³ NIfTI loader), `augment_volume_3d`
  (rotation/flip/scale/noise augmentation, train split only),
  `get_holdout_split` (70/15/15 subject-level split, for standalone
  3D-CNN/3D-ResNet training), `get_kfold_splits` (k=5/10/15 subject-level
  stratified k-fold, for Model-3/4 evaluation).
- `train_cnn3d.py` / `train_resnet.py` / `train_ablation.py` — backbone
  training (LR=0.001 / 0.0001) → feature extraction (FV-3, FC-4) → CCA
  fusion → WOA optimization → k-fold (5/10/15) evaluation. Optimizer=Adam,
  weight_decay=0.0001, Epoch=30 (paper Table 5). The effective batch size
  (default 64, matching Table 3 Study 2 Variant 3) is reproduced via a
  smaller physical batch (`--batch_size`, default 8, what actually fits on
  the GPU) combined with gradient accumulation (e.g. physical 8 × 8
  accumulation steps = effective 64).
- `checkpoints/` — trained weights (excluded via `.gitignore`); `reports/`,
  `results/` — training/evaluation output.

### Inference

`09_Service/inference.py` takes an already-preprocessed 56³ volume and runs
inference, loading either a CNN3D variant or `ResNet3D` checkpoint (the two
have different constructor signatures, handled via a dedicated branch).
`09_Service/gradcam3d.py` provides 3D Grad-CAM for explainability (XAI),
picking the appropriate target layer per model class; for `ResNet3D`
specifically, the last residual block produced a degenerate (all-zero) CAM
in testing, so an earlier block is used instead (see the comment in
`gradcam3d.py` for the verification details).

Model evaluation itself is done via k-fold cross-validation:
`kfold_evaluate()` in `05_Model_Evaluation/ml_classifiers_kfold_eval.py` fits
a classifier on each fold and immediately runs `predict()` on that fold's
test data, computing metrics in the same function.

### Results

Training/evaluation run outputs (JSON, performance tables, etc.) are stored
in `03_Model_Training/results/` and `03_Model_Training/reports/`.

## Differences from the Paper

**Note**: the table below is a comparison of *design decisions baked into the
code*, not a comparison of *performance after running GPU training*. Where
the paper left a value unspecified, this project had to decide on one, and
every such decision (with its rationale) is recorded in full in
`03_Model_Training/DEVIATIONS.md`. The table below summarizes only the main
items. The **"Paper"** column is what the paper's text actually says; the
**"Actual Implementation"** column is what is actually written in this
repository's code (`final_cnn.py`, `final_resnet.py`, `dataset.py`, etc.).

| Component | Item | Paper (as written) | Actual implementation (as coded) | Reason for the difference |
|---|---|---|---|---|
| 3D-CNN | Conv stride/padding | Not specified at all | stride=1, padding=1 (SAME) | Figure 2 shows the per-stage output size as unchanged until pooling; this is the only standard combination that satisfies that |
| 3D-CNN | Flatten dimension | Stated as 12544, but doesn't arithmetically match the preceding conv output (7×7×7×256=87808) | AdaptiveAvgPool3d collapses only the depth axis to 1 → 7×7×256=12544 | Prioritized reproducing the paper's final stated number (12544) |
| 3D-CNN | FV-3 combination method | Eq. 2 in the text describes elementwise max (giving 1000-d), but the Figure 1 label says "FV-3 ×2000" | Combined via concatenation (2000-d) | The final dimension must be concatenation to match Figure 1's stated 2000 |
| 3D-ResNet | Channel widths (filter counts) | No numbers given anywhere in Figure 3 | 64→128→256→512→512 | No basis in the paper, so standard ResNet channel-doubling convention was applied |
| CCA | Number of components | Not specified | `min(n_samples-1, 100)` | A safe choice given the number of training samples and the two feature dimensions (2000, 1000) |
| WOA | Fitness weight alpha | Not specified | 0.99 | A commonly used value in WOA feature-selection literature (near-absolute weight on accuracy) |
| Classifiers | SVM/KNN/GB/RF hyperparameters | Not mentioned at all | scikit-learn defaults | No basis in the paper, so library defaults were used as-is |
| Training | 3D-CNN batch size | **Specified**: Table 3 (Study 2, Variant 3, 3D-CNN's best accuracy of 93.41%) uses Batch=64 | Effective batch 64 (physical batch 8 × 8 gradient-accumulation steps) | With channels up to 1024 on a 56³ input, loading a physical batch of 64 can exceed available VRAM; a smaller physical batch with accumulation reproduces the same effective batch as the paper |
| Training | Re-running Grid Search | States that Grid Search was used to find the optimal configuration | Did not re-run the full grid search; used the paper's reported final values directly (Adam, LR 0.001/0.0001) | Re-running the entire grid search is computationally excessive, and reproducing the paper's already-found optimum better fits this project's goal |

Per-stage preprocessing comparison is in
`07_Document/전처리비교_논문_vs_실제.xlsx`; the full pipeline comparison is in
`07_Document/파이프라인비교_논문_vs_실제.xlsx` (Korean filenames; both are
spreadsheet comparison tables, paper vs. actual implementation).

> Note: the table above only compares *what was written in the code*.
> Whether training that code on a real GPU actually reproduces the paper's
> reported accuracy can be checked in `03_Model_Training/results/` and
> `03_Model_Training/reports/`.

## Folder Structure

```
BRAINTENSOR/
├── 00_RawData/              Raw data notes (actual raw data not included in repo)
├── 01_Preprocessing/        6-stage preprocessing code/logs/metadata CSV, past/ (archived older versions)
├── 02_Model_Definition/     3D-CNN and 3D-ResNet architecture definitions (final_cnn.py, final_resnet.py)
├── 03_Model_Training/       Data splitting/augmentation, training orchestration, validation docs
├── 04_Feature_Engineering/  CCA fusion, WOA feature selection
├── 05_Model_Evaluation/     SVM/KNN/GB/RF training/inference/k-fold evaluation
├── 07_Document/             Paper citations, comparison docs, architecture analysis
├── 08_Visualization/        Preprocessing QC visuals
└── 09_Service/              Streamlit inference service
```

Folder numbers follow actual execution order (00→09). `02_Model_Definition`
and `03_Model_Training` are kept separate to distinguish "architecture
definitions" (code that doesn't change on reuse) from "training runs" (logs
and checkpoints that differ on every run).

Some subfolders and internal working notes still use Korean names/content —
these are either project-internal developer notes (`devnotes/` under
`01_Preprocessing/` and `03_Model_Training/`) or generated data folders. They
are referenced by their literal paths throughout this document.

## Generated Output Files

| File | Generated at | Content |
|---|---|---|
| `preprocessing_log.csv`, etc. | During preprocessing | Per-sample preprocessing status, error messages, per-stage timing for all 303 samples |
| `*_manifest_verification*.csv` | During preprocessing validation | Shape/integrity checks for the final resized output |
| `03_Model_Training/results/*.json` | During training/evaluation | Backbone training history (loss/acc), feature shapes, number of WOA-selected features, k-fold evaluation metrics |
| `checkpoints/*.pt` | After training | Trained 3D-CNN/3D-ResNet weights |

## Requirements

### Python version

The preprocessing environment, as noted at the top of
`01_Preprocessing/scripts/requirements.txt`, is **Python 3.12.3**.

### Preprocessing dependencies (`01_Preprocessing/scripts/requirements.txt`)

```
dicom2nifti==2.6.2
nibabel==5.4.2
numpy==2.4.6
pydicom==3.0.2
scipy==1.17.1
```

Re-running preprocessing from raw DICOM also requires external tools not
installable via pip: **FSL 6.0** (BET, FLIRT), **ANTs 2.6.5**
(N4BiasFieldCorrection), and **dcm2niix v1.0.20260416** (fallback DICOM
conversion path).

### Modeling dependencies (repository-root `requirements.txt`)

The libraries actually imported by `02_Model_Definition/` through
`09_Service/` are pinned in the repository-root
[`requirements.txt`](requirements.txt).

```
torch==2.6.0      # nn.Conv3d/BatchNorm3d/MaxPool3d, autograd, optim.Adam — trained with a CUDA 12.4 build
numpy==2.4.6
scipy==1.17.1     # scipy.ndimage.rotate (augmentation)
nibabel==5.4.2    # NIfTI I/O
scikit-learn==1.5.2  # CCA, KNeighborsClassifier, SVC, GradientBoosting/RandomForest, StratifiedKFold
joblib==1.4.2
openpyxl==3.1.5
streamlit>=1.38
```

- **PyTorch**: actual (CUDA) training used `torch==2.6.0+cu124` (see
  `03_Model_Training/devnotes/오류_수정_히스토리.md`, a Korean dev-notes
  file). CPU-only PyTorch 1.8.1 was used at one point purely to verify the
  code runs (smoke test, `DEVIATIONS.md` section 7) and is **not**
  recommended for actual training. See the comment at the top of
  `requirements.txt` for the install command matching your own GPU/CUDA
  version.
- **MONAI, TorchIO, SimpleITK, OpenCV, pandas, matplotlib**: none of these
  are imported anywhere in the current code. This repository implements the
  post-preprocessing pipeline using only nibabel (NIfTI I/O) and
  scipy.ndimage (augmentation), so none of the above are required.

### Installation

```bash
git clone https://github.com/yjson0509maymay/BRAINTENSOR.git
cd BRAINTENSOR

python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Preprocessing environment (only needed if re-running from raw DICOM)
pip install -r 01_Preprocessing/scripts/requirements.txt

# Modeling + service environment
pip install -r requirements.txt
pip install -r 09_Service/requirements.txt
```

## Usage

1. **Prepare data**: obtain the raw PPMI DICOM data and confirm that the
   `raw_dicom_dir` column in `01_Preprocessing/data_0713.csv` points to the
   correct path.
2. **Preprocess**: run `01_Preprocessing/scripts/run_staged_preprocessing.py`
   to perform all 6 stages in order (DICOM→NIfTI→BET→N4→FLIRT→normalize→56³
   resize).
3. **Train + Feature Engineering + Inference/Evaluation**:
   ```bash
   python 03_Model_Training/train_cnn3d.py --data-csv 01_Preprocessing/data_0713.csv
   python 03_Model_Training/train_resnet.py --data-csv 01_Preprocessing/data_0713.csv
   python 04_Feature_Engineering/build_ensemble_J_cca.py
   python 05_Model_Evaluation/ml_classifiers_kfold_eval.py
   ```
4. **Check individual modules (optional)**: `dataset.py`,
   `cca_feature_fusion.py`, `woa_feature_selection.py`, and
   `ml_classifiers_kfold_eval.py` each include a self-contained verification
   example in their `__main__` block, runnable directly with
   `python <filename>.py`.
5. **Check results**: after running, backbone training history, feature
   shapes, the number of WOA-selected features, and k-fold evaluation
   metrics (accuracy/precision/recall/f1) are saved under
   `03_Model_Training/results/`.
6. **Run the service (optional)**: launch this repository's own inference
   demo UI with `streamlit run 09_Service/app.py`.

> **Note on the publicly deployed demo**: https://parkinslens.streamlit.app/
> is **not** a deployment of `09_Service/app.py`. It is a separate companion
> project ("ParkinsLens", repo: `yjson0509maymay/PACScan`) — a clinical-style
> dashboard UI, originally built for a hackathon, that reuses this
> repository's trained checkpoints and preprocessing scripts. If you open
> that link expecting this repository's code, that's why the UI and
> branding look different.

## Project Workflow

```mermaid
flowchart TD
    A[Raw PPMI DICOM] --> B["01 Preprocessing\nDICOM→NIfTI→BET→N4→FLIRT→normalize→56³ resize"]
    B --> C["303 NIfTI volumes\n56x56x56"]
    C --> D["02/03 3D-CNN training\nModel-1, LR=0.001"]
    C --> E["02/03 3D-ResNet training\nModel-2, LR=0.0001"]
    D --> F["FV-3 feature extraction\n(FC-1+FC-2 concat, 2000d)"]
    E --> G["FC-4 feature extraction\n(1000d)"]
    F --> H["04 CCA feature fusion\nModel-3 (without optimization)"]
    G --> H
    H --> I["04 WOA feature selection\nModel-4 (with optimization)"]
    H --> J["05 k-fold (5/10/15) evaluation\nSVM/KNN/GB/RF"]
    I --> J
    J --> K["Results\nJSON: accuracy/precision/recall/f1"]
    K --> L["09 Streamlit service\nInference demo"]
```

## References

- Priyadharshini, S. et al. *Scientific Reports* 14, 23394 (2024).
  https://doi.org/10.1038/s41598-024-74405-5 (the reference paper; original
  PDF not included for copyright reasons)
- [`07_Document/README.md`](07_Document/README.md) — full citation list,
  including ref.21/22/23/31, with sources

## License

The code in this repository is licensed under the [MIT License](LICENSE).
This applies only to code written directly in this repository; the
following are under separate terms:
- **PPMI data**: governed by its own Data Use Agreement (see the PPMI
  website). This repository does not include the raw data.
- **Reference paper text**: the PDF is not included for copyright reasons;
  see the DOI under References above.

## Suggestions for Further Improvement

Noted while preparing this README, for future improvement.

**Missing documents**
- No `CONTRIBUTING.md` or issue/PR templates, which makes it harder for
  collaborators outside the original team to contribute.

**`.gitignore` improvements**
- Explicitly adding `*.pth`, `*.pt` (model weight extensions) and `*.json`
  (result files, if desired) patterns would help prevent large or
  personal result files from being accidentally committed in the future.

**Folder structure improvements**
- Because `02_Model_Definition` through `05_Model_Evaluation` live in
  separate top-level folders, the code manipulates `sys.path` directly to
  import across them. Long-term, bundling these into a single Python
  package (e.g. `src/brain_tensor/`) installed via `pip install -e .` would
  be more robust for import stability.

**For a public GitHub audience**
- Since PPMI data requires its own application process, adding a note that
  "to obtain this data, apply separately through PPMI (ppmi-info.org)" would
  reduce confusion for outside visitors.
