# -*- coding: utf-8 -*-
"""
cca_feature_fusion.py - CCA (Canonical Correlation Analysis) feature fusion (Model-3)

Basis: the reference paper (07_Document, Priyadharshini et al., 2024, Sci Rep),
"Canonical correlation analysis" section, Eq.(3)-(7).

[2026-07-24 correction - after re-checking the paper's original text]
Two things in the previous version of this file (written 2026-07-03) were
found to differ from the paper, after re-checking the original text in a
03_Model_Training session, and were corrected:

1. n_components had a self-imposed cap of 100, but the paper never mentions
   any such cap. Since CCA itself cannot mathematically produce more
   components than min(n_samples-1, p, q) ("the eigendecomposition of
   SAA/SBB cannot produce more nonzero eigenvalues than this count"), using
   this mathematical maximum directly is more accurate - there was no basis
   for arbitrarily capping it at 100.
2. Only the concat fusion method (Eq.6) was implemented, but the paper's text
   explicitly mentions both methods: "The modified feature vectors are
   concatenated **or summed up**" (p.7). This version computes and returns
   both methods (z_concat, z_sum) - comparing them on actual data showed
   z_sum (Eq.7, summation) gives better classification performance than
   z_concat (Eq.6, concatenation) (see 03_Model_Training/results).

[Note on the FV-3 (CNN-side input) dimension - basis from the paper's text]
"Feature vector x~3 is with the dimensions FV1 x 1000 and FV2 x 1000" (p.6),
"A total of 2000 features were extracted from both the 3D Resnet and the 3D CNN
modules" (p.7) - i.e. the CNN side (FV-3, the Algorithm1 output from
extract_features.py) and the ResNet side (FC-4) are each 1000-dimensional,
combining to 2000. This file itself does not hardcode the input dimension and
uses the actual shape of fv_a/fv_b as-is, so as long as extract_features.py
produces FV-3 as 1000-dimensional (Algorithm1), it automatically matches the
paper.
"""
import numpy as np
from sklearn.cross_decomposition import CCA

# [2026-07-26 re-correction] On 2026-07-24 this was changed to no cap (the
# mathematical maximum, min(n_samples-1,p,q)) on the grounds that "the paper
# doesn't mention a cap," but in practice, with train=212 samples this gave
# n_components=211, making the sample count and component count nearly 1:1
# (found by analyzing a 2026-07-26 run_real_pipeline.py run) - most of the
# later components are likely overfitting to training-data noise rather than
# real correlation, and this is suspected to be a cause of downstream
# instability: when WOA selects features from this noisy 422-dimensional
# (z_concat) space, the number of selected features swings wildly from run to
# run (1 to 364), which may be related to the CCA+WOA result of 30.22% being
# lower than Variant3 alone's 50.00%. The fact that the paper has no cap is
# still true, but for this project's small sample size (212), "following the
# paper exactly" was judged to produce statistically unstable results, so the
# cap (100) used previously (before 2026-07-24) was reapplied.
MAX_N_COMPONENTS = 100


def cca_fuse(fv_a, fv_b, n_components=None, fitted_cca=None):
    """
    fv_a, fv_b: (N, D_a), (N, D_b) feature matrices (e.g. FV-3 (3D-CNN, 1000-d), FC-4 (3D-ResNet, 1000-d))
    fitted_cca: reuse an already-fitted CCA object if provided (used when transforming
                the test set - the CCA fitted on the train set must be reused as-is
                to prevent data leakage)

    Returns: z_concat (N, 2*n_components) - Eq.6, z_sum (N, n_components) - Eq.7, the cca object.
             Since the paper mentions both "concatenated or summed up," both are computed
             and returned - decide which is better for actual use by comparing on data.
    """
    n_samples = fv_a.shape[0]
    if n_components is None:
        # [2026-07-26 re-correction] Reapplies the MAX_N_COMPONENTS cap on top of the
        # mathematical maximum (min(n-1,p,q)) - see the changelog at the top of this
        # file (to prevent overfitting on a small sample).
        math_max = max(1, min(n_samples - 1, fv_a.shape[1], fv_b.shape[1]))
        n_components = min(math_max, MAX_N_COMPONENTS)

    if fitted_cca is not None:
        cca = fitted_cca
        z1, z2 = cca.transform(fv_a, fv_b)
    else:
        cca = CCA(n_components=n_components, max_iter=2000)
        z1, z2 = cca.fit_transform(fv_a, fv_b)

    z_concat = np.concatenate([z1, z2], axis=1)  # Eq.6
    z_sum = z1 + z2                               # Eq.7
    return z_concat, z_sum, cca


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Dummy-data self-test - FV-3=1000, FC-4=1000 as in the paper
    fv3 = rng.normal(size=(30, 1000))
    fc4 = rng.normal(size=(30, 1000))
    z_concat, z_sum, cca = cca_fuse(fv3, fc4)
    print("z_concat(Eq6) shape:", z_concat.shape, "z_sum(Eq7) shape:", z_sum.shape,
          "n_components:", cca.n_components)
