import os
import sys
import numpy as np
import torch

_ROOT = r"D:\new tensor"
sys.path.insert(0, os.path.join(_ROOT, "02_Model_Definition"))
sys.path.insert(0, os.path.join(_ROOT, "03_Model_Training"))

from ablation_models import CNN3D_Variant3
from final_resnet import ResNet3D
from train_ablation import build_loaders

# [2026-07-26 update] The previous checkpoint (20260721_225937) predates the
# 2026-07-24 architecture change, so its shape no longer matches the current
# CNN3D_Variant3 (37,077,123 params) and simply fails to load. Replaced with
# the latest checkpoint, retrained with a class-weighted loss +
# WeightedRandomSampler + val_acc-checkpoint-selection combination (same as
# teammate J) to fix class collapse
# (Test Acc=50.00%, Control/Prodromal/PD recall=65%/38%/43%, all 3 classes with recall>0%).
CNN_CKPT = os.path.join(_ROOT, "03_Model_Training", "checkpoints", "ablation_variant3_20260726_035445_acc50.0.pt")
RESNET_CKPT = os.path.join(_ROOT, "03_Model_Training", "checkpoints", "resnet3d_20260722_170643_acc54.3.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cnn():
    ckpt = torch.load(CNN_CKPT, map_location="cpu", weights_only=False)
    m = CNN3D_Variant3(num_classes=3).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt["hyperparams"]


def load_resnet():
    ckpt = torch.load(RESNET_CKPT, map_location="cpu", weights_only=False)
    m = ResNet3D(num_classes=3).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt["hyperparams"]


def algorithm1_feature_concatenation(x1, x2, w1=1.0, w2=1.0):
    """Literal implementation of the paper's Algorithm 1 (Feature Concatenation).
    x1, x2: (N, D) numpy arrays (pre-normalization). w1, w2: scalar weights (not
    specified in the paper - decided ourselves to use equal weight 1.0). Output
    x3: (N, D) - same length as x1 (not a concat, an elementwise selection).

    [2026-07-22 decisions made by this project]
    - Normalize: the paper only says "Normalize(x1 and x2)" without specifying
      the method - per-sample (row-wise) z-score standardization was adopted
      (mean 0, std 1), the most standard choice for making two differently
      scaled features comparable.
    - used_features (duplicate prevention): tracked by "value" exactly as in
      the paper's text. Because 0.0 is very common among ReLU-family
      features, every second-and-later 0.0 candidate falls through to
      fallback - judged to be a limitation of the paper's own pseudo-code,
      implemented as-is.
    - fallback_logic(): not defined in the paper (it's simply written as
      "fallback_logic()") - decided ourselves that when both candidates are
      already in used_features, the weights are ignored and the larger value
      is used (the simplest way to make sure the output is always defined).
    """
    n, d = x1.shape
    # Per-sample z-score normalization
    def znorm(a):
        mu = a.mean(axis=1, keepdims=True)
        sd = a.std(axis=1, keepdims=True) + 1e-8
        return (a - mu) / sd
    x1n, x2n = znorm(x1), znorm(x2)

    x3 = np.zeros_like(x1)
    for i in range(n):
        used = set()
        for j in range(d):
            wv1 = w1 * x1n[i, j]
            wv2 = w2 * x2n[i, j]
            v1, v2 = x1[i, j], x2[i, j]
            if wv1 > wv2 and v1 not in used:
                x3[i, j] = v1
                used.add(v1)
            elif wv2 >= wv1 and v2 not in used:
                x3[i, j] = v2
                used.add(v2)
            else:
                x3[i, j] = max(v1, v2)  # fallback: our own decision
                used.add(x3[i, j])
    return x3


def extract_single(cnn, resnet, volume, device=None):
    """[2026-07-28 added] Runs the same logic as extract_all() (including
    Algorithm1), but for a single new patient's single 56^3 volume rather than
    a DataLoader batch. Meant to be reused by PACScan's real-time inference
    (the CCA/WOA ensemble preparation stage) - the logic is kept in this one
    place rather than duplicated on the PACScan side (04_Feature_Engineering
    is kept as the single source to avoid the "same logic duplicated in two
    places" problem this project has repeatedly run into).

    volume: (56,56,56) numpy array (a preprocessed T2 volume). Returns:
    fv3(1000,), fv4(1000,) - the same computation as extract_all()'s
    fv3_all[i]/fv4_all[i], but a different batch size/device (e.g. batch 32
    vs. a single sample, GPU vs. CPU) changes the order of conv/batchnorm
    operations and introduces floating-point error (verified to be a maximum
    absolute error of around 0.002, i.e. 0.1-0.3% relative to the average
    feature magnitude (fv3~1.7, fv4~0.44) - since BatchNorm in eval() mode
    uses running statistics rather than batch statistics, this level is
    normal floating-point noise, not a logic bug; verified 2026-07-28).
    """
    dev = device or globals()["device"]
    x = torch.tensor(volume, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(dev)
    with torch.no_grad():
        _, cnn_feats = cnn(x, return_features=True)
        _, resnet_feats = resnet(x, return_features=True)
    fc1 = cnn_feats["fc1"].cpu().numpy()
    fc2 = cnn_feats["fc2"].cpu().numpy()
    fv4 = resnet_feats["fc4"].cpu().numpy()[0]
    fv3 = algorithm1_feature_concatenation(fc1, fc2)[0]
    return fv3, fv4


def extract_all(cnn, resnet, loader):
    """[2026-07-24 cleanup] Both CNN and ResNet now call their own model
    class's forward(x, return_features=True) directly - previously, CNN had
    its forward pass entirely reimplemented in a separate function (the model
    had no return_features option), while ResNet didn't use the
    functionality already in the model and was also separately
    reimplemented, leaving the two on different paths. Added
    return_features to ablation_models.CNN3D_Variant3 (see
    02_Model_Definition), so both models now extract features the same way
    (via the model's own forward) - duplication removed."""
    fc1_list, fc2_list, fv4_list, y_list, sid_list = [], [], [], [], []
    with torch.no_grad():
        for x, y, sid in loader:
            x = x.to(device)
            _, cnn_feats = cnn(x, return_features=True)
            _, resnet_feats = resnet(x, return_features=True)
            fc1_list.append(cnn_feats["fc1"].cpu().numpy())
            fc2_list.append(cnn_feats["fc2"].cpu().numpy())
            fv4_list.append(resnet_feats["fc4"].cpu().numpy())
            y_list.append(y.numpy())
            sid_list.extend(sid)
    fc1_all = np.concatenate(fc1_list)
    fc2_all = np.concatenate(fc2_list)
    fv3_all = algorithm1_feature_concatenation(fc1_all, fc2_all)
    return fv3_all, np.concatenate(fv4_list), np.concatenate(y_list), sid_list


if __name__ == "__main__":
    cnn, cnn_hp = load_cnn()
    resnet, resnet_hp = load_resnet()
    print("CNN(Variant3) seed:", cnn_hp["seed"], "batch:", cnn_hp["batch_size"])
    print("ResNet seed:", resnet_hp["seed"], "batch:", resnet_hp["batch_size"])

    csv_path = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
    image_dir = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")
    # Both checkpoints use seed42, so the same split is used - batch_size is unified to an arbitrary 32 since this is just for feature extraction
    train_loader, val_loader, test_loader = build_loaders(csv_path, image_dir, 32, 42)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        fv3, fv4, y, sid = extract_all(cnn, resnet, loader)
        print(split_name, "FV-3(CNN):", fv3.shape, "FV-4(ResNet):", fv4.shape, "y:", y.shape)
        np.savez(os.path.join(out_dir, f"features_{split_name}.npz"), fv3=fv3, fv4=fv4, y=y, sid=np.array(sid))
    print("done")
