# -*- coding: utf-8 -*-
"""
profile_variant3_layers.py - Per-layer forward-pass timing profiling for
CNN3D_Variant3 (Model-1, ablation_models.py).

Does not touch ablation_models.py's forward() logic itself; this script
directly calls each submodule one at a time, in the same order, with
torch.cuda.synchronize() before and after each layer so the measurement is
based on when the GPU computation actually finishes (without sync, CUDA's
async execution means the call itself returns immediately, giving
incorrect values).

What is measured:
1. Runs batches for one epoch's worth of real training data (Table3 Study2
   batch=32), accumulating/averaging per-layer forward time.
2. backward+optimizer.step() is not split per layer (accurate per-layer
   separation is difficult given autograd's behavior) and is measured as
   one lump sum per batch.
3. Since 1-2 above keep inserting sync calls, the measurement includes
   instrumentation overhead - a separate "clean" per-batch total time
   (forward+backward+step) without instrumentation is also measured over a
   few extra batches and reported as a comparison baseline.

[Note as of the 2026-07-23 run] At this point in time, the Variant1 k-fold
(GPU) job was running concurrently, sharing GPU resources - the
measurements below may be somewhat inflated compared to a "standalone run"
baseline (proceeded with this after confirming with the user).

Output: time.log (detailed log of all batches) + console summary table.
"""
import os
import sys
import time

import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
for _rel in ["02_Model_Definition", "03_Model_Training"]:
    _p = os.path.join(_ROOT, _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ablation_models import CNN3D_Variant3
from train_ablation import build_loaders

LOG_PATH = os.path.join(_THIS_DIR, "time.log")
N_TIMED_BATCHES = 7      # batch=32, train has 212 -> one epoch's worth (7 batches)
N_CLEAN_BATCHES = 5      # for comparing "clean" batch time with no instrumentation overhead


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(fn, *args, **kwargs):
    sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    sync()
    return out, time.perf_counter() - t0


def forward_with_layer_timing(model, x):
    """Directly calls, layer by layer, the exact same order/operations as CNN3D_Variant3.forward()."""
    timings = {}

    x, timings["conv1"] = timed_call(model.conv1, x)
    x, t_relu1 = timed_call(model.relu, x)
    x, timings["conv2"] = timed_call(model.conv2, x)
    x, t_relu2 = timed_call(model.relu, x)
    timings["relu(conv1,conv2)"] = t_relu1 + t_relu2
    x, timings["pool1"] = timed_call(model.pool1, x)
    x, timings["bn1"] = timed_call(model.bn1, x)

    x, timings["conv3"] = timed_call(model.conv3, x)
    x, t_relu3 = timed_call(model.relu, x)
    x, timings["conv4"] = timed_call(model.conv4, x)
    x, t_relu4 = timed_call(model.relu, x)
    x, timings["conv5"] = timed_call(model.conv5, x)
    x, t_relu5 = timed_call(model.relu, x)
    timings["relu(conv3,conv4,conv5)"] = t_relu3 + t_relu4 + t_relu5
    x, timings["pool2"] = timed_call(model.pool2, x)
    x, timings["bn2"] = timed_call(model.bn2, x)

    x, timings["conv6"] = timed_call(model.conv6, x)
    x, t_relu6 = timed_call(model.relu, x)
    x, timings["conv7"] = timed_call(model.conv7, x)
    x, t_relu7 = timed_call(model.relu, x)
    timings["relu(conv6,conv7)"] = t_relu6 + t_relu7
    x, timings["pool3"] = timed_call(model.pool3, x)
    x, timings["bn3"] = timed_call(model.bn3, x)

    x, timings["global_max_pool"] = timed_call(model.global_max_pool, x)
    x, timings["flatten"] = timed_call(model.flatten, x)

    fc1_feat, timings["fc1"] = timed_call(model.fc1, x)
    fc2_feat, timings["fc2"] = timed_call(model.fc2, x)

    sync()
    t0 = time.perf_counter()
    fv3 = torch.cat([fc1_feat, fc2_feat], dim=1)
    sync()
    timings["cat(fc1,fc2)"] = time.perf_counter() - t0

    logits, timings["classifier"] = timed_call(model.classifier, fv3)
    return logits, timings


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    csv_path = os.path.join(_ROOT, "01_Preprocessing", "data_0713_wsl_v2.csv")
    image_dir = os.path.join(_ROOT, "01_Preprocessing", "전처리_ref21order_v1")
    train_loader, val_loader, test_loader = build_loaders(csv_path, image_dir, batch_size=32, seed=42)

    model = CNN3D_Variant3(num_classes=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] CNN3D_Variant3(Model-1), param count={n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    model.train()

    log_lines = []
    log_lines.append(f"CNN3D_Variant3 per-layer timing profile - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_lines.append(f"Device={device}, batch_size=32, n_params={n_params:,}")
    log_lines.append(f"Note: running concurrently with the Variant1 k-fold job on the same GPU - may be inflated vs. a standalone run")
    log_lines.append("=" * 70)

    # ---- Warm-up (excluded from measurement) ----
    it = iter(train_loader)
    for _ in range(2):
        try:
            x, y, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y, _ = next(it)
        x, y = x.to(device), y.to(device)
        logits, _ = forward_with_layer_timing(model, x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print("[Warm-up done] 2 batches")

    # ---- Instrumented batches (per-layer forward + whole-batch backward/step) ----
    all_layer_timings = []
    total_forward_sum = 0.0
    total_backward_step_sum = 0.0
    it = iter(train_loader)
    for b in range(N_TIMED_BATCHES):
        try:
            x, y, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y, _ = next(it)
        x, y = x.to(device), y.to(device)

        logits, timings = forward_with_layer_timing(model, x)
        batch_forward_total = sum(timings.values())
        total_forward_sum += batch_forward_total

        sync()
        t0 = time.perf_counter()
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sync()
        backward_step_time = time.perf_counter() - t0
        total_backward_step_sum += backward_step_time

        all_layer_timings.append(timings)
        line = f"[Batch {b+1}/{N_TIMED_BATCHES}] forward_total={batch_forward_total*1000:.2f}ms backward+step={backward_step_time*1000:.2f}ms"
        print(line)
        log_lines.append(line)
        for lname, t in timings.items():
            sub = f"    {lname:<24s} {t*1000:8.3f} ms"
            log_lines.append(sub)

    # ---- Clean (no instrumentation overhead) batch time - comparison baseline ----
    clean_times = []
    it = iter(train_loader)
    for b in range(N_CLEAN_BATCHES):
        try:
            x, y, _ = next(it)
        except StopIteration:
            it = iter(train_loader)
            x, y, _ = next(it)
        x, y = x.to(device), y.to(device)
        sync()
        t0 = time.perf_counter()
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sync()
        clean_times.append(time.perf_counter() - t0)
    clean_mean = sum(clean_times) / len(clean_times)

    # ---- Aggregation ----
    layer_names = list(all_layer_timings[0].keys())
    layer_mean = {ln: sum(bt[ln] for bt in all_layer_timings) / len(all_layer_timings) for ln in layer_names}
    layer_total = {ln: sum(bt[ln] for bt in all_layer_timings) for ln in layer_names}
    forward_mean = total_forward_sum / N_TIMED_BATCHES
    backward_step_mean = total_backward_step_sum / N_TIMED_BATCHES
    instrumented_batch_mean = forward_mean + backward_step_mean

    n_train_samples = len(train_loader.dataset)
    epoch_estimate_instrumented = instrumented_batch_mean * len(train_loader)
    epoch_estimate_clean = clean_mean * len(train_loader)

    log_lines.append("=" * 70)
    log_lines.append("[Per-layer average forward time (average over %d instrumented batches)]" % N_TIMED_BATCHES)
    for ln in layer_names:
        pct = layer_mean[ln] / forward_mean * 100 if forward_mean > 0 else 0
        log_lines.append(f"  {ln:<24s} mean {layer_mean[ln]*1000:8.3f} ms  ({pct:5.1f}%)  total {layer_total[ln]*1000:9.3f} ms")
    log_lines.append("-" * 70)
    log_lines.append(f"forward total (mean/batch)        : {forward_mean*1000:9.3f} ms")
    log_lines.append(f"backward+step (mean/batch)        : {backward_step_mean*1000:9.3f} ms")
    log_lines.append(f"instrumented batch total (mean/batch): {instrumented_batch_mean*1000:9.3f} ms")
    log_lines.append(f"clean batch time (mean, no instrumentation): {clean_mean*1000:9.3f} ms  (mean of {N_CLEAN_BATCHES} batches)")
    log_lines.append(f"instrumentation overhead          : {(instrumented_batch_mean-clean_mean)*1000:9.3f} ms/batch ({(instrumented_batch_mean/clean_mean-1)*100:.1f}%)")
    log_lines.append("-" * 70)
    log_lines.append(f"Estimated time for 1 epoch ({len(train_loader)} batches, {n_train_samples} train samples):")
    log_lines.append(f"  - instrumented-based estimate: {epoch_estimate_instrumented:.2f}s")
    log_lines.append(f"  - clean-based estimate (more accurate): {epoch_estimate_clean:.2f}s")
    log_lines.append(f"Estimated total time for 30 epochs (clean-based): {epoch_estimate_clean*30/60:.1f} min ({epoch_estimate_clean*30/3600:.2f} hours)")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"\nDetailed log saved: {LOG_PATH}")

    # ---- Console summary table ----
    print("\n" + "=" * 70)
    print(f"[Summary] CNN3D_Variant3 per-layer forward time (mean over {N_TIMED_BATCHES} instrumented batches, batch_size=32)")
    print("=" * 70)
    print(f"{'Layer':<24s}{'Mean(ms)':>12s}{'Pct(%)':>10s}")
    for ln in layer_names:
        pct = layer_mean[ln] / forward_mean * 100 if forward_mean > 0 else 0
        print(f"{ln:<24s}{layer_mean[ln]*1000:12.3f}{pct:10.1f}")
    print("-" * 70)
    print(f"{'forward total':<24s}{forward_mean*1000:12.3f}")
    print(f"{'backward+step':<24s}{backward_step_mean*1000:12.3f}")
    print(f"{'clean batch total time':<24s}{clean_mean*1000:12.3f}")
    print(f"\nEstimated 1 epoch (clean-based): {epoch_estimate_clean:.2f}s  |  Estimated 30 epochs: {epoch_estimate_clean*30/60:.1f} min")


if __name__ == "__main__":
    main()
