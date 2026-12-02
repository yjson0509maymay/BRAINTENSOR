# -*- coding: utf-8 -*-
"""
app.py - BrainTensor service screen prototype (Streamlit).

Follows the layout of the 2 NeuroLens mockup screens (1. MRI analysis
dashboard, 2. XAI analysis report) with the same information structure, but
the probabilities/heatmap are computed directly from an actual trained model
in 03_Model_Training/checkpoints (not hardcoded).

[Important - must be understood before use]
This project is a paper-reproduction research prototype, and the checkpoints
trained so far have a test accuracy in the 30-52% range (close to, or only
somewhat above, the 3-class random baseline of 33%), far below the 82-90%
reported by the paper (see 03_Model_Training/results/). The screen below is a
research prototype demonstrating that "the XAI pipeline actually works," not
an "actual diagnostic tool" - do not remove this disclaimer text.

[How to run]
  1) (once, in a local GPU environment) Run 03_Model_Training/train_ablation.py
     to produce at least one checkpoints/*.pt file.
     e.g. python ../03_Model_Training/train_ablation.py --variant variant1
  2) pip install streamlit nibabel   (other packages are already in the project)
  3) streamlit run app.py
"""
import datetime
import os
import sys

import numpy as np
import streamlit as st

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import inference as inf

st.set_page_config(page_title="BrainTensor", layout="wide")

CLASS_COLORS = {"Control": "#3b82f6", "Prodromal": "#f59e0b", "PD": "#ef4444"}


# ---------------------------------------------------------------- visualization utils
def _jet_like(gray):
    """Approximates a blue->cyan->yellow->red colormap without matplotlib (0~1 input)."""
    gray = np.clip(gray, 0.0, 1.0)
    stops_t = np.array([0.0, 0.33, 0.66, 1.0])
    stops_c = np.array([
        [30, 60, 220],
        [0, 200, 200],
        [255, 220, 0],
        [220, 30, 30],
    ], dtype=np.float32)
    r = np.interp(gray, stops_t, stops_c[:, 0])
    g = np.interp(gray, stops_t, stops_c[:, 1])
    b = np.interp(gray, stops_t, stops_c[:, 2])
    return np.stack([r, g, b], axis=-1)


def _normalize01(a):
    a = a.astype(np.float32)
    lo, hi = a.min(), a.max()
    if hi > lo:
        return (a - lo) / (hi - lo)
    return np.zeros_like(a)


def _upscale(img, size):
    """Upscales a (h,w) or (h,w,3) array to size x size (channels unchanged)."""
    from scipy.ndimage import zoom
    h, w = img.shape[:2]
    factors = [size / h, size / w] + ([1] if img.ndim == 3 else [])
    return zoom(img, factors, order=1)


# Axis index -> display label. Since the volume is resampled to isotropic
# (56^3), the anatomical orientation hasn't been strictly verified - note that
# this is an approximate mapping just to show the same 3-way
# (Axial/Coronal/Sagittal) layout as the mockup.
AXIS_LABELS = {0: "Axial (approx.)", 1: "Coronal (approx.)", 2: "Sagittal (approx.)"}


def slice_overlay_rgb(volume, cam, axis, frac, size=260, cam_alpha_max=0.6):
    idx = int(np.clip(round(volume.shape[axis] * frac), 0, volume.shape[axis] - 1))
    base = np.take(volume, idx, axis=axis)
    heat = np.take(cam, idx, axis=axis)

    base_n = _normalize01(base)
    heat_n = np.clip(heat, 0.0, 1.0)

    base_rgb = np.stack([base_n] * 3, axis=-1) * 255.0
    heat_rgb = _jet_like(heat_n)

    alpha_map = (heat_n * cam_alpha_max)[..., None]
    composite = base_rgb * (1 - alpha_map) + heat_rgb * alpha_map
    composite = np.clip(composite, 0, 255).astype(np.uint8)

    composite = _upscale(composite, size).astype(np.uint8)
    base_only = _upscale(np.stack([base_n] * 3, axis=-1) * 255.0, size).astype(np.uint8)
    return base_only, composite, idx


def probability_bars(probs, highlight=True):
    for cls in ["Control", "Prodromal", "PD"]:
        p = probs[cls]
        color = CLASS_COLORS[cls]
        st.markdown(
            f"""
            <div style="margin-bottom:6px;">
              <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
                <span>{cls}</span><span><b>{p*100:.1f}%</b></span>
              </div>
              <div style="background:#e5e7eb;border-radius:4px;height:10px;overflow:hidden;">
                <div style="width:{max(p*100,1):.1f}%;background:{color};height:100%;"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------- sidebar
st.sidebar.title("BrainTensor")
st.sidebar.caption("PPMI T2 MRI-based Parkinson's disease XAI analysis prototype")

checkpoints = inf.list_checkpoints()
if not checkpoints:
    st.sidebar.error(
        "No checkpoints/*.pt found.\n\n"
        "Run 03_Model_Training/train_ablation.py in a local GPU environment "
        "first to generate a checkpoint."
    )
    st.stop()

ckpt_file = st.sidebar.selectbox("Model checkpoint", checkpoints)

try:
    samples = inf.load_sample_list()
except FileNotFoundError as e:
    st.sidebar.error(f"Could not find the data path: {e}")
    st.stop()

if not samples:
    st.sidebar.error("No samples with a preprocessed volume found. Check the 01_Preprocessing output path.")
    st.stop()

sample_options = {
    f"{s['sample_id']}  ({s['Group']}, {s['Sex']}/{s['Age']}y)": s for s in samples
}
sample_label = st.sidebar.selectbox("Select patient (sample)", list(sample_options.keys()))
selected_sample = sample_options[sample_label]

run_clicked = st.sidebar.button("Run analysis", type="primary", use_container_width=True)

page = st.sidebar.radio("Page", ["MRI Analysis Dashboard", "XAI Analysis Report"])

st.sidebar.markdown("---")
st.sidebar.caption(
    "⚠️ This is a research prototype. The current checkpoint's test accuracy "
    "falls well short of the paper's target (82-90%) and cannot be used as a "
    "basis for clinical diagnosis."
)

# ------------------------------------------------------------------- run inference
state_key = "bt_result"
if run_clicked or state_key not in st.session_state:
    with st.spinner("Loading model and computing Grad-CAM..."):
        model, ckpt_meta = inf.load_model(ckpt_file)
        volume = inf.load_volume(selected_sample["sample_id"])
        result = inf.predict_with_cam(model, volume)
        st.session_state[state_key] = {
            "result": result,
            "volume": volume,
            "ckpt_meta": ckpt_meta,
            "sample": selected_sample,
            "ckpt_file": ckpt_file,
        }

data = st.session_state[state_key]
result, volume = data["result"], data["volume"]
ckpt_meta, sample = data["ckpt_meta"], data["sample"]


# ============================================================== Screen 1: Dashboard
def render_dashboard():
    st.markdown("## MRI Analysis Dashboard")
    st.caption("Brain MRI 3D-MRI lesion visualization (M3d-CAM approximation · Grad-CAM based)")

    col_main, col_side = st.columns([2.2, 1])

    with col_main:
        axis = st.slider("Slice axis", 0, 2, 0, format="%d", help="0=Axial (approx.) / 1=Coronal (approx.) / 2=Sagittal (approx.)")
        frac = st.slider("Slice position", 0.0, 1.0, 0.5, step=0.02)
        base_img, overlay_img, idx = slice_overlay_rgb(volume, result["cam"], axis, frac)

        c1, c2 = st.columns(2)
        with c1:
            st.image(base_img, caption=f"Original MRI (T2) - {AXIS_LABELS[axis]} slice {idx}", use_container_width=True)
        with c2:
            st.image(overlay_img, caption="AI Analysis Result (Grad-CAM Heatmap)", use_container_width=True)

    with col_side:
        st.markdown("#### Patient Info")
        st.write(f"**ID**: {sample['sample_id']}")
        st.write(f"**Sex/Age**: {sample['Sex']} / {sample['Age']}y")
        st.write(f"**Scan Date**: {sample.get('Acq Date', '-')}")

        st.markdown("#### BrainTensor Reading Summary")
        probability_bars(result["probs"])

        st.markdown("#### Basis for Judgment")
        st.caption(
            f"Model: {ckpt_meta['variant']} ({data['ckpt_file']}) · "
            f"Checkpoint test accuracy: {ckpt_meta['test_accuracy']*100:.1f}%"
        )
        top_p = max(result["probs"].values())
        if top_p >= 0.7:
            st.warning(f"{result['pred_label']} probability was analyzed as high at {top_p*100:.1f}%. In-depth review by a relevant specialist is recommended.")
        else:
            st.info(f"Model prediction: {result['pred_label']} ({top_p*100:.1f}%) - the probability difference between classes is not large.")


# ============================================================ Screen 2: XAI Report
def render_report():
    st.markdown("## XAI Analysis Report")
    st.caption("This is an analysis result based on an AI model (3D-CNN Ablation Series), for reference only. Final reading and diagnosis require the clinical judgment of the attending specialist.")

    top = st.columns(2)
    with top[0]:
        st.markdown("##### Patient Info")
        st.write(f"Patient ID: {sample['sample_id']}")
        st.write(f"Exam Date: {sample.get('Acq Date', '-')}")
        st.write(f"Exam Type: {sample.get('Description', 'T2 MRI')}")
        st.write("Reading Status: **Auto-generated**")
    with top[1]:
        st.markdown("##### AI-Assisted Reading Summary (AI Model Info & Disclaimer)")
        st.write(
            f"This report is an analysis result from an AI model ({ckpt_meta['variant']}, "
            "Grad-CAM based), for reference only. Final reading and diagnosis "
            "require the clinical judgment of the attending specialist."
        )
        st.write(f"AI-assisted system: BrainTensor v0.1 (prototype)")

    st.markdown("---")
    st.markdown("##### XAI Visualization (Grad-CAM)")
    axis = 0
    base_img, overlay_img, idx = slice_overlay_rgb(volume, result["cam"], axis, 0.5)
    c1, c2 = st.columns(2)
    with c1:
        st.image(base_img, caption="Original MRI (T2)", use_container_width=True)
    with c2:
        st.image(overlay_img, caption="AI Analysis Result (Grad-CAM Heatmap)", use_container_width=True)

    st.markdown("---")
    st.markdown("##### AI Diagnosis Probability Summary")
    probability_bars(result["probs"])

    st.markdown("---")
    st.markdown("##### Key Reading Summary")
    st.write(
        f"- Predicted class: **{result['pred_label']}**, "
        f"probability {result['probs'][result['pred_label']]*100:.1f}%"
    )
    st.write(
        f"- Note: this checkpoint's held-out test accuracy is {ckpt_meta['test_accuracy']*100:.1f}%, "
        "which is limited performance compared to random guessing on this same "
        "dataset (3-class, ~33%). Do not use for clinical decisions."
    )

    st.caption(f"Generated at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")


if page == "MRI Analysis Dashboard":
    render_dashboard()
else:
    render_report()
