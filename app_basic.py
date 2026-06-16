"""Streamlit web demo for high-level segmentation comparison.

Run from the workspace parent with:
    streamlit run project/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.classical_mrf.inference import fit_mrf, run_mrf_on_image  # noqa: E402
from project.config import CONFIG  # noqa: E402
from project.crf_rnn.model import CRFRNN  # noqa: E402
from project.data.dataset import image_mask_paths  # noqa: E402
from project.metrics.metrics import confusion_matrix, scores_from_confusion  # noqa: E402
from project.unet.model import UNet  # noqa: E402
from project.utils import get_device  # noqa: E402
from project.visualizations.plots import make_label_overlay  # noqa: E402


@st.cache_resource
def load_mrf():
    return fit_mrf()


@st.cache_resource
def load_unet():
    device = get_device()
    model = UNet().to(device)
    checkpoint = CONFIG.checkpoints_dir / "unet_best.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device)["model_state"])
    model.eval()
    return model, device


@st.cache_resource
def load_crf_rnn():
    device = get_device()
    model = CRFRNN().to(device)
    checkpoint = CONFIG.checkpoints_dir / "crf_rnn_best.pt"
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=device)["model_state"])
    model.eval()
    return model, device


def neural_predict(model: torch.nn.Module, device: torch.device, image: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
    return torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def main() -> None:
    st.set_page_config(page_title="MRF vs CRF-RNN vs U-Net", layout="wide")
    st.title("Comparative Analysis of Classical MRF vs Deep Learning Hybrid Methods")
    st.write(
        "This demo compares interpretability-oriented MRF inference, a CRF-RNN hybrid, "
        "and a U-Net neural baseline on the same VOC 2012 processed test image."
    )

    pairs = image_mask_paths("test")
    index = st.sidebar.slider("Test image index", 0, max(len(pairs) - 1, 0), 0)
    run_models = st.sidebar.button("Run Segmentation")

    image_path, mask_path = pairs[index]
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path), dtype=np.int64)

    st.subheader("Input")
    col1, col2 = st.columns(2)
    col1.image(image, caption="Original Image", use_container_width=True)
    col2.image(make_label_overlay(mask), caption="Ground Truth", use_container_width=True)

    if run_models:
        with st.spinner("Running MRF, CRF-RNN, and U-Net..."):
            mrf_result = run_mrf_on_image(load_mrf(), image)
            mrf_pred = np.array(
                Image.fromarray(mrf_result.prediction).resize(
                    (CONFIG.image_size, CONFIG.image_size), resample=Image.Resampling.NEAREST
                )
            )
            crf_model, crf_device = load_crf_rnn()
            unet_model, unet_device = load_unet()
            crf_pred = neural_predict(crf_model, crf_device, image)
            unet_pred = neural_predict(unet_model, unet_device, image)

        st.subheader("Segmentation Outputs")
        cols = st.columns(3)
        outputs = {"MRF": mrf_pred, "CRF-RNN": crf_pred, "U-Net": unet_pred}
        for col, (name, pred) in zip(cols, outputs.items()):
            col.image(make_label_overlay(pred), caption=name, use_container_width=True)

        st.subheader("Image-Level Metrics")
        rows = []
        for name, pred in outputs.items():
            scores = scores_from_confusion(confusion_matrix(pred, mask)).as_dict()
            rows.append(
                {
                    "Method": name,
                    "Pixel Accuracy": scores["pixel_accuracy"],
                    "mIoU": scores["mean_iou"],
                    "F1": scores["mean_f1"],
                }
            )
        st.dataframe(rows, use_container_width=True)


if __name__ == "__main__":
    main()

