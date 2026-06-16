"""Interactive Streamlit demo: Classical MRF vs CRF-RNN vs U-Net.

Run from the workspace parent with:
    streamlit run project/app.py

Four tabs:
    1. Live Demo            - segment a test image or your own upload, with
                              interactive MRF / CRF-RNN inference controls.
    2. Theory & Inference   - belief-propagation convergence, MRF belief maps,
                              CRF-RNN mean-field refinement, pgmpy factor/BP demo.
    3. Results Dashboard    - saved comparison tables, charts, confusion matrices.
    4. Methodology          - the probabilistic graphical-model theory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.classical_mrf.inference import fit_mrf, run_mrf_on_image  # noqa: E402
from project.config import CONFIG, VOC_CLASSES  # noqa: E402
from project.crf_rnn.model import CRFRNN  # noqa: E402
from project.data.dataset import image_mask_paths  # noqa: E402
from project.metrics.metrics import confusion_matrix, scores_from_confusion  # noqa: E402
from project.unet.model import UNet  # noqa: E402
from project.utils import get_device  # noqa: E402
from project.visualizations.plots import legend_entries, make_label_overlay  # noqa: E402

RESULTS = CONFIG.results_dir
FIGURES = CONFIG.figures_dir


# --------------------------------------------------------------------------- #
# Cached model loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Fitting classical MRF prototypes...")
def load_mrf():
    return fit_mrf()


@st.cache_resource(show_spinner="Loading U-Net...")
def load_unet():
    device = get_device()
    model = UNet().to(device)
    ckpt = CONFIG.checkpoints_dir / "unet_best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    model.eval()
    return model, device


@st.cache_resource(show_spinner="Loading CRF-RNN...")
def load_crf_rnn():
    device = get_device()
    model = CRFRNN().to(device)
    ckpt = CONFIG.checkpoints_dir / "crf_rnn_best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    model.eval()
    return model, device


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def overlay(image: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """Blend a VOC-colored label mask over the RGB image."""
    color = make_label_overlay(mask).astype(np.float32)
    base = image.astype(np.float32)
    return np.clip((1.0 - alpha) * base + alpha * color, 0, 255).astype(np.uint8)


def legend_html(mask: np.ndarray) -> str:
    ids = sorted(int(c) for c in np.unique(mask) if c != CONFIG.ignore_index)
    chips = []
    for name, hexcolor in legend_entries(ids):
        chips.append(
            f"<span style='display:inline-block;margin:2px 8px 2px 0;'>"
            f"<span style='display:inline-block;width:14px;height:14px;background:{hexcolor};"
            f"border:1px solid #888;vertical-align:middle;margin-right:4px;'></span>"
            f"<span style='vertical-align:middle;font-size:0.85em'>{name}</span></span>"
        )
    return "".join(chips)


def neural_predict(model, device, image: np.ndarray, return_updates: bool = False):
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        if return_updates:
            refined, unary, updates = model(tensor, return_updates=True)
            pred = torch.argmax(refined, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            unary_pred = torch.argmax(unary, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            update_preds = [torch.argmax(u, dim=1).squeeze(0).cpu().numpy().astype(np.uint8) for u in updates]
            return pred, unary_pred, update_preds
        logits = model(tensor)
    return torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)


def metrics_row(name: str, pred: np.ndarray, mask: np.ndarray) -> dict:
    s = scores_from_confusion(confusion_matrix(pred, mask)).as_dict()
    return {
        "Method": name,
        "Pixel Acc": round(s["pixel_accuracy"], 3),
        "mIoU": round(s["mean_iou"], 3),
        "F1": round(s["mean_f1"], 3),
    }


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="MRF vs CRF-RNN vs U-Net", layout="wide")
st.title("🧩 Comparative Analysis: Classical MRF vs Deep Learning Hybrids")
st.caption(
    "Probabilistic Graphical Models project — interpretable MRF inference, a CRF-RNN hybrid, "
    "and a U-Net baseline on PASCAL VOC 2012."
)

tab_demo, tab_theory, tab_results, tab_method = st.tabs(
    ["🖼️ Live Demo", "🔬 Theory & Inference", "📊 Results Dashboard", "📚 Methodology"]
)

# =========================================================================== #
# TAB 1 — LIVE DEMO
# =========================================================================== #
with tab_demo:
    st.sidebar.header("⚙️ Controls")
    source = st.sidebar.radio("Image source", ["Test set", "Upload your own"])

    image = None
    mask = None
    if source == "Test set":
        pairs = image_mask_paths("test")
        idx = st.sidebar.slider("Test image index", 0, max(len(pairs) - 1, 0), 0)
        image = np.array(Image.open(pairs[idx][0]).convert("RGB"))
        mask = np.array(Image.open(pairs[idx][1]), dtype=np.int64)
    else:
        up = st.sidebar.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        if up is not None:
            img = Image.open(up).convert("RGB").resize((CONFIG.image_size, CONFIG.image_size))
            image = np.array(img)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Classical MRF (graphical model)")
    mrf_lambda = st.sidebar.slider("Smoothness λ (Potts)", 0.0, 8.0, 1.5, 0.5)
    mrf_iters = st.sidebar.slider("BP iterations", 1, 15, 8, 1)
    mrf_nb = st.sidebar.radio("Neighborhood", [4, 8], horizontal=True)
    mrf_size = st.sidebar.select_slider("MRF inference grid", [32, 48, 64, 96], value=64)

    st.sidebar.subheader("CRF-RNN (hybrid)")
    crf_iters = st.sidebar.slider("Mean-field iterations", 1, 10, 5, 1)

    st.sidebar.markdown("---")
    alpha = st.sidebar.slider("Overlay opacity", 0.0, 1.0, 0.55, 0.05)
    run = st.sidebar.button("▶️ Run segmentation", type="primary", width="stretch")

    if image is None:
        st.info("Pick a test image or upload one from the sidebar, then click **Run segmentation**.")
    else:
        c1, c2 = st.columns(2)
        c1.image(image, caption="Input image", width="stretch")
        if mask is not None:
            c2.image(make_label_overlay(mask), caption="Ground truth", width="stretch")
            st.markdown("**Legend (ground truth):** " + legend_html(mask), unsafe_allow_html=True)

        if run:
            with st.spinner("Running MRF, CRF-RNN, and U-Net..."):
                seg = load_mrf()
                seg.smoothness_lambda = mrf_lambda
                seg.neighborhood = mrf_nb
                mrf_res = run_mrf_on_image(seg, image, inference_size=mrf_size, bp_iterations=mrf_iters)
                mrf_pred = np.array(
                    Image.fromarray(mrf_res.prediction).resize(
                        (CONFIG.image_size, CONFIG.image_size), resample=Image.Resampling.NEAREST
                    )
                )
                crf_model, crf_dev = load_crf_rnn()
                crf_model.crf.iterations = crf_iters
                unet_model, unet_dev = load_unet()
                crf_pred, crf_unary, crf_updates = neural_predict(crf_model, crf_dev, image, return_updates=True)
                unet_pred = neural_predict(unet_model, unet_dev, image)

            st.session_state["demo"] = {
                "image": image, "mask": mask,
                "mrf_pred": mrf_pred, "crf_pred": crf_pred, "unet_pred": unet_pred,
                "residuals": mrf_res.residuals, "beliefs": mrf_res.beliefs,
                "crf_unary": crf_unary, "crf_updates": crf_updates,
            }

        data = st.session_state.get("demo")
        if data is not None and np.array_equal(data["image"], image):
            st.subheader("Segmentation outputs")
            cols = st.columns(3)
            outputs = {"Classical MRF": data["mrf_pred"], "CRF-RNN": data["crf_pred"], "U-Net": data["unet_pred"]}
            for col, (name, pred) in zip(cols, outputs.items()):
                col.image(overlay(image, pred, alpha), caption=name, width="stretch")
                col.markdown(legend_html(pred), unsafe_allow_html=True)

            if data["mask"] is not None:
                st.subheader("Image-level metrics")
                rows = [metrics_row(n, p, data["mask"]) for n, p in outputs.items()]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        elif not run:
            st.caption("Adjust the controls and click **Run segmentation**.")

# =========================================================================== #
# TAB 2 — THEORY & INFERENCE
# =========================================================================== #
with tab_theory:
    data = st.session_state.get("demo")
    if data is None:
        st.info("Run a segmentation in the **Live Demo** tab first to populate live inference visualizations.")
    else:
        st.subheader("Classical MRF — loopy belief propagation")
        cc = st.columns([1, 1])
        # BP convergence curve
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(range(1, len(data["residuals"]) + 1), data["residuals"], marker="o")
        ax.set_xlabel("BP iteration"); ax.set_ylabel("Max message change")
        ax.set_title("Message-passing convergence")
        cc[0].pyplot(fig)
        # Belief maps for a few classes present in the MRF prediction
        beliefs = data["beliefs"]
        present = [c for c in np.unique(data["mrf_pred"]) if c < beliefs.shape[-1]][:4]
        if len(present):
            fig2, axes = plt.subplots(1, len(present), figsize=(3 * len(present), 3))
            axes = np.atleast_1d(axes)
            for a, c in zip(axes, present):
                a.imshow(-beliefs[..., int(c)], cmap="magma"); a.set_title(VOC_CLASSES[int(c)]); a.axis("off")
            cc[1].pyplot(fig2)
        st.caption("Lower energy (brighter) = higher belief that a pixel takes that class.")

        st.markdown("---")
        st.subheader("CRF-RNN — mean-field refinement sequence")
        panels = [("Unary (CNN)", data["crf_unary"])] + [
            (f"MF iter {i+1}", u) for i, u in enumerate(data["crf_updates"])
        ]
        pcols = st.columns(len(panels))
        for col, (title, pred) in zip(pcols, panels):
            col.image(make_label_overlay(pred), caption=title, width="stretch")
        st.caption("Each mean-field iteration is an unrolled, differentiable CRF update over the CNN unaries.")

    st.markdown("---")
    st.subheader("pgmpy — factor operations & belief propagation (course Lab 2–3)")
    pj = RESULTS / "pgmpy_demo.json"
    if pj.exists():
        d = json.loads(pj.read_text())
        fo = d.get("factor_operations", {})
        st.write(
            f"Factor product over edge **{fo.get('edge')}** → marginalize → normalize → "
            f"argmax = **{fo.get('belief_a_argmax_class_name')}**."
        )
        cpa, cpb = st.columns(2)
        bp = d.get("pgmpy_belief_propagation", {})
        cpa.write("**pgmpy BeliefPropagation MAP**")
        if "map_grid" in bp:
            cpa.write(np.array(bp["map_grid"]))
        cpb.write("**Project loopy BP MAP**")
        cpb.write(np.array(d.get("project_loopy_bp", {}).get("map_grid", [])))
        st.success(f"pgmpy MAP agrees with the project's own loopy BP: **{d.get('pgmpy_vs_project_bp_agree')}**")
    else:
        st.caption("Run `python -m project.classical_mrf.pgmpy_demo` to generate this.")

# =========================================================================== #
# TAB 3 — RESULTS DASHBOARD
# =========================================================================== #
with tab_results:
    st.subheader("Quantitative comparison (test split)")

    def show_csv(path: Path, title: str):
        if path.exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)

    show_csv(RESULTS / "table1_accuracy.csv", "Accuracy")
    show_csv(RESULTS / "table2_efficiency.csv", "Computational efficiency")
    show_csv(RESULTS / "table3_interpretability.csv", "Interpretability")

    acc = RESULTS / "table1_accuracy.csv"
    if acc.exists():
        df = pd.read_csv(acc).set_index("method")
        st.bar_chart(df[["pixel_accuracy", "mean_iou", "mean_f1"]])

    stats = RESULTS / "test_statistical_analysis.json"
    if stats.exists():
        with st.expander("Statistical analysis (per-image mIoU, 95% CI, paired Wilcoxon tests)"):
            st.json(json.loads(stats.read_text()))

    st.markdown("---")
    st.subheader("Figures")
    figs = {
        "IoU comparison": FIGURES / "iou_comparison.png",
        "Accuracy comparison": FIGURES / "accuracy_comparison.png",
        "Runtime comparison": FIGURES / "runtime_comparison.png",
        "MRF grid graph": FIGURES / "mrf_graph_structure.png",
        "MRF BP convergence": FIGURES / "mrf_message_residuals.png",
        "CRF-RNN mean-field updates": FIGURES / "crf_rnn_mean_field_updates.png",
    }
    fcols = st.columns(3)
    for i, (title, p) in enumerate(figs.items()):
        if p.exists():
            fcols[i % 3].image(str(p), caption=title, width="stretch")

    st.markdown("---")
    st.subheader("Example gallery")
    gallery = FIGURES / "segmentation_examples" / "test"
    if gallery.exists():
        gfiles = sorted(gallery.glob("*.png"))
        if gfiles:
            gidx = st.slider("Gallery example", 0, len(gfiles) - 1, 0)
            st.image(str(gfiles[gidx]), width="stretch")

# =========================================================================== #
# TAB 4 — METHODOLOGY
# =========================================================================== #
with tab_method:
    st.subheader("Research claim")
    st.write(
        "Deep learning usually improves segmentation accuracy, but classical MRFs remain "
        "valuable for interpretability, limited data, and explicit spatial reasoning. "
        "CRF-RNN sits in between: graphical-model refinement on learned CNN features."
    )
    st.markdown("### 1. Classical MRF")
    st.latex(r"E(y\mid x) = \sum_i \phi_i(y_i) + \sum_{(i,j)} \psi_{ij}(y_i, y_j), \qquad "
             r"P(y\mid x) = \tfrac{1}{Z(x)} e^{-E(y\mid x)}")
    st.latex(r"\psi_{ij}(y_i,y_j) = \lambda\,[\,y_i \neq y_j\,] \quad\text{(Potts)}, \qquad "
             r"\phi_i(y_i) = \tfrac{1}{2}\|z_i-\mu_{y_i}\|^2_{\Sigma^{-1}} - \log p(y_i)")
    st.latex(r"m_{i\to j}(y_j) = \min_{y_i}\Big[\phi_i(y_i) + \psi_{ij}(y_i,y_j) "
             r"+ \sum_{k\in N(i)\setminus j} m_{k\to i}(y_i)\Big]")
    st.markdown("### 2. CRF-RNN hybrid")
    st.write("ResNet18 → unary logits → unrolled mean-field CRF updates (a recurrent, differentiable layer).")
    st.latex(r"Q_i(y) \propto \exp\Big(-\phi_i(y) - \sum_{j\neq i} \mu(y,y') \, k(f_i,f_j)\,Q_j(y')\Big)")
    st.markdown("### 3. U-Net baseline")
    st.write("Encoder–decoder with skip connections, trained with pixel-wise cross entropy.")
    st.latex(r"\mathcal{L} = -\sum_i \log p_\theta(y_i \mid x)")
    st.markdown("### Dataset")
    st.write(f"PASCAL VOC 2012 subset: {CONFIG.train_count} train / {CONFIG.val_count} val / "
             f"{CONFIG.test_count} test, {CONFIG.image_size}×{CONFIG.image_size}, {CONFIG.num_classes} classes.")
