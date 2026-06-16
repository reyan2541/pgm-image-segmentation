"""Generate an elegant monochrome (grey) PowerPoint for the PGM project.

Run:
    ./.venv/Scripts/python.exe PGM/reports/make_ppt.py

Phase A builds greyscale assets (charts, confusion matrices, equation images,
grey MRF graph, BP convergence) from the real result files. Phase B assembles a
~15-slide deck with python-pptx using a grey palette and a single slate accent.
Only content imagery (samples / GT / predictions / gallery) keeps its color.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project.config import CONFIG, VOC_CLASSES  # noqa: E402

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
GREY_DARK = "#2B2B2B"
GREY_MED = "#5A5A5A"
GREY_MUT = "#9E9E9E"
GREY_LIGHT = "#E9E9E9"
GREY_ROW = "#F2F2F2"
SLATE = "#33505F"
WHITE = "#FFFFFF"

RESULTS = CONFIG.results_dir
FIGURES = CONFIG.figures_dir
ASSETS = CONFIG.root / "reports" / "ppt_assets"
ASSETS.mkdir(parents=True, exist_ok=True)
DECK = CONFIG.root / "reports" / "PGM_Presentation.pptx"

METHODS = ["Classical MRF", "U-Net", "CRF-RNN"]  # weak -> strong narrative order
GREY_BARS = ["#444444", "#7d7d7d", "#b4b4b4"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": GREY_DARK,
    "axes.edgecolor": GREY_MED,
    "axes.labelcolor": GREY_DARK,
    "axes.titlecolor": GREY_DARK,
    "xtick.color": GREY_MED,
    "ytick.color": GREY_MED,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": True,
    "grid.color": GREY_LIGHT,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# --------------------------------------------------------------------------- #
# Phase A — assets
# --------------------------------------------------------------------------- #
def asset_accuracy_chart() -> Path:
    acc = pd.read_csv(RESULTS / "table1_accuracy.csv").set_index("method")
    stats = _load_json("test_statistical_analysis.json")["summaries"]
    pix = [acc.loc[m, "pixel_accuracy"] for m in METHODS]
    miou = [stats[m]["mean_miou"] for m in METHODS]
    f1 = [acc.loc[m, "mean_f1"] for m in METHODS]

    x = np.arange(len(METHODS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    b1 = ax.bar(x - w, pix, w, label="Pixel accuracy", color=GREY_BARS[0])
    b2 = ax.bar(x, miou, w, label="mIoU (per-image)", color=GREY_BARS[1])
    b3 = ax.bar(x + w, f1, w, label="F1", color=GREY_BARS[2])
    for bars in (b1, b2, b3):
        ax.bar_label(bars, fmt="%.2f", padding=2, color=GREY_MED, fontsize=8)
    ax.set_xticks(x, METHODS)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    path = ASSETS / "chart_accuracy.png"
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path


def asset_perimage_miou() -> Path:
    stats = _load_json("test_statistical_analysis.json")["summaries"]
    means = [stats[m]["mean_miou"] for m in METHODS]
    err = [[stats[m]["mean_miou"] - stats[m]["ci95_low"] for m in METHODS],
           [stats[m]["ci95_high"] - stats[m]["mean_miou"] for m in METHODS]]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(METHODS, means, color=GREY_BARS, width=0.55,
           yerr=err, capsize=6, ecolor=SLATE, error_kw={"elinewidth": 1.6})
    for i, m in enumerate(means):
        ax.text(i, m + 0.012, f"{m:.3f}", ha="center", color=GREY_DARK, fontsize=10)
    ax.set_ylabel("Per-image mIoU (mean ± 95% CI)")
    ax.set_ylim(0, max(means) * 1.35)
    path = ASSETS / "chart_perimage_miou.png"
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path


def asset_efficiency_chart() -> Path:
    metr = {m: _load_json(f"{f}_test_metrics.json")
            for m, f in zip(METHODS, ["mrf", "unet", "crf_rnn"])}
    inf = [metr[m].get("inference_time_seconds", 0.0) for m in METHODS]
    params = [metr[m].get("num_parameters", 0) / 1e6 for m in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    axes[0].bar(METHODS, inf, color=GREY_BARS, width=0.55)
    axes[0].set_title("Inference time (50 images)"); axes[0].set_ylabel("seconds")
    for i, v in enumerate(inf):
        axes[0].text(i, v, f"{v:.0f}s", ha="center", va="bottom", color=GREY_DARK, fontsize=9)
    axes[1].bar(METHODS, params, color=GREY_BARS, width=0.55)
    axes[1].set_title("Trainable parameters"); axes[1].set_ylabel("millions")
    for i, v in enumerate(params):
        axes[1].text(i, v, f"{v:.1f}M", ha="center", va="bottom", color=GREY_DARK, fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=12)
    path = ASSETS / "chart_efficiency.png"
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path


def asset_confusion(method_file: str, title: str, out: str) -> Path:
    cm = np.load(RESULTS / f"{method_file}_test_confusion.npy").astype(np.float64)
    row = cm.sum(axis=1, keepdims=True)
    norm = cm / np.clip(row, 1, None)  # recall-normalized for readability
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(VOC_CLASSES)), VOC_CLASSES, rotation=90, fontsize=6)
    ax.set_yticks(range(len(VOC_CLASSES)), VOC_CLASSES, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title(title)
    ax.grid(False)
    cb = fig.colorbar(im, fraction=0.046, pad=0.04); cb.outline.set_edgecolor(GREY_MED)
    path = ASSETS / out
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path


def asset_mrf_graph() -> Path:
    import networkx as nx
    g = nx.grid_2d_graph(5, 5)
    pos = {(r, c): (c, -r) for r, c in g.nodes}
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    nx.draw(g, pos, ax=ax, node_size=420, node_color=GREY_LIGHT,
            edgecolors=GREY_DARK, linewidths=1.2, edge_color=GREY_MUT, width=1.4)
    ax.set_title("4-neighbour MRF grid (pixels as nodes)")
    path = ASSETS / "mrf_graph_grey.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
    return path


def asset_bp_residuals() -> Path:
    from project.classical_mrf.inference import fit_mrf, run_mrf_on_image, _read_rgb
    from project.data.dataset import image_mask_paths
    seg = fit_mrf()
    img = _read_rgb(image_mask_paths("test")[0][0])
    res = run_mrf_on_image(seg, img, inference_size=64, bp_iterations=10)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(range(1, len(res.residuals) + 1), res.residuals, marker="o",
            color=GREY_DARK, markerfacecolor=SLATE, markeredgecolor=SLATE, linewidth=1.8)
    ax.set_xlabel("Belief-propagation iteration"); ax.set_ylabel("Max message change")
    ax.set_title("Loopy BP message-passing convergence")
    path = ASSETS / "bp_residuals_grey.png"
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return path


def asset_equations() -> dict[str, Path]:
    eqs = {
        "eq_energy": r"$E(y\mid x)=\sum_i \phi_i(y_i)+\sum_{(i,j)}\psi_{ij}(y_i,y_j)"
                     r"\qquad P(y\mid x)=\frac{1}{Z(x)}\,e^{-E(y\mid x)}$",
        "eq_potts": r"$\psi_{ij}(y_i,y_j)=\lambda\,[\,y_i\neq y_j\,]"
                    r"\qquad \phi_i(y_i)=\frac{1}{2}\,(z_i-\mu_{y_i})^{T}\Sigma^{-1}(z_i-\mu_{y_i})-\log p(y_i)$",
        "eq_bp": r"$m_{i\to j}(y_j)=\min_{y_i}\left[\phi_i(y_i)+\psi_{ij}(y_i,y_j)"
                 r"+\sum_{k\in N(i)\setminus j} m_{k\to i}(y_i)\right]$",
        "eq_meanfield": r"$Q_i(y)\propto \exp\left(-\phi_i(y)-\sum_{j\neq i}\mu(y,y')\,k(f_i,f_j)\,Q_j(y')\right)$",
        "eq_loss": r"$\mathcal{L}=-\sum_i \log p_\theta(y_i\mid x)$",
    }
    out: dict[str, Path] = {}
    for name, tex in eqs.items():
        fig = plt.figure(figsize=(9.5, 1.0))
        fig.text(0.01, 0.5, tex, fontsize=20, color=GREY_DARK, va="center", ha="left")
        p = ASSETS / f"{name}.png"
        fig.savefig(p, dpi=220, transparent=True, bbox_inches="tight"); plt.close(fig)
        out[name] = p
    return out


def pick_comparison_rows(n: int = 3) -> list[Path]:
    from project.data.dataset import image_mask_paths
    gallery = FIGURES / "segmentation_examples" / "test"
    pairs = image_mask_paths("test")
    fracs = []
    for i, (_, mask_path) in enumerate(pairs):
        m = np.array(Image.open(mask_path))
        obj = np.mean((m > 0) & (m != CONFIG.ignore_index))
        fracs.append((obj, i))
    fracs.sort(reverse=True)
    chosen = []
    for _, i in fracs:
        f = gallery / f"{i:04d}.png"
        if f.exists():
            chosen.append(f)
        if len(chosen) >= n:
            break
    return chosen


def build_assets() -> dict:
    print("Building greyscale assets...")
    a = {
        "accuracy": asset_accuracy_chart(),
        "perimage": asset_perimage_miou(),
        "efficiency": asset_efficiency_chart(),
        "cm_mrf": asset_confusion("mrf", "Classical MRF — confusion (recall)", "cm_mrf.png"),
        "cm_unet": asset_confusion("unet", "U-Net — confusion (recall)", "cm_unet.png"),
        "cm_crf": asset_confusion("crf_rnn", "CRF-RNN — confusion (recall)", "cm_crf.png"),
        "mrf_graph": asset_mrf_graph(),
        "bp_residuals": asset_bp_residuals(),
        "mean_field": FIGURES / "crf_rnn_mean_field_updates.png",
        "rows": pick_comparison_rows(3),
    }
    a.update(asset_equations())
    print("Assets ready in", ASSETS)
    return a


# --------------------------------------------------------------------------- #
# Phase B — deck
# --------------------------------------------------------------------------- #
from pptx import Presentation  # noqa: E402
from pptx.util import Inches, Pt, Emu  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402

EMU_IN = 914400
SW, SH = Inches(13.333), Inches(7.5)
TITLE_FONT = "Segoe UI Semibold"
BODY_FONT = "Segoe UI"
LIGHT_FONT = "Segoe UI Light"


def _rgb(hex_str: str) -> RGBColor:
    return RGBColor.from_string(hex_str.lstrip("#"))


def _txt(slide, left, top, width, height, text, size, color=GREY_DARK, bold=False,
         font=BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.name = font
    r.font.color.rgb = _rgb(color)
    return box


def _rect(slide, left, top, width, height, fill, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    sh.fill.solid(); sh.fill.fore_color.rgb = _rgb(fill)
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = _rgb(line); sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def content_slide(prs, title, n):
    s = _blank(prs)
    _txt(s, Inches(0.6), Inches(0.42), Inches(12.1), Inches(0.8), title, 28,
         color=GREY_DARK, bold=True, font=TITLE_FONT)
    _rect(s, Inches(0.62), Inches(1.18), Inches(2.2), Pt(3), SLATE)  # accent rule
    # footer + page number
    _txt(s, Inches(0.6), Inches(7.02), Inches(8), Inches(0.4),
         "Probabilistic Graphical Models · PASCAL VOC 2012", 9, color=GREY_MUT)
    _txt(s, Inches(12.3), Inches(7.02), Inches(0.8), Inches(0.4), str(n), 9,
         color=GREY_MUT, align=PP_ALIGN.RIGHT)
    return s


def bullets(slide, left, top, width, height, items, size=17, gap=6):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        lead = p.add_run(); lead.text = "▪  "
        lead.font.size = Pt(size); lead.font.name = BODY_FONT; lead.font.color.rgb = _rgb(SLATE)
        r = p.add_run(); r.text = item
        r.font.size = Pt(size); r.font.name = BODY_FONT; r.font.color.rgb = _rgb(GREY_MED)
    return box


def place_image(slide, path, left, top, max_w, max_h, caption=None):
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    pic = slide.shapes.add_picture(str(path), left + (max_w - w) // 2, top, width=w, height=h)
    if caption:
        _txt(slide, left, top + h + Emu(40000), max_w, Inches(0.35), caption, 10,
             color=GREY_MUT, align=PP_ALIGN.CENTER)
    return pic


def styled_table(slide, left, top, width, df, col_widths=None, font_size=12):
    rows, cols = df.shape[0] + 1, df.shape[1]
    gtbl = slide.shapes.add_table(rows, cols, left, top, width, Inches(0.4 * rows)).table
    gtbl.first_row = True
    if col_widths:
        for j, cw in enumerate(col_widths):
            gtbl.columns[j].width = cw
    for j, col in enumerate(df.columns):
        c = gtbl.cell(0, j); c.text = str(col)
        c.fill.solid(); c.fill.fore_color.rgb = _rgb(SLATE)
        para = c.text_frame.paragraphs[0]; para.alignment = PP_ALIGN.LEFT
        run = para.runs[0]; run.font.size = Pt(font_size); run.font.bold = True
        run.font.color.rgb = _rgb(WHITE); run.font.name = BODY_FONT
    for i in range(df.shape[0]):
        for j in range(cols):
            c = gtbl.cell(i + 1, j); c.text = str(df.iat[i, j])
            c.fill.solid(); c.fill.fore_color.rgb = _rgb(WHITE if i % 2 == 0 else GREY_ROW)
            run = c.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(font_size); run.font.color.rgb = _rgb(GREY_DARK)
            run.font.name = BODY_FONT
    return gtbl


def build_deck(A: dict):
    print("Assembling deck...")
    prs = Presentation(); prs.slide_width = SW; prs.slide_height = SH

    # --- Slide 1: Title ---
    s = _blank(prs)
    _rect(s, 0, 0, Inches(0.35), SH, SLATE)            # left slate band
    _rect(s, Inches(0.9), Inches(2.55), Inches(3.2), Pt(3), SLATE)
    _txt(s, Inches(0.9), Inches(1.5), Inches(11.5), Inches(1.0),
         "Comparative Analysis of Classical MRF vs", 30, color=GREY_DARK, bold=True, font=TITLE_FONT)
    _txt(s, Inches(0.9), Inches(2.05), Inches(11.5), Inches(0.7),
         "Deep Learning Hybrid Methods for Image Segmentation", 30, color=GREY_DARK,
         bold=True, font=TITLE_FONT)
    _txt(s, Inches(0.9), Inches(2.85), Inches(11.0), Inches(0.5),
         "Classical MRF · CRF-RNN hybrid · U-Net  —  on PASCAL VOC 2012", 16,
         color=GREY_MED, font=LIGHT_FONT)
    _txt(s, Inches(0.9), Inches(4.4), Inches(11), Inches(0.4),
         "Abel Adissu  (GSR/7389/18)        Anwar Gashaw  (GSR/8817/18)", 16, color=GREY_DARK)
    _txt(s, Inches(0.9), Inches(5.0), Inches(11), Inches(0.4),
         "Probabilistic Graphical Models", 14, color=GREY_MED)
    _txt(s, Inches(0.9), Inches(6.7), Inches(11), Inches(0.4),
         "June 2026", 12, color=GREY_MUT)

    n = [1]
    def nxt():
        n[0] += 1
        return n[0]

    # --- Slide 2: Motivation ---
    s = content_slide(prs, "Motivation & Research Question", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.5), [
        "Deep learning dominates segmentation benchmarks — but it is hard to interpret.",
        "Classical Markov Random Fields model spatial dependencies explicitly and transparently.",
        "Research question: when do classical PGMs stay competitive, and can a hybrid keep PGM "
        "interpretability while gaining deep-learning accuracy?",
        "We compare three approaches under one controlled protocol and measure the accuracy ↔ "
        "interpretability ↔ efficiency trade-off.",
    ])

    # --- Slide 3: Objectives ---
    s = content_slide(prs, "Objectives — Three Approaches", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.5), [
        "Classical MRF — pixels as nodes; handcrafted colour/texture unaries; Potts smoothness; "
        "inference by loopy belief propagation (course Lab 2–3).",
        "CRF-RNN hybrid — CNN (ResNet-18) unary potentials refined by a differentiable mean-field "
        "CRF unrolled as a recurrent layer.",
        "U-Net baseline — encoder–decoder with skip connections, the deep-learning reference point.",
    ], size=18, gap=14)

    # --- Slide 4: Dataset ---
    s = content_slide(prs, "Dataset & Experimental Setup", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.5), [
        f"PASCAL VOC 2012 subset — {CONFIG.train_count} train / {CONFIG.val_count} val / "
        f"{CONFIG.test_count} test images.",
        f"{CONFIG.image_size}×{CONFIG.image_size} resolution, {CONFIG.num_classes} semantic classes.",
        f"Identical split, image size, random seed ({CONFIG.seed}) and metrics for all three methods "
        "→ a fair, reproducible comparison.",
        "Metrics: pixel accuracy, IoU / mean IoU, precision / recall / F1, plus training time, "
        "inference time and parameter count.",
    ])

    # --- Slide 5: MRF ---
    s = content_slide(prs, "Method 1 — Classical Markov Random Field", nxt())
    place_image(s, A["eq_energy"], Inches(0.7), Inches(1.4), Inches(7.6), Inches(0.8))
    place_image(s, A["eq_potts"], Inches(0.7), Inches(2.35), Inches(7.9), Inches(0.9))
    place_image(s, A["eq_bp"], Inches(0.7), Inches(3.4), Inches(7.6), Inches(0.9))
    bullets(s, Inches(0.7), Inches(4.6), Inches(7.6), Inches(2.2), [
        "Standardised features + tied (LDA-style) covariance Gaussian unaries.",
        "MAP via min-sum loopy belief propagation on the pixel grid.",
    ], size=14, gap=6)
    place_image(s, A["mrf_graph"], Inches(8.7), Inches(1.5), Inches(4.2), Inches(4.6),
                caption="Pixels as graph nodes with 4-neighbour edges")

    # --- Slide 6: CRF-RNN ---
    s = content_slide(prs, "Method 2 — CRF-RNN Hybrid", nxt())
    bullets(s, Inches(0.7), Inches(1.45), Inches(12), Inches(1.4), [
        "ResNet-18 backbone → per-pixel unary logits → unrolled mean-field CRF refinement.",
        "Mean-field updates are differentiable → the CRF becomes a trainable recurrent layer.",
    ], size=15, gap=6)
    place_image(s, A["eq_meanfield"], Inches(0.7), Inches(2.7), Inches(9.0), Inches(0.9))
    place_image(s, A["mean_field"], Inches(0.7), Inches(3.7), Inches(12.0), Inches(3.0),
                caption="Unary → mean-field iterations: spatial refinement of CNN predictions")

    # --- Slide 7: U-Net ---
    s = content_slide(prs, "Method 3 — U-Net Baseline", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(3.5), [
        "Symmetric encoder–decoder; max-pooling contraction, up-sampling expansion.",
        "Skip connections fuse high-resolution encoder features into the decoder.",
        "Trained end-to-end with pixel-wise cross-entropy (no explicit graphical structure).",
    ], size=18, gap=14)
    place_image(s, A["eq_loss"], Inches(0.7), Inches(4.6), Inches(5.0), Inches(0.8))

    # --- Slide 8: Metrics ---
    s = content_slide(prs, "Evaluation Metrics", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.5), [
        "Pixel accuracy — global fraction of correctly labelled pixels.",
        "IoU / mean IoU — overlap per class, averaged over classes (the primary quality metric).",
        "Precision · Recall · F1 — class-wise false positives and negatives.",
        "Efficiency — training time, inference time, memory, parameter count.",
        "Significance — per-image paired Wilcoxon signed-rank tests with 95% confidence intervals.",
    ])

    # --- Slide 9: Quantitative results ---
    s = content_slide(prs, "Quantitative Results (test split)", nxt())
    acc = pd.read_csv(RESULTS / "table1_accuracy.csv").set_index("method")
    stats = _load_json("test_statistical_analysis.json")["summaries"]
    tbl = pd.DataFrame({
        "Method": METHODS,
        "Pixel Acc": [f"{acc.loc[m,'pixel_accuracy']:.3f}" for m in METHODS],
        "mIoU (img)": [f"{stats[m]['mean_miou']:.3f}" for m in METHODS],
        "F1": [f"{acc.loc[m,'mean_f1']:.3f}" for m in METHODS],
    })
    styled_table(s, Inches(0.7), Inches(1.5), Inches(5.6), tbl,
                 col_widths=[Inches(2.0), Inches(1.3), Inches(1.3), Inches(1.0)])
    bullets(s, Inches(0.7), Inches(4.0), Inches(5.7), Inches(2.6), [
        "Clean ordering: MRF < U-Net < CRF-RNN.",
        "Hybrid wins — learned unaries + CRF refinement.",
    ], size=14, gap=6)
    place_image(s, A["accuracy"], Inches(6.7), Inches(1.45), Inches(6.3), Inches(5.0))

    # --- Slide 10: Significance ---
    s = content_slide(prs, "Statistical Significance", nxt())
    tests = _load_json("test_statistical_analysis.json")["paired_wilcoxon_tests"]
    place_image(s, A["perimage"], Inches(0.7), Inches(1.45), Inches(6.6), Inches(5.0))
    items = ["Paired Wilcoxon signed-rank tests on per-image mIoU:"]
    items += [f"{k}:  p = {v['p_value']:.1e}" for k, v in tests.items()]
    items += ["All pairwise differences are statistically significant (p < 0.001 / < 0.05).",
              "Ordering MRF < U-Net < CRF-RNN is real, not noise."]
    bullets(s, Inches(7.6), Inches(1.7), Inches(5.3), Inches(4.6), items, size=15, gap=10)

    # --- Slide 11: Qualitative ---
    s = content_slide(prs, "Qualitative Results", nxt())
    _txt(s, Inches(0.7), Inches(1.25), Inches(12), Inches(0.4),
         "Original · Ground truth · MRF · CRF-RNN · U-Net", 12, color=GREY_MUT)
    tops = [Inches(1.7), Inches(3.45), Inches(5.2)]
    for p, top in zip(A["rows"], tops):
        place_image(s, p, Inches(0.7), top, Inches(12.0), Inches(1.65))

    # --- Slide 12: Inference internals ---
    s = content_slide(prs, "Inference Internals", nxt())
    place_image(s, A["cm_mrf"], Inches(0.5), Inches(1.5), Inches(4.0), Inches(3.4), caption="MRF")
    place_image(s, A["cm_unet"], Inches(4.6), Inches(1.5), Inches(4.0), Inches(3.4), caption="U-Net")
    place_image(s, A["cm_crf"], Inches(8.7), Inches(1.5), Inches(4.0), Inches(3.4), caption="CRF-RNN")
    place_image(s, A["bp_residuals"], Inches(3.7), Inches(5.0), Inches(6.0), Inches(2.1),
                caption="Loopy BP converges as messages stabilise")

    # --- Slide 13: pgmpy ---
    s = content_slide(prs, "pgmpy: Factor Operations & Belief Propagation (Lab 2–3)", nxt())
    d = _load_json("pgmpy_demo.json")
    fo = d.get("factor_operations", {})
    agree = d.get("pgmpy_vs_project_bp_agree")
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(4.6), [
        "Built genuine pgmpy DiscreteFactors (unary + Potts pairwise) on an image patch.",
        f"Factor product → marginalize → normalize over edge {fo.get('edge')} "
        f"→ argmax = {fo.get('belief_a_argmax_class_name')}.",
        "Ran pgmpy BeliefPropagation MAP (exact junction-tree on top-K classes).",
        f"pgmpy MAP exactly matches our own loopy-BP implementation:  agree = {agree}.",
        "→ Directly demonstrates the course factor-algebra and belief-propagation material.",
    ], size=17, gap=12)

    # --- Slide 14: Interpretability ---
    s = content_slide(prs, "Interpretability vs Accuracy Trade-off", nxt())
    it = pd.read_csv(RESULTS / "table3_interpretability.csv")
    it.columns = ["Method", "Interpretability", "Reasoning transparency", "Spatial modelling"]
    styled_table(s, Inches(0.5), Inches(1.6), Inches(12.3), it, font_size=11,
                 col_widths=[Inches(2.0), Inches(1.8), Inches(4.3), Inches(4.2)])
    _txt(s, Inches(0.6), Inches(5.6), Inches(12), Inches(1.0),
         "MRF is fully interpretable but weakest; U-Net is strong but opaque; CRF-RNN keeps "
         "graphical-model refinement while achieving the best accuracy.", 15, color=GREY_MED)

    # --- Slide 15: Conclusions ---
    s = content_slide(prs, "Conclusions & Live Demo", nxt())
    bullets(s, Inches(0.7), Inches(1.5), Inches(11.8), Inches(3.8), [
        "Classical MRF stays interpretable and beats the trivial baseline, but handcrafted "
        "features limit semantic accuracy.",
        "The CRF-RNN hybrid achieves the best accuracy by uniting learned unaries with graphical-"
        "model refinement — interpretability and performance need not be exclusive.",
        "Future work: pretrained encoders for all methods, dense-CRF pairwise kernels, larger "
        "splits, boundary F-score.",
    ], size=17, gap=12)
    _rect(s, Inches(0.7), Inches(5.4), Inches(12), Inches(1.0), GREY_ROW)
    _txt(s, Inches(0.9), Inches(5.55), Inches(11.6), Inches(0.8),
         "Live demo:   streamlit run project/app.py", 16, color=GREY_DARK, bold=True, font=BODY_FONT)

    prs.save(str(DECK))
    print("Saved deck:", DECK, "slides:", len(prs.slides._sldIdLst))


if __name__ == "__main__":
    assets = build_assets()
    build_deck(assets)
