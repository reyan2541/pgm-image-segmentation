# Demo Cheat-Sheet — MRF vs CRF-RNN vs U-Net

## One-line pitch
We compare an interpretable classical **Markov Random Field**, a **CRF-RNN hybrid**, and a
**U-Net** baseline for semantic segmentation on a controlled PASCAL VOC 2012 subset
(200 train / 50 val / 50 test, 256×256, 21 classes), studying the accuracy ↔ interpretability
↔ data-efficiency trade-off.

## Launch the app
```powershell
cd c:\Users\LENOVO\Desktop\PGM-Project
.\.venv\Scripts\streamlit.exe run project\app.py
```
Four tabs: **Live Demo · Theory & Inference · Results Dashboard · Methodology**.

## Headline results (test split, 50 images)

| Method | Pixel Acc | mIoU (per-image) | Params | Interpretability |
|---|---|---|---|---|
| Classical MRF | 62.7% | 0.286 | 0 | **High** |
| U-Net | 73.5% | 0.342 | 7.85 M | Lower |
| **CRF-RNN (hybrid)** | **76.3%** | **0.438** | 12.4 M | Medium |

All-background trivial baseline ≈ 70.8% pixel acc / 0.047 mIoU — the MRF beats it on mIoU
(it actually segments objects, not just background).

**Statistical significance (paired Wilcoxon on per-image mIoU):**
MRF vs CRF-RNN p=1.6e-10 · MRF vs U-Net p=2.3e-7 · CRF-RNN vs U-Net p=5.6e-5 → all real.

**Takeaway:** monotonic ordering MRF < U-Net < CRF-RNN. The hybrid wins by combining learned
CNN unaries with graphical-model (mean-field CRF) refinement.

## Live demo script (Tab 1)
1. Pick a test image (or **upload your own** — show generalization).
2. Click **Run segmentation** → three VOC-colored overlays + per-image metrics.
3. **Interactivity to show graders:**
   - Increase MRF **smoothness λ** → regions get smoother (Potts prior at work).
   - Lower MRF **background bias** → more (often wrong) object pixels appear → explains the
     accuracy/false-positive trade-off.
   - Change **BP iterations** → message passing converges.
   - Change CRF-RNN **mean-field iterations** → refinement deepens.
   - Drag **overlay opacity** to compare prediction vs image.

## Theory tab (Tab 2) — what to point at
- **BP convergence curve**: max message change → 0 = loopy BP converging.
- **MRF belief maps**: per-class energy landscapes.
- **CRF-RNN mean-field sequence**: unary → iter1 → … shows refinement (unrolled RNN).
- **pgmpy panel**: real `DiscreteFactor` product/marginalize/normalize **and** pgmpy
  `BeliefPropagation` MAP that **exactly matches** our own loopy-BP implementation
  → directly satisfies "pgmpy factor operations + belief propagation from Lab 2–3."

## Key equations (Methodology tab)
- Energy: E(y|x)=Σϕᵢ(yᵢ)+Σλ[yᵢ≠yⱼ]; Gibbs P(y|x)=exp(−E)/Z.
- Unary (ours): ϕᵢ(yᵢ)=½‖zᵢ−μ_c‖²_Σ⁻¹ − log p(c) — standardized features, tied covariance (LDA-style).
- Min-sum BP message + MAP y*ᵢ=argmin bᵢ.
- CRF-RNN mean-field update unrolled for T iterations = differentiable recurrent layer.

## Likely Q&A
- **Why is MRF weakest?** Handcrafted color/texture features can't capture object-level
  semantics across 21 classes; its value is interpretability + explicit spatial reasoning,
  not raw accuracy. (We fixed the earlier 11% by standardizing features, tying the covariance,
  and adding a background prior — now a credible 62.7%.)
- **Why does CRF-RNN beat U-Net?** Pretrained ResNet18 unaries + CRF mean-field refinement;
  U-Net is trained from scratch on only 200 images.
- **Is the comparison fair?** Same split, image size, seed, and metrics for all three (see
  `config.py`); differences are statistically significant.
- **Real pgmpy?** Yes — `results/pgmpy_demo.json`; exact junction-tree BP on a top-K-class
  patch, cross-checked against our grid loopy BP (identical MAP).

## Artifacts (project/results/)
Tables: `table1_accuracy.csv`, `table2_efficiency.csv`, `table3_interpretability.csv`.
Stats: `test_statistical_analysis.json`. pgmpy: `pgmpy_demo.json`.
Figures: training curves, confusion matrices, comparison bars, MRF graph/beliefs/residuals,
CRF-RNN mean-field updates, 50-image gallery (all VOC-colored).
Checkpoints: `checkpoints/unet_best.pt`, `checkpoints/crf_rnn_best.pt`.
