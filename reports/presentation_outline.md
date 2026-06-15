# Presentation Outline

## 1. Problem Statement

Semantic segmentation assigns a class label to every pixel. This project compares classical graphical models, hybrid graphical-neural models, and a neural baseline.

## 2. Motivation

Deep networks are accurate, but classical MRFs offer explicit spatial reasoning and interpretability. The project asks whether those advantages still matter.

## 3. Methods

- Classical MRF: handcrafted unary features plus Potts spatial smoothness.
- CRF-RNN: ResNet18 unary potentials refined by differentiable mean-field iterations.
- U-Net: encoder-decoder baseline with skip connections.

## 4. Mathematical Formulation

Include:

- MRF energy function
- Gibbs distribution
- belief propagation update
- CRF energy function
- mean-field approximation
- U-Net cross entropy loss

## 5. Experimental Setup

- PASCAL VOC 2012
- 200 train, 50 validation, 50 test
- 256 x 256 resolution
- same metrics and same splits for all methods
- optional larger split and reduced-data ablation for data-efficiency analysis

## 6. Results

Show:

- accuracy comparison table
- efficiency comparison table
- interpretability table
- IoU and accuracy bar charts
- runtime chart
- side-by-side segmentation examples

## 7. Comparative Analysis

Discuss:

- MRF interpretability and data efficiency
- CRF-RNN as a bridge between PGM theory and deep learning
- U-Net as strong accuracy baseline
- cost of message passing versus neural inference
- why the small subset is useful for feasibility and small-data behavior, but not a benchmark-scale claim

## 8. Conclusions

Classical MRFs are not obsolete; they are most useful when interpretability, spatial assumptions, and small-data behavior matter. Deep learning is stronger for semantic accuracy, while CRF-RNN demonstrates how graphical inference can be embedded into neural models.

## 9. Future Work

- Full VOC evaluation
- boundary metrics
- stronger pretrained CRF-RNN backbone
- dense CRF filtering
- low-data experiments

