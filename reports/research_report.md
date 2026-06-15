# Research Report Draft

## Problem Statement

This project compares classical probabilistic graphical models and modern deep learning methods for semantic image segmentation. The central question is whether classical Markov Random Fields remain competitive when compared with CRF-RNN hybrids and U-Net baselines under a controlled, small-data experimental setup.

## Motivation

Deep learning dominates segmentation benchmarks, but models such as U-Net often provide limited reasoning transparency. MRFs explicitly model local spatial dependencies and offer interpretable unary and pairwise terms. CRF-RNN bridges these families by embedding CRF-style mean-field inference inside a differentiable neural network.

## Dataset

The experiments use a deterministic PASCAL VOC 2012 subset:

- 200 training images
- 50 validation images
- 50 testing images
- 256 x 256 resolution
- 21 semantic classes

This subset is intentionally small. It makes the comparison feasible on limited hardware and highlights small-data behavior, which is one of the research questions. The results should therefore be interpreted as controlled experimental evidence, not as full VOC benchmark performance. A larger split can be used for a stronger final run if compute time allows.

## Method 1: Classical MRF

Each pixel is represented as a graph node. Edges connect 4-neighbor or optional 8-neighbor pixels.

Unary potentials are derived from handcrafted features:

- RGB
- HSV
- Local Binary Pattern
- Gabor texture responses

The MRF energy is:

```text
E(y | x) = sum_i phi_i(y_i) + sum_(i,j) psi_ij(y_i, y_j)
```

The Gibbs distribution is:

```text
P(y | x) = 1 / Z(x) * exp(-E(y | x))
```

The Potts pairwise energy is:

```text
psi_ij(y_i, y_j) = lambda * [y_i != y_j]
```

Belief propagation update in min-sum form:

```text
m_{i->j}(y_j) = min_{y_i} [
    phi_i(y_i) + psi_ij(y_i, y_j) + sum_{k in N(i)\j} m_{k->i}(y_i)
]
```

The MAP label is:

```text
y_i* = argmin_y b_i(y)
```

## Method 2: CRF-RNN Hybrid

The CRF-RNN model uses:

```text
Input Image
-> ResNet18 Backbone
-> Unary Potentials
-> Differentiable Mean-Field CRF Layer
-> Segmentation Output
```

The CRF energy is:

```text
E(y | x) = sum_i phi_i(y_i) + sum_{i<j} mu(y_i, y_j) k(f_i, f_j)
```

Mean-field inference approximates the full distribution:

```text
P(y | x) ≈ product_i Q_i(y_i)
```

By unrolling mean-field updates for a fixed number of iterations, graphical-model inference becomes differentiable and can be trained using backpropagation.

## Method 3: U-Net Baseline

U-Net uses an encoder-decoder architecture:

- convolution
- batch normalization
- ReLU
- max pooling
- upsampling
- skip connections

The loss function is pixel-wise cross entropy:

```text
L = - sum_i log p_theta(y_i | x)
```

## Evaluation Metrics

The project evaluates:

- pixel accuracy
- IoU
- mean IoU
- precision
- recall
- F1 score
- training time
- inference time
- memory usage
- number of parameters

## Expected Comparative Findings

Classical MRF is expected to be most interpretable and data-efficient but less accurate on object-level semantic categories. U-Net is expected to achieve the strongest segmentation accuracy after training. CRF-RNN is expected to improve spatial consistency compared with a plain CNN-style unary model while preserving some graphical-model interpretability.

## Data-Efficiency Protocol

To directly study training-data requirements, reduced training splits are generated from the fixed training set:

```text
25, 50, 100, 200 training images
```

Validation and test images remain unchanged. This isolates the effect of training-set size from random test-set variation.

## Research Questions

1. Classical MRF remains competitive when data is limited, object appearance is simple, or spatial smoothness is more important than semantic abstraction.
2. Deep learning gains accuracy through learned hierarchical features, especially for object classes with complex shape and context.
3. CRF-RNN preserves partial interpretability because its refinement stage corresponds to mean-field graphical-model inference.
4. Classical MRF avoids neural training cost but can be slow at inference due to message passing.
5. MRF is likely most data-efficient; U-Net and CRF-RNN need more labeled data.
6. MRF and CRF-RNN should produce smoother regions because they explicitly or implicitly penalize inconsistent neighboring labels.

## Future Work

- Use pretrained backbones for CRF-RNN.
- Add fully connected dense CRF filtering.
- Evaluate on the full VOC validation set.
- Add boundary F-score for boundary quality.
- Compare under smaller training subsets such as 25, 50, and 100 images.

