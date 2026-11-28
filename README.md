<p align="center">
  <img src=".github/assets/banner.png" alt="MRF vs CRF-RNN vs U-Net" width="100%"/>
</p>

<h1 align="center">MRF vs CRF-RNN vs U-Net</h1>

<p align="center"><i>A controlled comparison of classical and deep hybrid models for semantic segmentation</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/pgmpy-7c3aed?style=for-the-badge" alt="pgmpy"/>
  <img src="https://img.shields.io/badge/Dataset-PASCAL_VOC_2012-db2777?style=for-the-badge" alt="Dataset"/>
  <img src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" alt="License"/>
</p>

<p align="center">
  <a href="#research-claim"><b>Research claim</b></a> · <a href="#setup"><b>Setup</b></a> · <a href="#metrics"><b>Metrics</b></a> · <a href="https://my-portfolio-main-anwar.vercel.app"><b>Author</b></a>
</p>

---

## Comparative Analysis of Classical MRF vs Deep Learning Hybrid Methods for Image Segmentation

This research project compares three semantic segmentation approaches on a controlled PASCAL VOC 2012 subset:

1. Classical Markov Random Field using handcrafted color and texture features.
2. CRF-RNN hybrid using CNN unary potentials and differentiable mean-field refinement.
3. U-Net baseline using encoder-decoder deep learning with skip connections.

The goal is to study trade-offs in accuracy, interpretability, computational efficiency, training data requirements, and spatial consistency.

## Research Claim

Deep learning usually improves semantic segmentation accuracy, but classical MRFs remain valuable when interpretability, limited training data, and explicit spatial reasoning matter. CRF-RNN sits between the two: it keeps graphical-model inspired refinement while using learned CNN features.

## Project Structure

```text
project/
├── data/
├── classical_mrf/
├── crf_rnn/
├── unet/
├── experiments/
├── metrics/
├── visualizations/
├── notebooks/
├── reports/
├── results/
├── app.py
├── config.py
├── utils.py
└── requirements.txt
```

## Setup

Run commands from the workspace parent directory:

```bash
pip install -r project/requirements.txt
```

## Dataset Preparation

```bash
python -m project.data.download_voc
python -m project.data.preprocess_voc
```

This creates a deterministic subset:

- 200 training images
- 50 validation images
- 50 testing images
- 256 x 256 image and mask resolution

The `200/50/50` split is the proposal's manageable subset, not a VOC requirement. It is appropriate for a course research demo because classical MRF inference is expensive and neural training is faster. For stronger final results, you can increase the split:

```bash
python -m project.data.preprocess_voc --train-count 1000 --val-count 300 --test-count 300
```

## Training

Train U-Net:

```bash
python -m project.unet.train --epochs 10
```

Train CRF-RNN:

```bash
python -m project.crf_rnn.train --epochs 10 --mean-field-iterations 5
```

The classical MRF does not train neural parameters. It fits class-conditional handcrafted feature prototypes from the training split at evaluation time.

## Evaluation

```bash
python -m project.classical_mrf.inference --split test
python -m project.unet.evaluate --split test
python -m project.crf_rnn.evaluate --split test
python -m project.experiments.comparison
```

Outputs are saved under `project/results/`.

Use `python -m project.experiments.comparison --run-models` only if you want the comparison script to rerun all evaluations instead of using saved metric files.

Useful visualization scripts:

```bash
python -m project.classical_mrf.visualize
python -m project.crf_rnn.visualize
```

Optional data-efficiency experiment:

```bash
python -m project.data.create_reduced_splits --sizes 25 50 100 200
python -m project.experiments.data_efficiency --sizes 25 50 100 200 --train-neural
```

## Web Demo

```bash
streamlit run project/app.py
```

The demo shows:

- original image
- ground truth
- MRF output
- CRF-RNN output
- U-Net output
- image-level pixel accuracy, mIoU, and F1

## Notebook Demo

Open:

```text
project/notebooks/demo_comparison.ipynb
```

Run it end-to-end after dataset preprocessing and neural training.

## Metrics

The project reports:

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

## Important Implementation Note

A full 256 x 256 x 21-class pixel MRF with generic pgmpy belief propagation is computationally expensive. This project therefore includes:

- a small pgmpy factor-graph builder for educational visualization
- an efficient image-grid loopy belief propagation implementation for evaluation

This keeps the project faithful to MRF theory while remaining practical for demonstration.

## Recommendation on Dataset Size

Use `200/50/50` for the first reproducible defense demo. Then, if compute time allows, rerun with more training images or the data-efficiency script. The small subset is enough to demonstrate the research trade-off, but it is not enough to claim benchmark-level deep learning performance.

---

## 👤 Author

**Anwar Gashaw Yimam**: AI Engineer & Full-Stack Developer · MSc in Artificial Intelligence, Addis Ababa University

<p>
  <a href="https://my-portfolio-main-anwar.vercel.app"><img src="https://img.shields.io/badge/Portfolio-0f766e?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio"/></a>
  <a href="https://www.linkedin.com/in/anwar-gashaw-yimam-518335260/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://github.com/reyan2541"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
</p>

## 📄 License

Released under the [MIT License](LICENSE). If this project helped you, consider giving it a ⭐.
