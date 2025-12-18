# AlexNet-CIFAR10 Kubeflow Pipeline

## Overview

This project is a simple demo of an **end-to-end Machine Learning pipeline** using **Kubeflow Pipelines** for **image classification** with **AlexNet** on the **CIFAR-10** dataset.

The goal is to help beginners understand the ML lifecycle:
EDA → Training → Pipeline → Hyperparameter Tuning.

---

## Project Structure

```
alexnet-cifar10-kubeflow/
├── 01_notebooks/        # Data exploration (EDA)
├── 02_pipeline/         # Kubeflow Pipeline components
├── 03_trainer/          # Standalone training script
├── 04_katib/            # Hyperparameter tuning (Katib)
└── requirements.txt     # Python dependencies
```

---

## Key Features

- EDA on CIFAR-10 dataset
- Kubeflow Pipeline: preprocess → train
- AlexNet adapted for CIFAR-10
- Hyperparameter tuning with Katib
- Minimal and easy-to-understand code

---

## Requirements

- Python 3.9+
- Kubeflow 1.7+
- GPU (optional, recommended)

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run EDA

```bash
jupyter notebook 01_notebooks/eda.ipynb
```

### Run standalone training

```bash
cd 03_trainer
python train.py --epochs 5 --batch-size 64 --lr 0.001
```

### Run Kubeflow Pipeline

```bash
cd 02_pipeline
python pipeline.py
```

Upload the generated pipeline YAML to Kubeflow Pipelines UI.

### Run Hyperparameter Tuning

```bash
kubectl apply -f 04_katib/katib-experiment.yaml
```

---

## Dataset

- CIFAR-10
- 60,000 images (32×32, RGB)
- 10 classes
- 50,000 train / 10,000 test

---

## Model

- AlexNet (simplified)
- Input: 3×32×32
- Output: 10 classes
- ~3.7M parameters
- Optimizer: Adam
- Loss: CrossEntropyLoss

---

## Pipeline Components

- Preprocess: data download and normalization
- Train: configurable training step
- Output: trained model and metrics

---

## Tunable Hyperparameters

- Learning rate: 0.0001 – 0.01
- Batch size: 32 – 128
- Epochs: 1 – 20

---

## Expected Results

- Accuracy: ~70–80% (after 5 epochs)
- Training time: ~2–5 minutes (with GPU)
- Model size: ~15 MB
