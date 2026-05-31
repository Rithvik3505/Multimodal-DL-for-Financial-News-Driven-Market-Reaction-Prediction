# Multimodal Deep Learning for Financial News-Driven Market Reaction Prediction

This project builds a multimodal deep learning pipeline that combines financial news sentiment with stock chart image features to predict binary stock movement (`Up` / `Down`). The system uses **FinBERT** for text understanding, **ResNet-based embeddings** for chart representation, and a **PyTorch fusion model** to compare text-only, image-only, and multimodal performance.

## Overview

The project is organized into two main stages:

1. **Text pipeline**
   - Loads financial news headlines
   - Applies minimal preprocessing
   - Uses `ProsusAI/finbert` for sentiment prediction
   - Extracts compact text embeddings from model logits
   - Saves processed outputs as `text_features.csv`

2. **Fusion pipeline**
   - Loads text and image embeddings
   - Merges both modalities on `date` and `stock`
   - Trains three classifiers:
     - Text-only
     - Image-only
     - Multimodal
   - Evaluates all models using accuracy, precision, recall, and F1-score

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Pandas
- NumPy
- scikit-learn
- Jupyter Notebook

## Project Structure

```text
project_app/
├── data/
│   └── raw/
│       └── news.csv
├── notebooks/
│   ├── text_pipeline_finbert.ipynb
│   ├── final_fusion_pipeline.ipynb
│   └── outputs/
│       └── text_features.csv
├── outputs/
├── image_features.csv
├── text_features.csv
├── v3_phrasebank_transfer_fusion.ipynb
└── README.md
```

## Datasets and Inputs

### 1. Raw News Data
Path: `data/raw/news.csv`

Required columns:
- `date`
- `stock`
- `headline`

### 2. Text Features
Path: `text_features.csv`

Columns:
- `date`
- `stock`
- `headline`
- `sentiment`
- `text_embedding`

### 3. Image Features
Path: `image_features.csv`

Columns:
- `date`
- `stock`
- `chart_path`
- `label`
- `image_embedding`

## Notebooks

### `notebooks/text_pipeline_finbert.ipynb`

Implements the NLP branch of the project:

- loads raw financial news
- validates schema
- lowercases and strips headlines
- runs batched FinBERT inference
- maps sentiment to `Negative`, `Neutral`, or `Positive`
- stores logits as 3-dimensional text embeddings
- exports final text features as CSV

### `notebooks/final_fusion_pipeline.ipynb`

Implements the final multimodal classification pipeline:

- parses embedding strings using `ast.literal_eval`
- merges text and image data on `date` and `stock`
- drops incomplete rows
- constructs:
  - `X_text` with shape `(N, 3)`
  - `X_image` with shape `(N, 512)`
  - `X` with shape `(N, 515)`
- trains:
  - text-only classifier
  - image-only classifier
  - multimodal classifier
- evaluates all three models with classification metrics

## Model Architecture

The final fusion classifier uses a simple feed-forward network:

```text
Input: 515
Linear(515 -> 128)
ReLU
Dropout(0.3)
Linear(128 -> 32)
ReLU
Linear(32 -> 2)
```

The same architecture is reused for text-only and image-only baselines by changing only the input size.

## How to Run

Install dependencies:

```bash
pip install pandas numpy torch transformers scikit-learn tqdm jupyter
```

Recommended Python version:

```text
Python 3.10
```

Run the notebooks in this order:

1. `notebooks/text_pipeline_finbert.ipynb`
2. `notebooks/final_fusion_pipeline.ipynb`

## Output

### Text Pipeline Output

Generated CSV:

```text
text_features.csv
```

Contains:

- `date`
- `stock`
- `headline`
- `sentiment`
- `text_embedding`

### Fusion Pipeline Output

The fusion notebook prints:

- shape of `X_text`
- shape of `X_image`
- shape of fused `X`
- number of merged samples
- training loss per epoch
- final metrics for:
  - text-only model
  - image-only model
  - multimodal model

## Current Scope

This repository contains a clean baseline implementation for multimodal financial classification. The current approach uses:

- FinBERT logits as compact text embeddings
- precomputed ResNet-style chart embeddings
- late fusion through concatenation

This makes the project lightweight, interpretable, and easy to extend toward richer architectures such as cross-attention, bottleneck fusion, or modality-level explainability.

## Future Improvements

- use richer text embeddings from hidden states instead of only logits
- add attention-based or cross-modal fusion mechanisms
- expand the aligned dataset size
- add confidence calibration and explainability analysis
- save embeddings in more efficient binary formats for larger experiments

## Resume-Style Summary

Built a multimodal deep learning pipeline for financial market reaction prediction by combining FinBERT-based news sentiment embeddings with ResNet-derived stock chart image embeddings. Implemented modular text, image, and fusion workflows in Jupyter with batched feature extraction, dataset alignment, and baseline comparison across text-only, image-only, and multimodal classifiers.

