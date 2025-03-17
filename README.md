# Side-Channel Attack on the DIZY Stream Cipher using Deep Learning

## Overview

This repository contains the implementation of a side-channel attack against the DIZY stream cipher using convolutional neural networks (CNNs). The project involves preprocessing a dataset of traces, training deep learning models, and evaluating their effectiveness in extracting cryptographic secrets.

## Repository Structure

```
/dizy-dl-sca
│── data/                   # Raw and processed datasets
│── notebooks/              # Jupyter notebooks for exploration & testing
│── src/                    # Source code for preprocessing, training, and evaluation
│── experiments/            # Logs and saved models from different runs
│── configs/                # Configuration files (e.g., YAML/JSON for hyperparameters)
│── reports/                # Documentation and findings
│── tests/                  # Unit tests
│── requirements.txt        # Dependencies
│── README.md               # Project overview
│── .gitignore              # Excluded files
```

## Getting Started

### Prerequisites

- Python 3.x
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Usage

1. Convert raw NumPy traces to CSV:
   ```bash
   python src/preprocessing/convert_to_csv.py
   ```
2. Train the CNN model:
   ```bash
   python src/models/train.py
   ```
3. Evaluate the model:
   ```bash
   python src/evaluation/evaluate.py
   ```

## Author

**George Attia**\
Master’s Thesis Project\
attia01@ads.uni-passau.de\
george.attia@web.de\
University of Passau

