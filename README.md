# DIZY Side-Channel Attack using Deep Learning

This project implements a deep learning-based side-channel attack on the DIZY stream cipher. It uses power traces captured from a ChipWhisperer setup to train a multi-head neural network that predicts intermediate values, which can then be used to recover the secret key.

## Usage

The project is controlled via a command-line interface (CLI) with the following subcommands:


### download

Downloads and decompresses the power traces dataset.

```
python main.py download
```

**Note:** The dataset is hosted on Google Drive and is publicly available. The download script uses the dataset URL specified in the configuration file. The current dataset file ID is listed in the configuration file template, `config/config.py.template`.

### preprocess

Preprocesses the raw data from a ChipWhisperer project.

```
python main.py preprocess [--proj-name PROJECT_NAME] [--variable-key] [--analyze-labels] [--plot-traces]
```

- `--proj-name`: Name of the ChipWhisperer project directory (default: "FIXED_IV_RANDOM_STATE_KEY_0")
- `--variable-key`: Process all raw ChipWhisperer projects with variable secret keys
- `--analyze-labels`: Analyze and log the distribution of labels
- `--plot-traces`: Plot sample power traces

### train

Trains the deep learning model.

```
python main.py train [--model-type default] [--variable-key]
```

- `--variable-key`: Train model on a variable-key dataset

Currently, only the "default" model type is implemented, which trains a multi-head model for all 32 groups.

### evaluate

Evaluates the most recently trained model (based on the timestamp of the model directory) on the test dataset.

```
python main.py evaluate [--models model-0-timestamp model-1-timestamp ] [--variable-key]
```

- `--variable-key`: Evaluate model on variable-key test dataset (This dataset uses a different key from training keys)
- `--models`: Run comparative evaluation for two models simultaneously

This will compute and save various performance metrics and plots in the `results/evaluation/<timestamp>/` directory.

### analyze

Runs key convergence analysis using the most recently trained model to assess how well the model can recover key bits or bytes with increasing number of traces.

```
python main.py analyze [--models model-0-timestamp model-1-timestamp ][--variable-key]
```

- `--variable-key`: Run analysis on variable-key test dataset (This dataset uses a different key from training keys)
- `--models`: Run comparative convergence analysis on two models simultaneously

The analysis results and plots are saved in the `results/analysis/<timestamp>/` directory.

## Requirements

- Python 3.x
- PyTorch
- NumPy
- Matplotlib
- Scikit-learn
- Pandas
- ChipWhisperer

You can install the required Python packages using:

```
pip install -r requirements.txt
```

## Project Overview

The attack targets the first round of the DIZY stream cipher. By predicting the 5-bit outputs of the S-boxes for each of the 32 groups in the intermediate state, we can recover information about the key bits.

The deep learning model is a multi-head neural network where each head corresponds to one of the 32 groups. The model is trained on power traces labeled with the true S-box outputs.

After training, the model can be used to predict the S-box outputs for new traces, and through key hypothesis testing, recover the key bits.

The analysis phase simulates the key recovery process by computing the rank of the correct key bits or bytes as the number of traces increases.
