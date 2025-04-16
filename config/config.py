import os

# Directory paths
ROOT_DIR = os.path.dirname(os.path.dirname(__file__))  # Root of the project
DATA_RAW_DIR = os.path.join(ROOT_DIR, 'data', 'raw')
DATA_PROCESSED_DIR = os.path.join(ROOT_DIR, 'data', 'processed')
LOG_DIR = os.path.join(ROOT_DIR, 'log')
MODELS_DIR = os.path.join(ROOT_DIR, 'models')
RESULTS_DIR = os.path.join(ROOT_DIR, 'results')

# Default hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
FINE_TUNE_LR = 0.00001
NUM_EPOCHS = 100
FINE_TUNE_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5
FINE_TUNE_EARLY_STOPPING_PATIENCE = 10

# Model save prefixes
MODEL_SAVE_PREFIX = 'model_'  # For default multi-head model
SEPARATE_MODEL_SAVE_PREFIX = 'separate_'  # For separate models