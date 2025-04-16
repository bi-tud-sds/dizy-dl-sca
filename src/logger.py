import logging
from datetime import datetime
import os
import sys

def setup_logger(log_dir, task_name):
    """Set up a logger with a timestamped log file and console output."""
    # Create timestamp and log file path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{task_name}_{timestamp}.log")

    # Configure the logger
    logger = logging.getLogger(task_name)
    logger.setLevel(logging.INFO)
    if logger.handlers:  # Clear existing handlers to prevent duplicates
        logger.handlers.clear()

    # Define the log message format
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # Set up the FileHandler for logging to a file
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Set up the StreamHandler for logging to standard output (console)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # Prevent log messages from propagating to the root logger
    logger.propagate = False

    return logger