import os
import random
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from config.config import RESULTS_DIR

def plot(data_path, logger, sample_size=10):
    # Load the structured array from the file
    data = np.load(data_path)

    # Extract power traces from the structured array and convert from Volts to mV
    # Each power trace is stored under the "power_trace" field.
    power_traces = data['power_trace']  # shape (n_traces, 150)
    power_traces_mv = power_traces * 1000  # convert volts to millivolts

    # -----------------------------
    # Plot 1: A single random power trace in black
    # -----------------------------
    # Choose a random index
    idx_single = random.randint(0, len(power_traces_mv) - 1)
    trace_single = power_traces_mv[idx_single]

    plt.figure(figsize=(10, 6))
    plt.plot(trace_single, color='black', linestyle='-', marker=None)
    plt.xlabel("Sample")
    plt.ylabel("Voltage (mV)")
    plt.title("Random Power Trace")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    single_plot_path = os.path.join(RESULTS_DIR, 'preprocessing', f'{timestamp}_sample_power_trace.png')
    logger.info(f"Saving single power trace plot to {single_plot_path}")
    plt.savefig(single_plot_path)
    plt.close()

    # -----------------------------
    # Plot 2: Random power traces on the same graph with different colors
    # -----------------------------
    # Choose sample_size random, non-repeating indices
    indices = np.random.choice(len(power_traces_mv), size=sample_size, replace=False)

    plt.figure(figsize=(10, 6))
    # Use the tab10 colormap for a palette of 10 distinct colors
    color_palette = plt.get_cmap("tab10")
    for i, idx in enumerate(indices):
        trace = power_traces_mv[idx]
        plt.plot(trace, color=color_palette(i), linestyle='-', marker=None, label=f'Trace {idx}')

    plt.xlabel("Sample")
    plt.ylabel("Voltage (mV)")
    plt.title(f"{sample_size} Random Power Traces")
    plt.legend()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    multiple_plot_path = os.path.join(RESULTS_DIR, 'preprocessing', f'{timestamp}_mult_power_traces_sample.png')
    logger.info(f"Saving multiple power traces plot to {multiple_plot_path}")
    plt.savefig(multiple_plot_path)
    plt.close()