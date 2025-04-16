import os
import numpy as np
import matplotlib.pyplot as plt
from config.config import RESULTS_DIR
from datetime import datetime

def analyze(data_path, logger, sample_size=10000):
    """
    Analyzes and plots the distribution of each label column (sbox_out_grp0 to sbox_out_grp31)
    from the dataset to check for uniformity.

    Args:
        data_path (str): Path to the dataset file (default: 'extended_data.npy').
        sample_size (int): Number of traces to sample for analysis (default: 10000).
    """
    # Load the dataset
    data = np.load(data_path)

    # Get the total number of traces
    n_traces = data.shape[0]
    logger.info(f"Total number of traces in the dataset: {n_traces}")

    # Ensure the sample size does not exceed the dataset size
    sample_size = min(sample_size, n_traces)

    # Randomly sample indices for the specified sample size
    indices = np.random.choice(n_traces, sample_size, replace=False)

    # Extract the sampled data
    sample = data[indices]

    # Create a 4x8 grid of subplots for the 32 labels
    fig, axes = plt.subplots(4, 8, figsize=(24, 16), sharex=True, sharey=True)

    # Calculate the expected count for a uniform distribution
    expected_count = sample_size / 32
    logger.info(f"Expected frequency per value (uniform distribution): {expected_count:.2f}")

    # Loop over each label column
    for i in range(32):
        row = i // 8
        col = i % 8
        ax = axes[row, col]

        # Get the label name
        label_name = f'sbox_out_grp{i}'

        # Extract the values for this label from the sample
        values = sample[label_name]

        # Ensure values are within the expected range (0 to 31)
        assert np.all((values >= 0) & (values <= 31)), f"Values out of range in {label_name}"

        # Compute the frequency counts for each possible value (0 to 31)
        counts = np.bincount(values, minlength=32)

        # Plot the bar chart
        ax.bar(np.arange(32), counts)

        # Add a horizontal line for the expected uniform distribution
        ax.axhline(y=expected_count, color='r', linestyle='--', label='Uniform')

        # Set the title for the subplot
        ax.set_title(f'Group {i}', fontsize=10)
        ax.label_outer()  # Only show outer labels to reduce clutter

    # Set common x and y labels
    fig.text(0.5, 0.04, 'Value (0 to 31)', ha='center', fontsize=14)
    fig.text(0.04, 0.5, 'Frequency', va='center', rotation='vertical', fontsize=14)

    # Add a super title for the entire figure
    plt.suptitle(f'Distribution of S-box Output Groups (Sample Size: {sample_size})', fontsize=16)

    # Add a legend to the first subplot
    axes[0, 0].legend()

    # Adjust the layout to prevent overlapping
    plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])

    # Save the figure to a file
    directory_name = 'preprocessing'
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(RESULTS_DIR, directory_name), exist_ok=True)
    output_file = os.path.join(RESULTS_DIR, directory_name, f'{timestamp}_label_distributions.png')
    plt.savefig(output_file, dpi=300)
    logger.info(f"Plot saved to '{output_file}'")

    # Close the figure to free memory
    plt.close()