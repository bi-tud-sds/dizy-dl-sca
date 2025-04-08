import numpy as np

def compute_norm_params(power_traces):
    """Compute mean and standard deviation for each sample point across all traces.
    
    Args:
        power_traces (np.ndarray): Array of shape (n_traces, 150)
    
    Returns:
        tuple: (mean, std), each of shape (150,)
    """
    mean = np.mean(power_traces, axis=0)
    std = np.std(power_traces, axis=0)
    std = np.where(std == 0, 1e-8, std)  # Avoid division by zero
    return mean, std

def normalize(power_traces, mean, std):
    """Normalize power traces using given mean and standard deviation.
    
    Args:
        power_traces (np.ndarray): Array of shape (n_traces, 150)
        mean (np.ndarray): Array of shape (150,)
        std (np.ndarray): Array of shape (150,)
    
    Returns:
        np.ndarray: Normalized traces of shape (n_traces, 150)
    """
    return (power_traces - mean) / std