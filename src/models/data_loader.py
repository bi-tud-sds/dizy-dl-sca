import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader
from src.utils import compute_norm_params, normalize
from config.config import BATCH_SIZE
import os

def load_data(data_path):
    """Load power traces and targets from the dataset."""
    data = np.load(data_path, allow_pickle=True)
    power_traces = data['power_trace']  # Shape: (n_traces, 150)
    targets = np.stack([data[f'sbox_out_grp{i}'] for i in range(32)], axis=1)  # Shape: (n_traces, 32)
    return power_traces, targets

def split_data(power_traces, targets, train_size=0.8, val_size=0.1, test_size=0.1):
    """Split data into training, validation, and test sets."""
    assert train_size + val_size + test_size == 1.0, "Split sizes must sum to 1."
    # First split into train and temp (80% train, 20% temp)
    power_traces_train, power_traces_temp, targets_train, targets_temp = train_test_split(
        power_traces, targets, train_size=train_size, random_state=42
    )
    # Then split temp into val and test (50% each of temp, so 10% of total each)
    val_size_rel = val_size / (val_size + test_size)
    power_traces_val, power_traces_test, targets_val, targets_test = train_test_split(
        power_traces_temp, targets_temp, train_size=val_size_rel, random_state=42
    )
    return (power_traces_train, targets_train), (power_traces_val, targets_val), (power_traces_test, targets_test)

def create_datasets(power_traces_train, targets_train, power_traces_val, targets_val, power_traces_test, targets_test):
    """Normalize power traces and create PyTorch datasets."""
    # Compute normalization parameters from training set
    mean, std = compute_norm_params(power_traces_train)
    # Normalize all sets using training set statistics
    power_traces_train_norm = normalize(power_traces_train, mean, std)
    power_traces_val_norm = normalize(power_traces_val, mean, std)
    power_traces_test_norm = normalize(power_traces_test, mean, std)
    # Convert to PyTorch tensors, adding channel dimension for CNN
    power_traces_train_tensor = torch.tensor(power_traces_train_norm, dtype=torch.float32).unsqueeze(1)  # Shape: (n_train, 1, 150)
    targets_train_tensor = torch.tensor(targets_train, dtype=torch.long)  # Shape: (n_train, 32)
    power_traces_val_tensor = torch.tensor(power_traces_val_norm, dtype=torch.float32).unsqueeze(1)  # Shape: (n_val, 1, 150)
    targets_val_tensor = torch.tensor(targets_val, dtype=torch.long)  # Shape: (n_val, 32)
    power_traces_test_tensor = torch.tensor(power_traces_test_norm, dtype=torch.float32).unsqueeze(1)  # Shape: (n_test, 1, 150)
    targets_test_tensor = torch.tensor(targets_test, dtype=torch.long)  # Shape: (n_test, 32)
    # Create datasets
    train_dataset = TensorDataset(power_traces_train_tensor, targets_train_tensor)
    val_dataset = TensorDataset(power_traces_val_tensor, targets_val_tensor)
    test_dataset = TensorDataset(power_traces_test_tensor, targets_test_tensor)
    return train_dataset, val_dataset, test_dataset

def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=BATCH_SIZE):
    """Create PyTorch DataLoader objects."""
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

def get_dataloaders(data_dir, variable_key=False):
    """Main function to get training, validation, and test dataloaders."""
    if variable_key:
        # Load training data from multiple files
        train_power_traces = []
        train_targets = []
        for i in range(8):
            file_path = os.path.join(data_dir, f'extended_data_{i}.npy')
            power_traces, targets = load_data(file_path)
            train_power_traces.append(power_traces)
            train_targets.append(targets)
        train_power_traces = np.concatenate(train_power_traces, axis=0)
        train_targets = np.concatenate(train_targets, axis=0)

        # Load validation data
        val_file = os.path.join(data_dir, 'extended_data_8.npy')
        val_power_traces, val_targets = load_data(val_file)

        # Load test/analysis data
        test_file = os.path.join(data_dir, 'extended_data_9.npy')
        test_power_traces, test_targets = load_data(test_file)
    else:
        # Load training and validation data
        data_path = os.path.join(data_dir, 'extended_data.npy')
        power_traces, targets = load_data(data_path)
        train_power_traces, val_power_traces, train_targets, val_targets = train_test_split(
            power_traces, targets, train_size=0.9, random_state=42
        )

        # Load test/analysis data
        data_path = os.path.join(data_dir, 'extended_analysis_data.npy')
        test_power_traces, test_targets = load_data(data_path)

    # Create datasets
    train_dataset, val_dataset, test_dataset = create_datasets(
        train_power_traces, train_targets,
        val_power_traces, val_targets,
        test_power_traces, test_targets
    )

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(train_dataset, val_dataset, test_dataset)

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Example usage
    # Note: This requires a valid data_dir and variable_key argument to run properly
    # train_loader, val_loader, test_loader = get_dataloaders("/path/to/data", variable_key=False)
    pass