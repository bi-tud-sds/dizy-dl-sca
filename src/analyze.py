import numpy as np
import torch
import torch.nn as nn
import os
import json
import src.models.model as models  # Import module to access model classes dynamically
from src.utils import compute_norm_params, normalize
from config.config import DATA_PROCESSED_DIR
from src.dizy import Variant, gen_round_constants
from src.inverse_sbox import get_key_bits
import matplotlib.pyplot as plt
import math
import pandas as pd

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_model(model_type, model_path):
    """Load the pre-trained model based on model_type and model_path."""
    model_class = getattr(models, model_type)
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

def load_data(data_path):
    """Load power traces, keys, and initial states from the dataset."""
    data = np.load(data_path, allow_pickle=True)
    power_traces = data['power_trace']  # Shape: (n_traces, 150)
    keys = data['key']  # All traces share the same key
    initial_states = data['initial_state']  # Shape: (n_traces, 20)
    return power_traces, keys, initial_states

def run_inference(model, traces_tensor, batch_size=128):
    """Run batched inference on the model with the given traces."""
    n_traces = traces_tensor.shape[0]
    all_probs = []
    for i in range(0, n_traces, batch_size):
        batch_traces = traces_tensor[i:i+batch_size].to(device)
        with torch.no_grad():
            outputs = model(batch_traces)  # Shape: (batch_size, 32, 32)
            probs = torch.softmax(outputs, dim=2).cpu().numpy()  # Shape: (batch_size, 32, 32)
        all_probs.append(probs)
    return np.vstack(all_probs)  # Shape: (n_traces, 32, 32)

def compute_key_bits_probs(probs, initial_state, group_idx, round_constant, variant):
    """Compute key bits probabilities for a single group in a trace."""
    key_bits_probs = np.zeros(4)
    initial_state_int = int.from_bytes(initial_state, 'big')
    for group_val in range(32):
        key_bits = get_key_bits(group_val, initial_state_int, round_constant, group_idx, variant)
        key_bits_probs[key_bits] += probs[group_val]
    return key_bits_probs

def compute_all_log_key_bits_probs(all_probs, initial_states, round_constant, variant):
    """Compute log probabilities for all groups in all traces."""
    n_traces = all_probs.shape[0]
    n_groups = 32
    log_key_bits_probs = np.zeros((n_traces, n_groups, 4))
    for t in range(n_traces):
        for group_idx in range(n_groups):
            key_bits_probs = compute_key_bits_probs(all_probs[t, group_idx], initial_states[t], group_idx, round_constant, variant)
            log_key_bits_probs[t, group_idx] = np.log(key_bits_probs + 1e-10)  # Avoid log(0)
    return log_key_bits_probs

def compute_group_rank(log_probs, correct_key_bits):
    """Compute the rank of the correct key bits for a group."""
    sorted_indices = np.argsort(log_probs)[::-1]
    rank = np.where(sorted_indices == correct_key_bits)[0][0] + 1
    return rank

def estimate_traces_for_convergence(all_log_key_bits_probs, correct_key_bits, group_idx, n_traces_total, logger):
    """Estimate the number of traces required for the group to reach an average rank of 1."""
    STEP_SIZE = 50
    N_REPEATS = 5
    n_traces = STEP_SIZE
    while n_traces <= n_traces_total:
        ranks = []
        for _ in range(N_REPEATS):
            indices = np.random.choice(n_traces_total, n_traces, replace=False)
            log_probs = np.sum(all_log_key_bits_probs[indices, group_idx, :], axis=0)
            rank = compute_group_rank(log_probs, correct_key_bits[group_idx])
            ranks.append(rank)
        avg_rank = np.mean(ranks)
        if avg_rank == 1:
            logger.info(f"Group {group_idx} reached average rank 1 at {n_traces} traces")
            return n_traces
        n_traces += STEP_SIZE
    logger.warning(f"Group {group_idx} did not converge within {n_traces_total} traces")
    return None  # Should not occur for convergent groups, but included as a safeguard

def plot_group_convergence(n_traces_list, avg_ranks_list, save_path):
    """Plot convergence of each group's rank."""
    fig, axes = plt.subplots(4, 8, figsize=(24, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    for g in range(32):
        ax = axes[g]
        ax.plot(n_traces_list, avg_ranks_list[g], marker='o', linestyle='-', color='b')
        ax.set_title(f'Group {g}', fontsize=10)
        ax.set_xscale('log')
        ax.set_ylim(1, 4)
        ax.axhline(y=2.5, color='r', linestyle='--', label='Random Guessing')
        ax.grid(True)
    fig.text(0.5, 0.04, 'Number of Traces (log scale)', ha='center', va='center', fontsize=14)
    fig.text(0.06, 0.5, 'Average Rank', ha='center', va='center', rotation='vertical', fontsize=14)
    fig.suptitle('Convergence of 2-bit Key Groups', fontsize=16)
    plt.tight_layout(rect=[0.06, 0.04, 1, 0.96])
    plt.savefig(save_path, dpi=300)
    plt.close()

def run_bits_convergence(model_type, model_path, data_path, save_dir, logger):
    """Run key bits convergence analysis."""
    logger.info("Starting key bits convergence analysis")
    
    # Load model
    model = load_model(model_type, model_path)
    
    # Load data
    power_traces, keys, initial_states = load_data(data_path)
    n_traces_total = len(power_traces)
    
    # Extract the fixed key and its upper 64 bits
    correct_key = keys[0]
    upper_key = int.from_bytes(correct_key[:8], 'big')
    correct_key_bits = [(upper_key >> (62 - 2 * g)) & 0b11 for g in range(32)]
    
    # Normalize power traces
    mean, std = compute_norm_params(power_traces)
    power_traces_norm = normalize(power_traces, mean, std)
    traces_tensor = torch.tensor(power_traces_norm, dtype=torch.float32).unsqueeze(1)
    
    # DIZY parameters
    variant = Variant.DIZY_128
    round_constant = gen_round_constants()[0]
    
    # Run inference
    all_probs = run_inference(model, traces_tensor)
    
    # Compute log key bits probs
    all_log_key_bits_probs = compute_all_log_key_bits_probs(all_probs, initial_states, round_constant, variant)
    
    # Define trace list and repeats for initial convergence analysis
    n_traces_list = [1, 10, 50, 100, 500, 1000, 5000, 10000, 20000, 50000]
    n_repeats = 5
    
    # Compute average ranks for each group
    avg_ranks_list = [[] for _ in range(32)]
    for n_traces in n_traces_list:
        if n_traces > n_traces_total:
            for g in range(32):
                avg_ranks_list[g].append(np.nan)
            continue
        for g in range(32):
            ranks = []
            for _ in range(n_repeats):
                indices = np.random.choice(n_traces_total, n_traces, replace=False)
                log_probs = np.sum(all_log_key_bits_probs[indices, g, :], axis=0)
                rank = compute_group_rank(log_probs, correct_key_bits[g])
                ranks.append(rank)
            avg_rank = np.mean(ranks)
            avg_ranks_list[g].append(avg_rank)
            logger.info(f"Group {g}, {n_traces} traces, Avg Rank: {avg_rank:.2f}")
    
    # Plot convergence
    save_path = os.path.join(save_dir, 'group_convergence.png')
    plot_group_convergence(n_traces_list, avg_ranks_list, save_path)
    logger.info(f"Key bits convergence plot saved to {save_path}")

    # Analyze convergence: average rank must be 1 at n_traces = 10000, 20000, 50000
    converged_list = []
    target_indices = [7, 8, 9]  # Indices for 10000, 20000, 50000 in n_traces_list
    for g in range(32):
        avg_ranks = avg_ranks_list[g]
        if (n_traces_total >= 50000 and
            all(not np.isnan(avg_ranks[i]) and avg_ranks[i] == 1.0 for i in target_indices)):
            converged_list.append(1)
        else:
            converged_list.append(0)
    total_converged = sum(converged_list)

    # Estimate traces required for convergence for convergent groups
    traces_to_converge_list = [None] * 32
    for g in range(32):
        if converged_list[g]:
            logger.info(f"Estimating traces for convergence for group {g}...")
            traces_to_converge = estimate_traces_for_convergence(
                all_log_key_bits_probs, correct_key_bits, g, n_traces_total, logger
            )
            traces_to_converge_list[g] = traces_to_converge

    # Save results to CSV
    rows = []
    for g in range(32):
        rows.append({
            'group_number': g,
            'converged': converged_list[g],
            'traces_to_convergence': traces_to_converge_list[g],
            'total_converged': total_converged
        })
    df = pd.DataFrame(rows)[['group_number', 'converged', 'traces_to_convergence', 'total_converged']]
    csv_path = os.path.join(save_dir, 'convergence_results.csv')
    df.to_csv(csv_path, index=False)
    logger.info(f"Total number of converged groups: {total_converged}")
    logger.info(f"Convergence results saved to {csv_path}")

def compute_key_byte_log_probs(log_key_bits_probs_subset, groups):
    """Compute log probabilities for a key byte across a subset of traces."""
    n_traces = log_key_bits_probs_subset.shape[0]
    log_probs = np.zeros(256)
    for b in range(256):
        k3 = (b >> 6) & 3
        k2 = (b >> 4) & 3
        k1 = (b >> 2) & 3
        k0 = b & 3
        for t in range(n_traces):
            log_probs[b] += (
                log_key_bits_probs_subset[t, groups[0], k0] +
                log_key_bits_probs_subset[t, groups[1], k1] +
                log_key_bits_probs_subset[t, groups[2], k2] +
                log_key_bits_probs_subset[t, groups[3], k3]
            )
    return log_probs

def compute_byte_rank(log_probs, correct_byte):
    """Compute the rank of the correct key byte."""
    sorted_indices = np.argsort(log_probs)[::-1]
    rank = np.where(sorted_indices == correct_byte)[0][0] + 1
    return rank

def plot_byte_convergence(n_traces_list, avg_ranks_list, save_path):
    """Plot convergence of key byte ranks."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for byte_idx in range(8):
        ax = axes[byte_idx]
        ax.plot(n_traces_list, avg_ranks_list[byte_idx], marker='o', linestyle='-')
        ax.set_xscale('log')
        ax.set_title(f'Key Byte {byte_idx} (Bits {127 - 8*byte_idx}-{120 - 8*byte_idx})')
        ax.set_xlabel('Number of Traces (log scale)')
        ax.set_ylabel('Average Rank')
        ax.set_ylim(0, 256)
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def run_bytes_convergence(model_type, model_path, data_path, save_dir, logger):
    """Run key bytes convergence analysis."""
    logger.info("Starting key bytes convergence analysis")
    
    # Load model
    model = load_model(model_type, model_path)
    
    # Load data
    power_traces, keys, initial_states = load_data(data_path)
    n_traces_total = len(power_traces)
    
    # Extract the fixed key and its bytes
    correct_key = keys[0]
    correct_key_bytes = np.frombuffer(correct_key, dtype=np.uint8)[:8]
    
    # Normalize power traces
    mean, std = compute_norm_params(power_traces)
    power_traces_norm = normalize(power_traces, mean, std)
    traces_tensor = torch.tensor(power_traces_norm, dtype=torch.float32).unsqueeze(1)
    
    # DIZY parameters
    variant = Variant.DIZY_128
    round_constant = gen_round_constants()[0]
    
    # Run inference
    all_probs = run_inference(model, traces_tensor)
    
    # Compute log key bits probs
    all_log_key_bits_probs = compute_all_log_key_bits_probs(all_probs, initial_states, round_constant, variant)
    
    # Define trace list and repeats
    n_traces_list = [1, 10, 50, 100, 500, 1000, 5000, 10000, 20000, 50000]
    n_repeats = 5
    
    # Compute average ranks for each byte
    avg_ranks_list = [[] for _ in range(8)]
    for byte_idx in range(8):
        groups = list(range(4 * byte_idx, 4 * (byte_idx + 1)))
        for n_traces in n_traces_list:
            if n_traces > n_traces_total:
                avg_ranks_list[byte_idx].append(np.nan)
                continue
            ranks = []
            for _ in range(n_repeats):
                indices = np.random.choice(n_traces_total, n_traces, replace=False)
                log_key_bits_probs_subset = all_log_key_bits_probs[indices]
                log_probs = compute_key_byte_log_probs(log_key_bits_probs_subset, groups)
                correct_byte = correct_key_bytes[byte_idx]
                rank = compute_byte_rank(log_probs, correct_byte)
                ranks.append(rank)
            avg_rank = np.mean(ranks)
            avg_ranks_list[byte_idx].append(avg_rank)
            logger.info(f"Byte {byte_idx}, {n_traces} traces, Avg Rank: {avg_rank:.2f}")
    
    # Plot and save
    save_path = os.path.join(save_dir, 'key_byte_convergence.png')
    plot_byte_convergence(n_traces_list, avg_ranks_list, save_path)
    logger.info(f"Key bytes convergence plot saved to {save_path}")

def run_analysis(latest_model_dir, analysis_type, variable_key, logger):
    """Orchestrate the key convergence analysis and save results."""
    timestamp = os.path.basename(latest_model_dir)
    results_dir = os.path.join('results', 'analysis', timestamp)
    os.makedirs(results_dir, exist_ok=True)

    # Load metadata to determine model type
    metadata_path = os.path.join(latest_model_dir, 'metadata.json')
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        model_type = metadata['model']
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        logger.error(f"Error loading metadata from {metadata_path}: {e}")
        return

    # Set correct model_path based on model_type
    if model_type == "MultiHeadModel":
        model_path = os.path.join(latest_model_dir, 'best_fine_tuned_model.pth')
    elif model_type == "SeparateNetworksModel":
        model_path = os.path.join(latest_model_dir, 'best_model.pth')
    else:
        logger.error(f"Unknown model type: {model_type}")
        return

    # Check if the model file exists
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        return

    # Set data path based on variable_key
    if variable_key:
        data_path = os.path.join(DATA_PROCESSED_DIR, 'extended_data_9.npy')
    else:
        data_path = os.path.join(DATA_PROCESSED_DIR, 'extended_data.npy')

    # Run the selected analysis types
    if analysis_type in ["bits", "both"]:
        logger.info("Running key bits convergence analysis")
        run_bits_convergence(model_type, model_path, data_path, results_dir, logger)
    if analysis_type in ["bytes", "both"]:
        logger.info("Running key bytes convergence analysis")
        run_bytes_convergence(model_type, model_path, data_path, results_dir, logger)
    logger.info(f"Key convergence analysis completed. Results saved in {results_dir}")