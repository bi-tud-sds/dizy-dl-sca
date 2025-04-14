import numpy as np
import torch
from model import DizyModel
from utils import compute_norm_params, normalize
from config import FINE_TUNED_MODEL_SAVE_PATH, DATA_PATH
from inverse_sbox import get_key_bits, gen_round_constants, Variant
import matplotlib.pyplot as plt

# Set device for computation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the pre-trained model
model = DizyModel().to(device)
model.load_state_dict(torch.load(FINE_TUNED_MODEL_SAVE_PATH))
model.eval()

# Load the dataset with a fixed key
data = np.load(DATA_PATH, allow_pickle=True)
power_traces = data['power_trace']  # Shape: (n_traces, 150)
keys = data['key']  # All traces share the same key
initial_states = data['initial_state']  # Shape: (n_traces, 20)
n_traces_total = len(power_traces)

# Extract the fixed key and its upper 64 bits
correct_key = keys[0]  # Fixed key across all traces
upper_key = int.from_bytes(correct_key[:8], 'big')  # Upper 64 bits as integer

# Compute the correct 2-bit key parts for each group
n_groups = 32  # 32 groups for 64 bits (2 bits each)
correct_key_bits = [(upper_key >> (62 - 2 * g)) & 0b11 for g in range(n_groups)]

# Normalize power traces
mean, std = compute_norm_params(power_traces)
power_traces_norm = normalize(power_traces, mean, std)
traces_tensor = torch.tensor(power_traces_norm, dtype=torch.float32).unsqueeze(1)  # Shape: (n_traces, 1, 150)

# DIZY parameters
variant = Variant.DIZY_128
round_constant = gen_round_constants()[0]

# Batched inference to handle large datasets
def run_inference(traces, batch_size=128):
    n_traces = traces.shape[0]
    all_probs = []
    for i in range(0, n_traces, batch_size):
        batch_traces = traces[i:i + batch_size].to(device)
        with torch.no_grad():
            outputs = model(batch_traces)  # Shape: (batch_size, 32, 32)
            probs = torch.softmax(outputs, dim=2).cpu().numpy()  # Shape: (batch_size, 32, 32)
        all_probs.append(probs)
    return np.vstack(all_probs)  # Shape: (n_traces, 32, 32)

# Compute key bits probabilities for all traces and groups
def compute_all_key_bits_probs(all_probs, initial_states):
    all_key_bits_probs = np.zeros((n_traces_total, n_groups, 4))
    for t in range(n_traces_total):
        initial_state_int = int.from_bytes(initial_states[t], 'big')
        for g in range(n_groups):
            key_bits_for_val = np.array([get_key_bits(val, initial_state_int, round_constant, g, variant) 
                                         for val in range(32)])
            all_key_bits_probs[t, g] = np.bincount(key_bits_for_val, weights=all_probs[t, g], minlength=4)
    return all_key_bits_probs  # Shape: (n_traces, 32, 4)

# Compute the rank of the correct key bits for a group
def compute_group_rank(log_probs, correct_key_bits):
    sorted_indices = np.argsort(log_probs)[::-1]  # Descending order
    rank = np.where(sorted_indices == correct_key_bits)[0][0] + 1  # Rank starts at 1
    return rank

# Plot convergence of each group's rank
def plot_group_convergence(n_traces_list, n_repeats=5):
    # Run inference and precompute probabilities
    all_probs = run_inference(traces_tensor, batch_size=128)
    all_key_bits_probs = compute_all_key_bits_probs(all_probs, initial_states)

    # Create a 4x8 grid of subplots
    fig, axes = plt.subplots(4, 8, figsize=(24, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for g in range(n_groups):
        ax = axes[g]
        avg_ranks = []
        for n_traces in n_traces_list:
            if n_traces > n_traces_total:
                avg_ranks.append(np.nan)
                continue
            ranks = []
            for _ in range(n_repeats):
                # Randomly select traces
                indices = np.random.choice(n_traces_total, n_traces, replace=False)
                key_bits_probs_subset = all_key_bits_probs[indices, g, :]  # Shape: (n_traces, 4)
                # Accumulate log probabilities, adding small epsilon to avoid log(0)
                log_probs = np.sum(np.log(key_bits_probs_subset + 1e-10), axis=0)
                rank = compute_group_rank(log_probs, correct_key_bits[g])
                ranks.append(rank)
            avg_rank = np.mean(ranks)
            avg_ranks.append(avg_rank)
            print(f"Group {g}, {n_traces} traces, Avg Rank: {avg_rank:.2f}")

        # Plot the convergence
        ax.plot(n_traces_list, avg_ranks, marker='o', linestyle='-', color='b')
        ax.set_title(f'Group {g}', fontsize=10)
        ax.set_xscale('log')  # Log scale for number of traces
        ax.set_ylim(1, 4)  # Ranks range from 1 to 4
        ax.axhline(y=2.5, color='r', linestyle='--', label='Random Guessing')
        ax.grid(True)

    # Add common labels and title
    fig.text(0.5, 0.04, 'Number of Traces (log scale)', ha='center', va='center', fontsize=14)
    fig.text(0.06, 0.5, 'Average Rank', ha='center', va='center', rotation='vertical', fontsize=14)
    fig.suptitle('Convergence of 2-bit Key Groups', fontsize=16)
    plt.tight_layout(rect=[0.06, 0.04, 1, 0.96])
    plt.savefig('group_convergence.png', dpi=300)
    plt.show()

# Execute the analysis
n_traces_list = [1, 10, 50, 100, 500, 1000, 5000, 10000, 20000, 50000]
plot_group_convergence(n_traces_list)