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

# Extract the fixed key
correct_key = keys[0]
correct_key_bytes = np.frombuffer(correct_key, dtype=np.uint8)[:8]  # Upper 64 bits

# Normalize power traces
mean, std = compute_norm_params(power_traces)
power_traces_norm = normalize(power_traces, mean, std)
traces_tensor = torch.tensor(power_traces_norm, dtype=torch.float32).unsqueeze(1)  # Shape: (n_traces, 1, 150)

# DIZY parameters
variant = Variant.DIZY_128
round_constant = gen_round_constants()[0]
n_groups = 32

# Batched inference to handle large datasets
def run_inference(traces, batch_size=128):
    n_traces = traces.shape[0]
    all_probs = []
    for i in range(0, n_traces, batch_size):
        batch_traces = traces[i:i+batch_size].to(device)
        with torch.no_grad():
            outputs = model(batch_traces)  # Shape: (batch_size, 32, 32)
            probs = torch.softmax(outputs, dim=2).cpu().numpy()  # Shape: (batch_size, 32, 32)
        all_probs.append(probs)
    return np.vstack(all_probs)  # Shape: (n_traces, 32, 32)

# Compute key bits probabilities for a single group in a trace
def compute_key_bits_probs(probs, initial_state, group_idx):
    key_bits_probs = np.zeros(4)
    initial_state_int = int.from_bytes(initial_state, 'big')
    for group_val in range(32):
        key_bits = get_key_bits(group_val, initial_state_int, round_constant, group_idx, variant)
        key_bits_probs[key_bits] += probs[group_val]
    return key_bits_probs

# Compute log probabilities for all groups in all traces
def compute_all_log_key_bits_probs(all_probs, initial_states):
    log_key_bits_probs = np.zeros((n_traces_total, n_groups, 4))
    for t in range(n_traces_total):
        for group_idx in range(n_groups):
            key_bits_probs = compute_key_bits_probs(all_probs[t, group_idx], initial_states[t], group_idx)
            log_key_bits_probs[t, group_idx] = np.log(key_bits_probs + 1e-10)  # Avoid log(0)
    return log_key_bits_probs

# Accumulate log probabilities for a key byte across a subset of traces
def compute_key_byte_log_probs(log_key_bits_probs_subset, groups):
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

# Compute the rank of the correct key byte
def compute_rank(log_probs, correct_byte):
    sorted_indices = np.argsort(log_probs)[::-1]
    rank = np.where(sorted_indices == correct_byte)[0][0] + 1
    return rank

# Plot convergence of key byte ranks
def plot_key_byte_convergence(n_traces_list, n_repeats=5):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    all_probs = run_inference(traces_tensor, batch_size=128)  # Batched inference
    all_log_key_bits_probs = compute_all_log_key_bits_probs(all_probs, initial_states)  # Precompute log probs

    for byte_idx in range(8):
        ax = axes[byte_idx]
        groups = list(range(4 * byte_idx, 4 * (byte_idx + 1)))
        avg_ranks = []

        for n_traces in n_traces_list:
            if n_traces > n_traces_total:
                avg_ranks.append(np.nan)
                continue
            ranks = []
            repeats = 1 if n_traces > 1000 else n_repeats  # Reduce repeats for large trace counts
            for _ in range(repeats):
                indices = np.random.choice(n_traces_total, n_traces, replace=False)
                log_key_bits_probs_subset = all_log_key_bits_probs[indices]
                log_probs = compute_key_byte_log_probs(log_key_bits_probs_subset, groups)
                correct_byte = correct_key_bytes[byte_idx]
                rank = compute_rank(log_probs, correct_byte)
                ranks.append(rank)
            avg_rank = np.mean(ranks)
            avg_ranks.append(avg_rank)
            print(f"Byte {byte_idx}, {n_traces} traces, Avg Rank: {avg_rank:.2f}")

        # Plot with log scale on x-axis
        ax.plot(n_traces_list, avg_ranks, marker='o', linestyle='-')
        ax.set_xscale('log')
        ax.set_title(f'Key Byte {byte_idx} (Bits {127 - 8*byte_idx}-{120 - 8*byte_idx})')
        ax.set_xlabel('Number of Traces (log scale)')
        ax.set_ylabel('Average Rank')
        ax.set_ylim(0, 256)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig('key_byte_convergence_large.png')
    plt.show()

# Execute the analysis
n_traces_list = [1, 10, 50, 100, 500, 1000, 5000, 10000, 20000, 50000, 100000]
plot_key_byte_convergence(n_traces_list)