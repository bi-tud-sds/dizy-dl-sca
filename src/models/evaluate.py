import torch
import torch.nn as nn
from model import DizyModel
from data_loader import get_dataloaders
from config import MODEL_SAVE_PATH
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np
import seaborn as sns
import pandas as pd
import pickle

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
_, _, test_loader = get_dataloaders()

# Initialize model and load best weights
model = DizyModel().to(device)
model.load_state_dict(torch.load(MODEL_SAVE_PATH))
model.eval()

# Function to compute predictions and targets
def compute_metrics(model, dataloader):
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for power_traces, targets in dataloader:
            power_traces, targets = power_traces.to(device), targets.to(device)
            outputs = model(power_traces)  # Shape: (batch_size, 32, 32)
            preds = torch.argmax(outputs, dim=2)  # Shape: (batch_size, 32)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    all_preds = np.concatenate(all_preds, axis=0)  # Shape: (n_samples, 32)
    all_targets = np.concatenate(all_targets, axis=0)  # Shape: (n_samples, 32)
    return all_preds, all_targets

# Compute predictions and targets on test set
preds, targets = compute_metrics(model, test_loader)

# Compute per-head metrics
per_head_metrics = []
for head in range(32):
    head_preds = preds[:, head]
    head_targets = targets[:, head]
    accuracy = accuracy_score(head_targets, head_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(head_targets, head_preds, average='macro', zero_division=0)
    per_head_metrics.append({
        'Head': head,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })

# Create a DataFrame for per-head metrics
per_head_df = pd.DataFrame(per_head_metrics)
print("\nPer-Head Performance Metrics on Test Dataset:")
print(per_head_df.to_string(index=False))

# Plot accuracy per head with random guessing baseline
plt.figure(figsize=(12, 6))
plt.bar(per_head_df['Head'], per_head_df['Accuracy'])
plt.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
plt.xlabel('Head')
plt.ylabel('Accuracy')
plt.title('Accuracy per Head')
plt.xticks(range(32))
plt.legend()
plt.grid(True)
plt.savefig('accuracy_per_head.png')
plt.close()

# Plot F1-Score per head
plt.figure(figsize=(12, 6))
plt.bar(per_head_df['Head'], per_head_df['F1-Score'])
plt.xlabel('Head')
plt.ylabel('F1-Score')
plt.title('F1-Score per Head')
plt.xticks(range(32))
plt.grid(True)
plt.savefig('f1_per_head.png')
plt.close()

# Aggregate metrics across all heads
preds_flat = preds.flatten()
targets_flat = targets.flatten()
accuracy = accuracy_score(targets_flat, preds_flat)
precision, recall, f1, _ = precision_recall_fscore_support(targets_flat, preds_flat, average='macro')
metrics_data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    'Value': [f"{accuracy:.4f}", f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"]
}
metrics_df = pd.DataFrame(metrics_data)
print("\nAggregated Performance Metrics on Test Dataset:")
print(metrics_df.to_string(index=False))

# Plot Training and Validation Loss
try:
    with open('train_loss_history.pkl', 'rb') as f:
        train_loss_history = pickle.load(f)
    with open('val_loss_history.pkl', 'rb') as f:
        val_loss_history = pickle.load(f)
    if train_loss_history and val_loss_history:
        plt.figure(figsize=(10, 6))
        plt.plot(train_loss_history, label='Training Loss')
        plt.plot(val_loss_history, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss Over Epochs')
        plt.legend()
        plt.grid(True)
        plt.savefig('loss_plot.png')
        plt.close()
    else:
        print("\nLoss history not available.")
except FileNotFoundError:
    print("\nLoss history files not found. Ensure training has been run and histories are saved.")

# Plot Validation Accuracy (overall) with random guessing baseline
try:
    with open('val_accuracy_history.pkl', 'rb') as f:
        val_accuracy_history = pickle.load(f)
    if val_accuracy_history:
        plt.figure(figsize=(10, 6))
        plt.plot(val_accuracy_history, label='Validation Accuracy')
        plt.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Overall Validation Accuracy Over Epochs')
        plt.legend()
        plt.grid(True)
        plt.savefig('accuracy_plot.png')
        plt.close()
    else:
        print("\nAccuracy history not available.")
except FileNotFoundError:
    print("\nAccuracy history file not found. Ensure training has been run and history is saved.")

# Plot Per-Head Validation Accuracy Evolution with random guessing baseline
try:
    with open('val_accuracy_per_head_history.pkl', 'rb') as f:
        val_accuracy_per_head_history = pickle.load(f)
    if val_accuracy_per_head_history:
        num_epochs = len(val_accuracy_per_head_history)
        num_heads = len(val_accuracy_per_head_history[0])
        epochs = range(1, num_epochs + 1)
        plt.figure(figsize=(14, 8))
        for head in range(num_heads):
            head_accuracy = [epoch_data[head] for epoch_data in val_accuracy_per_head_history]
            plt.plot(epochs, head_accuracy, label=f'Head {head}')
        plt.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Validation Accuracy per Head Over Epochs')
        plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=2)
        plt.grid(True)
        plt.savefig('accuracy_per_head_evolution.png', bbox_inches='tight')
        plt.close()
    else:
        print("\nPer-head accuracy history not available.")
except FileNotFoundError:
    print("\nPer-head accuracy history file not found. Ensure training has been run and history is saved.")

# Plot Per-Head Validation Accuracy Evolution in subplots
try:
    with open('val_accuracy_per_head_history.pkl', 'rb') as f:
        val_accuracy_per_head_history = pickle.load(f)
    if val_accuracy_per_head_history:
        num_epochs = len(val_accuracy_per_head_history)
        num_heads = len(val_accuracy_per_head_history[0])
        epochs = range(1, num_epochs + 1)

        # Create a 4x8 grid of subplots
        fig, axes = plt.subplots(4, 8, figsize=(20, 12), sharex=True, sharey=True)
        fig.suptitle('Validation Accuracy per Head Over Epochs', fontsize=16)

        for head in range(num_heads):
            row = head // 8
            col = head % 8
            ax = axes[row, col]
            head_accuracy = [epoch_data[head] for epoch_data in val_accuracy_per_head_history]
            ax.plot(epochs, head_accuracy, label=f'Head {head}')
            ax.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
            ax.set_title(f'Head {head}', fontsize=10)
            ax.grid(True)

        # Set common labels
        for ax in axes[-1, :]:
            ax.set_xlabel('Epoch')
        for ax in axes[:, 0]:
            ax.set_ylabel('Accuracy')

        # Add a single legend for the entire figure
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right')

        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit suptitle
        plt.savefig('accuracy_per_head_evolution_subplotsp.png')
        plt.close()
    else:
        print("\nPer-head accuracy history not available.")
except FileNotFoundError:
    print("\nPer-head accuracy history file not found. Ensure training has been run and history is saved.")

print("\nEvaluation complete. Check saved plots: accuracy_per_head.png, f1_per_head.png, loss_plot.png, accuracy_plot.png, accuracy_per_head_evolution.png")