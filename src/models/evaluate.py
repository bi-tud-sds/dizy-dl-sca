import os
import torch
import torch.nn as nn
import src.models.model as models
from src.models.data_loader import get_dataloaders
from src.utils import get_latest_model_dir
from config.config import DATA_PROCESSED_DIR
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np
import seaborn as sns
import pandas as pd
import pickle
import json

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# Function to evaluate and plot for a given model
def evaluate_model(model_type, model_path, test_loader, save_dir):
    # Dynamically load the model based on model_type
    model_class = getattr(models, model_type)
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Compute predictions and targets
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
    
    # Create and save a DataFrame for per-head metrics
    per_head_df = pd.DataFrame(per_head_metrics)
    print(f"\nPer-Head Performance Metrics on Test Dataset:")
    print(per_head_df.to_string(index=False))
    per_head_df.to_csv(os.path.join(save_dir, 'per_head_metrics.csv'), index=False)  # Save per-head metrics to CSV
    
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
    plt.savefig(os.path.join(save_dir, 'accuracy_per_head.png'))
    plt.close()

    # Plot F1-Score per head
    plt.figure(figsize=(12, 6))
    plt.bar(per_head_df['Head'], per_head_df['F1-Score'])
    plt.xlabel('Head')
    plt.ylabel('F1-Score')
    plt.title('F1-Score per Head')
    plt.xticks(range(32))
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'f1_per_head.png'))
    plt.close()

    # Aggregate metrics
    preds_flat = preds.flatten()
    targets_flat = targets.flatten()
    accuracy = accuracy_score(targets_flat, preds_flat)
    precision, recall, f1, _ = precision_recall_fscore_support(targets_flat, preds_flat, average='macro')
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Value': [f"{accuracy:.4f}", f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"]
    }
    metrics_df = pd.DataFrame(metrics_data)
    print(f"\nAggregated Performance Metrics on Test Dataset:")
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(os.path.join(save_dir, 'metrics.csv'), index=False)

# Function to plot accuracy evolution for backbone training and fine-tuning
def plot_accuracy_evolution(model_dir, save_dir):
    # Plot backbone training accuracy evolution
    try:
        with open(os.path.join(model_dir, 'val_accuracy_per_head_history.pkl'), 'rb') as f:
            val_accuracy_per_head_history = pickle.load(f)
        if val_accuracy_per_head_history:
            num_epochs = len(val_accuracy_per_head_history)
            num_heads = len(val_accuracy_per_head_history[0])
            epochs = range(1, num_epochs + 1)
            fig, axes = plt.subplots(4, 8, figsize=(20, 12), sharex=True, sharey=True)
            fig.suptitle('Validation Accuracy per Head Over Epochs (Backbone Training)', fontsize=16)
            for head in range(num_heads):
                row = head // 8
                col = head % 8
                ax = axes[row, col]
                head_accuracy = [epoch_data[head] for epoch_data in val_accuracy_per_head_history]
                ax.plot(epochs, head_accuracy, label=f'Head {head} (Backbone)')
                ax.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
                ax.set_title(f'Head {head}', fontsize=10)
                ax.grid(True)
            for ax in axes[-1, :]:
                ax.set_xlabel('Epoch')
            for ax in axes[:, 0]:
                ax.set_ylabel('Accuracy')
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='upper right')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(os.path.join(save_dir, 'accuracy_per_head_backbone.png'))
            plt.close()
    except FileNotFoundError:
        print("\nPer-head accuracy history file (backbone) not found.")

    # Plot fine-tuning accuracy evolution
    try:
        fine_tune_val_accuracy_per_head = []
        for head in range(32):
            with open(os.path.join(model_dir, f'fine_tune_val_accuracy_head_{head}.pkl'), 'rb') as f:
                fine_tune_val_accuracy_per_head.append(pickle.load(f))
        if fine_tune_val_accuracy_per_head:
            fig, axes = plt.subplots(4, 8, figsize=(20, 12), sharex=True, sharey=True)
            fig.suptitle('Validation Accuracy per Head Over Epochs (Fine-Tuning)', fontsize=16)
            for head in range(32):
                row = head // 8
                col = head % 8
                ax = axes[row, col]
                head_accuracy = fine_tune_val_accuracy_per_head[head]
                num_epochs = len(head_accuracy)
                epochs = range(1, num_epochs + 1)
                ax.plot(epochs, head_accuracy, label=f'Head {head} (Fine-Tuning)')
                ax.axhline(y=0.03125, color='r', linestyle='--', label='Random Guessing (3.125%)')
                ax.set_title(f'Head {head}', fontsize=10)
                ax.grid(True)
            for ax in axes[-1, :]:
                ax.set_xlabel('Epoch')
            for ax in axes[:, 0]:
                ax.set_ylabel('Accuracy')
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='upper right')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(os.path.join(save_dir, 'accuracy_per_head_fine_tuning.png'))
            plt.close()
    except FileNotFoundError:
        print("\nPer-head accuracy history files (fine-tuning) not found.")

# Function to plot aggregate training and validation accuracy over epochs
def plot_aggregate_accuracy_over_epochs(model_dir, save_dir):
    try:
        with open(os.path.join(model_dir, 'train_accuracy_history.pkl'), 'rb') as f:
            train_accuracy_history = pickle.load(f)
        with open(os.path.join(model_dir, 'val_accuracy_history.pkl'), 'rb') as f:
            val_accuracy_history = pickle.load(f)
        if train_accuracy_history and val_accuracy_history:
            num_epochs = len(train_accuracy_history)
            epochs = range(1, num_epochs + 1)
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, [acc * 100 for acc in train_accuracy_history], label='Training Accuracy')
            plt.plot(epochs, [acc * 100 for acc in val_accuracy_history], label='Validation Accuracy')
            plt.axhline(y=3.125, color='r', linestyle='--', label='Random Guessing (3.125%)')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Aggregate Accuracy Over Epochs')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, 'aggregate_accuracy_over_epochs.png'))
            plt.close()
    except FileNotFoundError:
        print("\nAggregate accuracy history files not found.")

# Function to plot training and validation loss over epochs
def plot_loss_over_epochs(model_dir, save_dir):
    try:
        with open(os.path.join(model_dir, 'train_loss_history.pkl'), 'rb') as f:
            train_loss_history = pickle.load(f)
        with open(os.path.join(model_dir, 'val_loss_history.pkl'), 'rb') as f:
            val_loss_history = pickle.load(f)
        if train_loss_history and val_loss_history:
            num_epochs = len(train_loss_history)
            epochs = range(1, num_epochs + 1)
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, train_loss_history, label='Training Loss')
            plt.plot(epochs, val_loss_history, label='Validation Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training and Validation Loss Over Epochs')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(save_dir, 'loss_over_epochs.png'))
            plt.close()
    except FileNotFoundError:
        print("\nLoss history files not found.")

# Function to plot combined training and validation loss over epochs for two models
def plot_combined_loss_over_epochs(model_dir1, model_dir2, save_dir):
    label1 = os.path.basename(model_dir1)
    label2 = os.path.basename(model_dir2)
    try:
        # Load loss histories for model1
        with open(os.path.join(model_dir1, 'train_loss_history.pkl'), 'rb') as f:
            train_loss_history1 = pickle.load(f)
        with open(os.path.join(model_dir1, 'val_loss_history.pkl'), 'rb') as f:
            val_loss_history1 = pickle.load(f)
        epochs1 = range(1, len(train_loss_history1) + 1)

        # Load loss histories for model2
        with open(os.path.join(model_dir2, 'train_loss_history.pkl'), 'rb') as f:
            train_loss_history2 = pickle.load(f)
        with open(os.path.join(model_dir2, 'val_loss_history.pkl'), 'rb') as f:
            val_loss_history2 = pickle.load(f)
        epochs2 = range(1, len(train_loss_history2) + 1)

        # Plot combined loss
        plt.figure(figsize=(10, 6))
        plt.plot(epochs1, train_loss_history1, 'b-', label=f'{label1} Training')
        plt.plot(epochs1, val_loss_history1, 'b--', label=f'{label1} Validation')
        plt.plot(epochs2, train_loss_history2, 'r-', label=f'{label2} Training')
        plt.plot(epochs2, val_loss_history2, 'r--', label=f'{label2} Validation')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Comparison of Training and Validation Loss Over Epochs')
        plt.legend()
        plt.grid(True)
        save_path = os.path.join(save_dir, 'combined_loss_over_epochs.png')
        plt.savefig(save_path)
        plt.close()
    except FileNotFoundError as e:
        print(f"Loss history files not found for one or both models: {e}")

def plot_combined_accuracy_over_epochs(model_dir1, model_dir2, save_dir):
    label1 = os.path.basename(model_dir1)
    label2 = os.path.basename(model_dir2)
    try:
        # Load accuracy histories for model1
        with open(os.path.join(model_dir1, 'train_accuracy_history.pkl'), 'rb') as f:
            train_accuracy_history1 = pickle.load(f)
        with open(os.path.join(model_dir1, 'val_accuracy_history.pkl'), 'rb') as f:
            val_accuracy_history1 = pickle.load(f)
        epochs1 = range(1, len(train_accuracy_history1) + 1)

        # Load accuracy histories for model2
        with open(os.path.join(model_dir2, 'train_accuracy_history.pkl'), 'rb') as f:
            train_accuracy_history2 = pickle.load(f)
        with open(os.path.join(model_dir2, 'val_accuracy_history.pkl'), 'rb') as f:
            val_accuracy_history2 = pickle.load(f)
        epochs2 = range(1, len(train_accuracy_history2) + 1)

        # Plot combined accuracy
        plt.figure(figsize=(10, 6))
        plt.plot(epochs1, [acc * 100 for acc in train_accuracy_history1], 'b-', label=f'{label1} Training')
        plt.plot(epochs1, [acc * 100 for acc in val_accuracy_history1], 'b--', label=f'{label1} Validation')
        plt.plot(epochs2, [acc * 100 for acc in train_accuracy_history2], 'r-', label=f'{label2} Training')
        plt.plot(epochs2, [acc * 100 for acc in val_accuracy_history2], 'r--', label=f'{label2} Validation')
        plt.axhline(y=3.125, color='g', linestyle='--', label='Random Guessing (3.125%)')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('Comparison of Aggregate Accuracy Over Epochs')
        plt.legend()
        plt.grid(True)
        save_path = os.path.join(save_dir, 'combined_accuracy_over_epochs.png')
        plt.savefig(save_path)
        plt.close()
    except FileNotFoundError as e:
        print(f"Accuracy history files not found for one or both models: {e}")

def run_evaluation(model_dirs, variable_key, logger):
    for model_dir in model_dirs:
        timestamp = os.path.basename(model_dir)
        results_dir = os.path.join('results', 'evaluation', timestamp)
        os.makedirs(results_dir, exist_ok=True)

        # Load metadata to determine model type
        metadata_path = os.path.join(model_dir, 'metadata.json')
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            model_type = metadata['model']
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            logger.error(f"Error loading metadata from {metadata_path}: {e}")
            continue

        # Set model path based on model type
        if model_type == "MultiHeadModel":
            model_path = os.path.join(model_dir, 'best_fine_tuned_model.pth')
        elif model_type == "SeparateNetworksModel":
            model_path = os.path.join(model_dir, 'best_model.pth')
        else:
            logger.error(f"Unknown model type: {model_type}")
            continue

        if not os.path.exists(model_path):
            logger.error(f"Model file not found: {model_path}")
            continue

        logger.info(f"Evaluating model from {model_path}")
        _, _, test_loader = get_dataloaders(DATA_PROCESSED_DIR, variable_key)
        evaluate_model(model_type, model_path, test_loader, results_dir)
        plot_accuracy_evolution(model_dir, results_dir)
        plot_aggregate_accuracy_over_epochs(model_dir, results_dir)
        plot_loss_over_epochs(model_dir, results_dir)
        logger.info(f"Evaluation for {timestamp} complete. Results saved in {results_dir}")

    # If two models are provided, generate comparison plot for loss
    if len(model_dirs) == 2:
        ts1 = os.path.basename(model_dirs[0])
        ts2 = os.path.basename(model_dirs[1])
        comparison_dir = os.path.join('results', 'evaluation', f'comparison_{ts1}_{ts2}')
        os.makedirs(comparison_dir, exist_ok=True)
        logger.info(f"Generating combined loss over epochs plot for models {ts1} and {ts2}")
        plot_combined_loss_over_epochs(model_dirs[0], model_dirs[1], comparison_dir)
        plot_combined_accuracy_over_epochs(model_dirs[0], model_dirs[1], comparison_dir)
        logger.info(f"Combined loss over epochs plot saved to {comparison_dir}")

if __name__ == "__main__":
    pass