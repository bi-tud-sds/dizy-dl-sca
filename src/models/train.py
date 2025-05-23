import torch
import torch.nn as nn
import torch.optim as optim
import os
from datetime import datetime
import time
import json
from src.models import model as models
from src.models.data_loader import get_dataloaders
from config.config import MODELS_DIR, DATA_PROCESSED_DIR, BATCH_SIZE
import pickle

def train(
    model_type,
    num_epochs,
    fine_tune_epochs,
    lr,
    fine_tune_lr,
    early_stopping_patience,
    fine_tune_early_stopping_patience,
    variable_key,
    logger
):
    """
    Train the specified model type (MultiHeadModel or SeparateNetworksModel).

    :param model_type: str, the class name of the model to train (e.g., "MultiHeadModel" or "SeparateNetworksModel")
    :param num_epochs: int, number of epochs for initial training
    :param fine_tune_epochs: int, number of epochs for fine-tuning (only for MultiHeadModel)
    :param lr: float, learning rate for initial training
    :param fine_tune_lr: float, learning rate for fine-tuning (only for MultiHeadModel)
    :param early_stopping_patience: int, patience for early stopping during initial training
    :param fine_tune_early_stopping_patience: int, patience for early stopping during fine-tuning (only for MultiHeadModel)
    :param variable_key: bool, whether to use variable-key dataset
    :param logger: logging.Logger, logger instance
    """
    # Record start time
    start_time = time.time()

    # Generate timestamp and create save directory
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    save_dir = os.path.join(MODELS_DIR, timestamp)
    os.makedirs(save_dir, exist_ok=True)
    logger.info(f"Model and history files will be saved in: {save_dir}")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    train_loader, val_loader, test_loader = get_dataloaders(DATA_PROCESSED_DIR, variable_key)

    # Dynamically instantiate the model based on model_type
    try:
        model_class = getattr(models, model_type)
        model = model_class().to(device)
    except AttributeError:
        logger.error(f"Model type '{model_type}' not found in src.models.model")
        raise

    # Initialize optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Initialize history lists
    train_loss_history = []
    train_accuracy_history = []
    val_loss_history = []
    val_accuracy_history = []
    val_accuracy_per_head_history = []

    # Training loop with early stopping
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        for power_traces, targets in train_loader:
            power_traces, targets = power_traces.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(power_traces)  # Shape: (batch_size, 32, 32)
            outputs_reshaped = outputs.view(-1, 32)  # Shape: (batch_size * 32, 32)
            targets_reshaped = targets.view(-1)  # Shape: (batch_size * 32)
            loss = criterion(outputs_reshaped, targets_reshaped)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * power_traces.size(0)
            # Compute training accuracy
            preds = torch.argmax(outputs, dim=2)  # Shape: (batch_size, 32)
            train_correct += (preds == targets).sum().item()
            train_total += targets.numel()
        train_loss /= len(train_loader.dataset)
        train_accuracy = train_correct / train_total
        train_loss_history.append(train_loss)
        train_accuracy_history.append(train_accuracy)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        per_head_correct = [0] * 32
        per_head_total = [0] * 32
        with torch.no_grad():
            for power_traces, targets in val_loader:
                power_traces, targets = power_traces.to(device), targets.to(device)
                outputs = model(power_traces)
                outputs_reshaped = outputs.view(-1, 32)
                targets_reshaped = targets.view(-1)
                loss = criterion(outputs_reshaped, targets_reshaped)
                val_loss += loss.item() * power_traces.size(0)
                # Compute overall accuracy
                preds = torch.argmax(outputs, dim=2)  # Shape: (batch_size, 32)
                correct += (preds == targets).sum().item()
                total += targets.numel()
                # Compute per-head accuracy
                for head in range(32):
                    head_preds = preds[:, head]
                    head_targets = targets[:, head]
                    per_head_correct[head] += (head_preds == head_targets).sum().item()
                    per_head_total[head] += head_targets.size(0)
        val_loss /= len(val_loader.dataset)
        val_accuracy = correct / total
        val_loss_history.append(val_loss)
        val_accuracy_history.append(val_accuracy)

        # Calculate per-head accuracy for this epoch
        per_head_accuracy = [per_head_correct[head] / per_head_total[head] for head in range(32)]
        val_accuracy_per_head_history.append(per_head_accuracy)

        logger.info(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                logger.info('Early stopping')
                break

    # Save history for plotting
    with open(os.path.join(save_dir, 'train_loss_history.pkl'), 'wb') as f:
        pickle.dump(train_loss_history, f)
    with open(os.path.join(save_dir, 'train_accuracy_history.pkl'), 'wb') as f:
        pickle.dump(train_accuracy_history, f)
    with open(os.path.join(save_dir, 'val_loss_history.pkl'), 'wb') as f:
        pickle.dump(val_loss_history, f)
    with open(os.path.join(save_dir, 'val_accuracy_history.pkl'), 'wb') as f:
        pickle.dump(val_accuracy_history, f)
    with open(os.path.join(save_dir, 'val_accuracy_per_head_history.pkl'), 'wb') as f:
        pickle.dump(val_accuracy_per_head_history, f)

    # Fine-tuning phase (only for MultiHeadModel)
    if model_type == "MultiHeadModel":
        logger.info("Starting fine-tuning phase...")

        # Freeze the backbone parameters
        for name, param in model.named_parameters():
            if 'heads' not in name:
                param.requires_grad = False

        # Fine-tune each head individually
        for head_idx in range(32):
            logger.info(f"Fine-tuning head {head_idx}")

            # Unfreeze the current head's parameters
            for param in model.heads[head_idx].parameters():
                param.requires_grad = True

            # Create optimizer for this head only
            optimizer = optim.Adam(model.heads[head_idx].parameters(), lr=fine_tune_lr)

            # Initialize history lists for this head
            fine_tune_val_loss_history = []
            fine_tune_val_accuracy_history = []

            best_head_val_loss = float('inf')
            patience_counter = 0

            for epoch in range(fine_tune_epochs):
                model.train()
                for power_traces, targets in train_loader:
                    power_traces, targets = power_traces.to(device), targets.to(device)
                    optimizer.zero_grad()
                    outputs = model(power_traces)  # Shape: (batch_size, 32, 32)
                    outputs_head = outputs[:, head_idx, :]  # Shape: (batch_size, 32)
                    targets_head = targets[:, head_idx]     # Shape: (batch_size)
                    loss = criterion(outputs_head, targets_head)
                    loss.backward()
                    optimizer.step()

                # Validate on this head
                model.eval()
                with torch.no_grad():
                    val_loss = 0
                    correct = 0
                    total = 0
                    for power_traces, targets in val_loader:
                        power_traces, targets = power_traces.to(device), targets.to(device)
                        outputs = model(power_traces)
                        outputs_head = outputs[:, head_idx, :]
                        targets_head = targets[:, head_idx]
                        loss = criterion(outputs_head, targets_head)
                        val_loss += loss.item() * power_traces.size(0)
                        preds = torch.argmax(outputs_head, dim=1)
                        correct += (preds == targets_head).sum().item()
                        total += targets_head.size(0)
                    val_loss /= len(val_loader.dataset)
                    val_accuracy = correct / total
                    fine_tune_val_loss_history.append(val_loss)
                    fine_tune_val_accuracy_history.append(val_accuracy)
                    logger.info(f"Head {head_idx}, Fine-tune Epoch {epoch+1}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

                # Early stopping for this head
                if val_loss < best_head_val_loss:
                    best_head_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= fine_tune_early_stopping_patience:
                        logger.info(f'Early stopping for head {head_idx}')
                        break

            # Save fine-tuning history for this head
            with open(os.path.join(save_dir, f'fine_tune_val_loss_head_{head_idx}.pkl'), 'wb') as f:
                pickle.dump(fine_tune_val_loss_history, f)
            with open(os.path.join(save_dir, f'fine_tune_val_accuracy_head_{head_idx}.pkl'), 'wb') as f:
                pickle.dump(fine_tune_val_accuracy_history, f)

        # Save the fine-tuned model
        fine_tuned_model_path = os.path.join(save_dir, 'best_fine_tuned_model.pth')
        torch.save(model.state_dict(), fine_tuned_model_path)
        logger.info(f"Fine-tuning complete. Model saved to {fine_tuned_model_path}")
    else:
        logger.info("Skipping fine-tuning phase for SeparateNetworksModel")

    # Record end time and calculate training time
    end_time = time.time()
    training_time = end_time - start_time

    # Collect metadata
    metadata = {
        "model": model_type,
        "timestamp": timestamp,
        "batch_size": BATCH_SIZE,
        "learning_rate": lr,
        "epochs": num_epochs,
        "early_stopping_patience": early_stopping_patience,
        "training_time_seconds": training_time
    }

    # Add fine-tuning metadata only for MultiHeadModel
    if model_type == "MultiHeadModel":
        metadata.update({
            "fine_tune_learning_rate": fine_tune_lr,
            "fine_tune_epochs": fine_tune_epochs,
            "fine_tune_early_stopping_patience": fine_tune_early_stopping_patience
        })
    else:
        metadata.update({
            "fine_tune_learning_rate": None,
            "fine_tune_epochs": None,
            "fine_tune_early_stopping_patience": None
        })

    # Save metadata to JSON file
    metadata_path = os.path.join(save_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Metadata saved to {metadata_path}")