import torch
import torch.nn as nn
import torch.optim as optim
from model import DizyModel
from data_loader import get_dataloaders
from config import LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE, MODEL_SAVE_PATH
import pickle

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
train_loader, val_loader, test_loader = get_dataloaders()

# Initialize model, optimizer, and loss function
model = DizyModel().to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

# Initialize history lists
train_loss_history = []
val_loss_history = []
val_accuracy_history = []
val_accuracy_per_head_history = []

# Training loop with early stopping
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(NUM_EPOCHS):
    # Training
    model.train()
    train_loss = 0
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
    train_loss /= len(train_loader.dataset)
    train_loss_history.append(train_loss)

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

    print(f'Epoch {epoch+1}/{NUM_EPOCHS}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}')

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print('Early stopping')
            break

# Save history for plotting
with open('train_loss_history.pkl', 'wb') as f:
    pickle.dump(train_loss_history, f)
with open('val_loss_history.pkl', 'wb') as f:
    pickle.dump(val_loss_history, f)
with open('val_accuracy_history.pkl', 'wb') as f:
    pickle.dump(val_accuracy_history, f)
with open('val_accuracy_per_head_history.pkl', 'wb') as f:
    pickle.dump(val_accuracy_per_head_history, f)

# After training, the best model is saved to MODEL_SAVE_PATH