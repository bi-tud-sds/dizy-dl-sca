import torch
import torch.nn as nn
import torch.optim as optim
from model import DizyModel
from data_loader import get_dataloaders
from config import LEARNING_RATE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE, MODEL_SAVE_PATH

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
train_loader, val_loader, test_loader = get_dataloaders()

# Initialize model, optimizer, and loss function
model = DizyModel().to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.CrossEntropyLoss()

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

    # Validation
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for power_traces, targets in val_loader:
            power_traces, targets = power_traces.to(device), targets.to(device)
            outputs = model(power_traces)
            outputs_reshaped = outputs.view(-1, 32)
            targets_reshaped = targets.view(-1)
            loss = criterion(outputs_reshaped, targets_reshaped)
            val_loss += loss.item() * power_traces.size(0)
            # Compute accuracy
            preds = torch.argmax(outputs, dim=2)  # Shape: (batch_size, 32)
            correct += (preds == targets).sum().item()
            total += targets.numel()
    val_loss /= len(val_loader.dataset)
    val_accuracy = correct / total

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

# After training, the best model is saved to MODEL_SAVE_PATH