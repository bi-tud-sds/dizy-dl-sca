import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadModel(nn.Module):
    def __init__(self):
        super(MultiHeadModel, self).__init__()
        # Backbone layers as per the table
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=10, kernel_size=3, stride=1, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(740, 64)  # 74 * 10 = 740 from previous layer
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 64)
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        # 32 output heads, each with 32 units
        self.heads = nn.ModuleList([nn.Linear(64, 32) for _ in range(32)])

    def forward(self, x):
        # Input shape: (batch_size, 1, 150)
        x = F.relu(self.conv1(x))      # (batch_size, 10, 148)
        x = self.pool1(x)              # (batch_size, 10, 74)
        x = self.flatten(x)            # (batch_size, 740)
        x = F.relu(self.fc1(x))        # (batch_size, 64)
        x = F.relu(self.fc2(x))        # (batch_size, 64)
        x = F.relu(self.fc3(x))        # (batch_size, 64)
        x = F.relu(self.fc4(x))        # (batch_size, 64)
        x = self.dropout(x)            # (batch_size, 64)
        # Pass through 32 heads
        outputs = [head(x) for head in self.heads]  # List of 32 (batch_size, 32)
        outputs = torch.stack(outputs, dim=1)       # (batch_size, 32, 32)
        return outputs

# Optional: Instantiate and test the model
if __name__ == "__main__":
    model = MultiHeadModel()
    sample_input = torch.randn(2, 1, 150)  # Batch size of 2
    output = model(sample_input)
    print(f"Output shape: {output.shape}")  # Should be (2, 32, 32)
    print(output[0][0].sum().item())