import torch
import torch.nn as nn
import torch.nn.functional as F

class SeparateNetworksModel(nn.Module):
    def __init__(self):
        super(SeparateNetworksModel, self).__init__()
        # Create 32 separate networks for each 5-bit group
        self.networks = nn.ModuleList([self._create_subnetwork() for _ in range(32)])

    def _create_subnetwork(self):
        # Define a lightweight CNN for each 5-bit group
        return nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=5, kernel_size=3, stride=1, padding=0),  # Output: (batch_size, 5, 148)
            nn.ReLU(),
            nn.Dropout(0.2),  # Dropout with p=0.2
            nn.MaxPool1d(kernel_size=2, stride=2),  # Output: (batch_size, 5, 74)
            nn.Flatten(),  # Output: (batch_size, 5*74 = 370)
            nn.Linear(370, 32),  # Output: (batch_size, 32)
            nn.ReLU(),
            nn.Dropout(0.5),  # Dropout with p=0.5
            nn.Linear(32, 32),  # Output: (batch_size, 32) - 32 classes for the 5-bit group
        )

    def forward(self, x):
        # Input shape: (batch_size, 1, 150)
        # Process input through each of the 32 networks
        outputs = [network(x) for network in self.networks]  # List of 32 tensors, each (batch_size, 32)
        # Stack outputs to get (batch_size, 32, 32)
        outputs = torch.stack(outputs, dim=1)
        return outputs

class MultiHeadModel(nn.Module):
    def __init__(self):
        super(MultiHeadModel, self).__init__()
        # Backbone layers
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=10, kernel_size=3, stride=1, padding=0)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(740, 64)  # 74 * 10 = 740 from previous layer
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 64)
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
        # 32 output heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(64, 48),
                nn.ReLU(),
                nn.Linear(48, 32)   # Final layer outputting logits
            ) for _ in range(32)
        ])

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