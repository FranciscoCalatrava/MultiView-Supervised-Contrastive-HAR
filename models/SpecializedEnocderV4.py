# ╔═════════════════════════════════╗
# ║ Environment Variable Integration ║
# ╚═════════════════════════════════╝
import os
import sys

# Replace 'ENV_VAR_NAME' with the actual name of your environment variable
DATA_PATH = os.getenv('CONTRASTIVE_DATA_ROOT')
ROOT_PATH = os.getenv('CONTRASTIVE_ROOT')

if ROOT_PATH is not None:
    sys.path.append(ROOT_PATH)
else:
    print("Environment variable not found.")

# ╔═════════════════════════════════╗
# ║ Other Packages initialization   ║
# ╚═════════════════════════════════╝

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedResidualBlock(nn.Module):
    def __init__(self, feature_dim):
        super(GatedResidualBlock, self).__init__()
        # This linear layer will compute the gating values based on the concatenated features.
        self.fc_gate = nn.Linear(feature_dim * 2, feature_dim)
    
    def forward(self, h_individual, h_common):
        # Concatenate the branch-specific and common features
        concat_features = torch.cat([h_individual, h_common], dim=-1)
        # Compute the gate (values between 0 and 1)
        gate = torch.sigmoid(self.fc_gate(concat_features))
        # Apply the gated residual connection: add a modulated common representation to the branch-specific one
        z = h_individual + gate * h_common
        return z

class SpecializedEncoderCNN(nn.Module):
    def __init__(self, d, num_classes,args):
        super(SpecializedEncoderCNN, self).__init__()

        self.args = args
        self._set_seed()

        self.gated_residual = GatedResidualBlock(128)

        # Conv Layer 3
        self.conv3 = nn.Conv2d(40, 64, kernel_size=(1, 3), stride=1, padding=0)
        self.relu3 = nn.ReLU(inplace=False)
        self.norm3 = nn.BatchNorm2d(64)
        # Conv Layer 4
        self.conv4 = nn.Conv2d(64, 128, kernel_size=(1, 3), stride=1, padding=0)
        self.relu4 = nn.ReLU(inplace=False)
        self.norm4 = nn.BatchNorm2d(128)

        # Conv Layer 4
        self.conv5 = nn.Conv2d(128, 256, kernel_size=(1, 3), stride=1, padding=0)
        self.relu5 = nn.ReLU(inplace=False)
        self.norm5 = nn.BatchNorm2d(256)

        # Conv Layer 4
        self.conv6 = nn.Conv2d(256, 512, kernel_size=(d, 1), stride=1, padding=0)
        self.relu6 = nn.ReLU(inplace=False)
        self.norm6 = nn.BatchNorm2d(512)

        self.adpavgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final Fully Connected Layer
        self.linear = nn.Linear(512, 128)


        self.apply(self._initialize_weights)

    def _set_seed(self):
        """Set seed for reproducibility."""
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)  # If using CUDA

    def _initialize_weights(self, module):
        """Custom weight initialization."""
        if isinstance(module, nn.Conv2d):
            init.kaiming_uniform_(module.weight, nonlinearity='relu')  # Kaiming for CNNs
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            init.xavier_uniform_(module.weight)  # Xavier for stability in FC layers
            if module.bias is not None:
                init.zeros_(module.bias)

    def forward(self, input, features):


        x = self.relu3(self.norm3(self.conv3(input)))
        # print(x.shape)
        x = self.relu4(self.norm4(self.conv4(x)))
        x = self.relu5(self.norm5(self.conv5(x)))
        x = self.relu6(self.norm6(self.conv6(x)))

        # print(x.shape)

        x = self.adpavgpool(x)
        x = torch.squeeze(x)
        x = self.linear(x)
        # print(x.shape)
        # print(input.shape)
        z = self.gated_residual(x, features)

        return z


if __name__ == "__main__":
    from torch.utils.data import DataLoader


    # Training loop (simplified)
    def train_model(train_loader, model, criterion):
        for epoch in range(epochs):
            for inputs, labels in train_loader:
                print(inputs.shape)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                print(loss.item())
                loss.backward()
                optimizer.step()


    # Example
    input_size = (30, 1, 54, 256)  # input size for a dataset
    num_classes = 18  # Based on the Opportunity dataset example
    epochs = 5
    d = input_size[2]
    dataset = torch.rand(input_size)

    print(dataset.shape)
    train_dataloader = DataLoader(dataset, batch_size=4)

    model = HAR_CNN(d, num_classes)

    model(dataset[0:1, :])

    # # Define loss and optimizer
    # criterion = nn.CrossEntropyLoss()
    # optimizer = optim.Adam(model.parameters(), lr=0.01)

    # train_model(train_dataloader, model, criterion)

