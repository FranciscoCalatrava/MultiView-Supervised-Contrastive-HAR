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


class CommonEnocderCNN(nn.Module):
    def __init__(self, d, num_classes,args):
        super(CommonEnocderCNN, self).__init__()

        self.args = args
        self._set_seed()

        # Conv Layer 1
        self.conv1 = nn.Conv2d(1, 50, kernel_size=(1, 5), stride=1, padding=0)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.norm1 = nn.LocalResponseNorm(5, alpha=0.0001 / 5, beta=0.75)

        # Conv Layer 2
        self.conv2 = nn.Conv2d(50, 40, kernel_size=(1, 5), stride=1, padding=0)
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.norm2 = nn.LocalResponseNorm(5, alpha=0.0001 / 5, beta=0.75)


        self.adpavgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final Fully Connected Layer
        self.linear = nn.Linear(40, 128)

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

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.pool1(x)
        x = self.norm1(x)

        # print(x.shape)

        x = self.relu2(self.conv2(x))
        x = self.pool2(x)
        x = self.norm2(x)
        latent = self.linear(torch.squeeze(self.adpavgpool(x)))
        



        return x, latent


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

