import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import os
import numpy as np

class ProjectionHead(nn.Module):
    def __init__(self, latent_dimension, hidden_1=512, hidden_2=256, hidden_3=50,  args = None):
        """
        Attach a 3-layer fully-connected encoding head to the base model.

        Architecture:
            base_model
            -> Dense: hidden_1 units
            -> ReLU
            -> Dense: hidden_2 units
            -> ReLU
            -> Dense: hidden_3 units

        Parameters:
            base_model: nn.Module
                The base model to which the SimCLR head will be attached.
            hidden_1: int
                Number of units in the first fully connected layer.
            hidden_2: int
                Number of units in the second fully connected layer.
            hidden_3: int
                Number of units in the third fully connected layer.
        """
        super(ProjectionHead, self).__init__()
        self.args = args
        self.seed_everything()

        # Define the projection head
        self.projection_1 = nn.Linear(latent_dimension, hidden_1)  # Assuming base_model outputs 96 features
        self.projection_2 = nn.Linear(hidden_1, hidden_2)
        self.projection_3 = nn.Linear(hidden_2, 1024)
        self.projection_4 = nn.Linear(1024, 512)
        self.projection_5 = nn.Linear(512, hidden_3)
        # Initialize the weights
        self._init_weights()

    def _init_weights(self):
        # Use Xavier/Glorot initialization for each layer’s weight
        nn.init.xavier_uniform_(self.projection_1.weight)
        nn.init.xavier_uniform_(self.projection_2.weight)
        nn.init.xavier_uniform_(self.projection_3.weight)
        nn.init.xavier_uniform_(self.projection_4.weight)
        nn.init.xavier_uniform_(self.projection_5.weight)
        # Bias can be zero-initialized (commonly used)
        nn.init.constant_(self.projection_1.bias, 0.0)
        nn.init.constant_(self.projection_2.bias, 0.0)
        nn.init.constant_(self.projection_3.bias, 0.0)
        nn.init.constant_(self.projection_4.bias, 0.0)
        nn.init.constant_(self.projection_5.bias, 0.0)


    def seed_everything(self):
        print(self.args.seed)
        random.seed(self.args.seed)
        os.environ['PYTHONHASHSEED'] = str(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed(self.args.seed)

    def forward(self, x):
        """
        Forward pass through the base model and SimCLR head.

        Parameters:
            x: torch.Tensor
                Input tensor of shape (batch_size, num_channels, window_size).

        Returns:
            torch.Tensor: Output features of shape (batch_size, hidden_3).
        """
        x = F.relu(self.projection_1(x))  # First projection layer
        x = F.relu(self.projection_2(x))  # Second projection layer
        x = F.relu(self.projection_3(x))  # Second projection layer
        x = F.relu(self.projection_4(x))  # Second projection layer
        x = self.projection_5(x)  # Third projection layer
        return x