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
import numpy as np
import random
import torch.nn.init as init
import torch.nn.functional as F



class ProjectionHead(nn.Module):
    def __init__(self, d, args):
        super(ProjectionHead, self).__init__()
        self.args = args
        self._set_seed()
        # Define the projection head
        self.projection_1 = nn.Linear(d, 512)  # Assuming base_model outputs 96 features
        self.projection_2 = nn.Linear(512, 256)
        self.projection_3 = nn.Linear(256, 1024)
        self.projection_4 = nn.Linear(1024, 512)
        self.projection_5 = nn.Linear(512, 50)
        self.layernorm3 = nn.LayerNorm(50)
        # Initialize the weights

    def _set_seed(self):
        """Set seed for reproducibility."""
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)  # If using CUDA

    def _initialize_weights(self,module):
        """Custom weight initialization."""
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


    def forward(self, x):
        x = F.relu(self.projection_1(x))  # First projection layer
        x = F.relu(self.projection_2(x))  # Second projection layer
        x = F.relu(self.projection_3(x))  # Second projection layer
        x = F.relu(self.projection_4(x))  # Second projection layer
        x = self.layernorm3(self.projection_5(x))  # Third projection layer
        return x

