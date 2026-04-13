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



class ClassifierHead(nn.Module):
    def __init__(self, d, args,NClass = None):
        super(ClassifierHead, self).__init__()
        self.args = args
        self._set_seed()
        if NClass is not None:
            self.args.nclass = NClass
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(d*args.nsensor, 256)
        self.relu1 = nn.ReLU(inplace=False)
        self.dropout1 = nn.Dropout(p=0.5) 
        self.bn1 = nn.BatchNorm1d(256)
        self.linear2 = nn.Linear(256, args.nclass)
        self.apply(self._initialize_weights)

    def _set_seed(self):
        """Set seed for reproducibility."""
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)  # If using CUDA

    def _initialize_weights(self,module):
        """Custom weight initialization."""
        if isinstance(module, nn.Linear):
            init.xavier_uniform_(module.weight)  # Xavier for better stability
            if module.bias is not None:
                init.zeros_(module.bias)  # Bias initialized to zero


    def forward(self, x):
        x = self.flatten(x)
        x = self.bn1(self.relu1(self.linear1(x)))
        x = self.dropout1(x)
        x = self.linear2(x)
        return x

