import torch
import torch.nn as nn
import torch.nn.init as init
import numpy as np
import random

class OrientationHead(nn.Module):
    def __init__(self, d, args, NClass=None):
        super(OrientationHead, self).__init__()
        self.args = args
        self._set_seed()
        if NClass is not None:
            self.args.nclass = NClass
        
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(d, 256)
        self.relu1 = nn.ReLU(inplace=False)
        self.dropout1 = nn.Dropout(p=0.5) 
        self.bn1 = nn.BatchNorm1d(256)
        
        # Final layer produces 4 values -> raw quaternion
        self.linear2 = nn.Linear(256, 4)
        
        self.apply(self._initialize_weights)

    def _set_seed(self):
        """Set seed for reproducibility."""
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)  # If using CUDA

    def _initialize_weights(self, module):
        """Custom weight initialization."""
        if isinstance(module, nn.Linear):
            init.xavier_uniform_(module.weight)  # Xavier for better stability
            if module.bias is not None:
                init.zeros_(module.bias)  # Bias initialized to zero

    def forward(self, x):
        # Flatten the input features
        x = self.flatten(x)
        
        # Fully connected + BN + ReLU + Dropout
        x = self.bn1(self.relu1(self.linear1(x)))
        x = self.dropout1(x)
        
        # Produce raw (w, x, y, z)
        raw_q = self.linear2(x)
        
        # Normalize to get a unit quaternion
        # eps ensures we don't divide by zero
        eps = 1e-8
        norm = torch.norm(raw_q, p=2, dim=1, keepdim=True).clamp_min(eps)
        q = raw_q / norm
        
        return q
