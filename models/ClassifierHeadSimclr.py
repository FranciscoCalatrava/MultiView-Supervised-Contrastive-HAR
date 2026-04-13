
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
import os
import random
import numpy as np


class Classifier(nn.Module):
    def __init__(self, args):
        super(Classifier, self).__init__()
        self.args = args
        self.seed_everything()
        self.classification_head = nn.Linear(128,self.args.nclass)
        self._init_weights()

    def seed_everything(self):
        print(self.args.seed)
        random.seed(self.args.seed)
        os.environ['PYTHONHASHSEED'] = str(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed(self.args.seed)

    def _init_weights(self):
        # Use Xavier/Glorot initialization for each layer’s weight
        nn.init.xavier_uniform_(self.classification_head.weight)
        # Bias can be zero-initialized (commonly used)
        nn.init.constant_(self.classification_head.bias, 0.0)



    def forward(self, x):
        return self.classification_head(x)