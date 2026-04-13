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

import torch
import torch.nn as nn
import torch.nn.functional as F


from models.CommonEncoderV1 import CommonEnocderCNN
from models.SpecializedEnocderV9 import SpecializedEncoderCNN
from models.ProjectionHeadV1 import ProjectionHead
from models.ClassifierHead import ClassifierHead



import torch
import torch.nn as nn

class MultiBranchModel(nn.Module):
    def __init__(self, args):
        super(MultiBranchModel, self).__init__()

        # Shared encoder
        self.shared_encoder = CommonEnocderCNN(d=6, num_classes=args.nclass, args=args)

        # Use nn.ModuleDict for specialized encoders
        self.specific_encoder = nn.ModuleDict({
            "0": SpecializedEncoderCNN(d=6, num_classes=args.nclass, args=args),
            "1": SpecializedEncoderCNN(d=6, num_classes=args.nclass, args=args),
            "2": SpecializedEncoderCNN(d=6, num_classes=args.nclass, args=args),
        })

        # Use nn.ModuleDict for projection heads
        self.projection_heads = nn.ModuleDict({
            "0": ProjectionHead(128, args),
            "1": ProjectionHead(128, args),
            "2": ProjectionHead(128, args),
        })

        # Use nn.ModuleDict for classifier heads
        self.classifier_heads = nn.ModuleDict({
            "0": ClassifierHead(128, args),
            "1": ClassifierHead(128, args),
            "2": ClassifierHead(128, args),
        })

        # Move everything to device
        self.to(args.device)

    def forward(self, x, SensorIndex):
        sensor_type = torch.unique(SensorIndex)

        shared_features, latent_representation = self.shared_encoder(x)

        # Detach or not, as needed
        detached_shared_features = shared_features.detach()
        detached_latent_representation = latent_representation.detach()
        

        # Prepare output containers
        output_classification = {}
        output_projection = {}
        output_shared_encoder = {str(a.item()): [] for a in sensor_type}

        # Collect shared encoder outputs per sensor type
        for counter, idx in enumerate(SensorIndex):
            idx = str(idx.item())
            output_shared_encoder[idx].append(latent_representation[counter])

        for idx in sensor_type:
            idx = str(idx.item())  # for usage with nn.ModuleDict keys
            output_shared_encoder[idx] = torch.stack(output_shared_encoder[idx])

        # Classification
        for idx in sensor_type:
            idx_str = str(idx.item())
            mask = torch.where(SensorIndex == idx)
            # Pass non-detached features/latent to specialized branch
            feat_det = detached_shared_features[mask]
            lat_det = detached_latent_representation[mask]
            specific_out = self.specific_encoder[idx_str](feat_det, lat_det)
            output_classification[idx_str] = self.classifier_heads[idx_str](specific_out)

        # Projection
        for idx in sensor_type:
            idx_str = str(idx.item())
            mask = torch.where(SensorIndex == idx)
            # Pass detached features/latent to specialized branch
            feat_det = detached_shared_features[mask]
            lat_det = detached_latent_representation[mask]
            specific_out = self.specific_encoder[idx_str](feat_det, lat_det)
            output_projection[idx_str] = self.projection_heads[idx_str](specific_out)

        return output_shared_encoder, output_projection, output_classification
