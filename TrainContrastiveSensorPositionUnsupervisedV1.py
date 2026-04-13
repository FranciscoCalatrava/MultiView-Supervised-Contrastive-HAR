# ╔═════════════════════════════════╗
# ║ Environment Variable Integration ║
# ╚═════════════════════════════════╝
import os
import sys
from time import sleep

# Replace 'ENV_VAR_NAME' with the actual name of your environment variable
DATA_PATH = os.getenv('CONTRASTIVE_DATA_ROOT')
ROOT_PATH = os.getenv('CONTRASTIVE_ROOT')

if ROOT_PATH is not None:
    sys.path.append(ROOT_PATH)
else:
    print("Environment variable not found.")


import re
import argparse
import wandb
import json
from datetime import datetime
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
from tabulate import tabulate


import random
import torch
import torch.nn.functional as F
from models.ClassifierHead import ClassifierHead
from models.CommonEncoderV1 import CommonEnocderCNN
from models.SpecializedEnocderV10 import SpecializedEncoderCNN
from models.ProjectionHeadv4 import ProjectionHead
from models.AttentionBlock import SensorAttention
from models.SensorPositionHead import SensorPositionHead
from utils.logger import Logger
from utils.functions import get_dataloader, get_dataset_h5, get_dataset_npz
from utils.functions import EarlyStopping1 as EarlyStopping
import itertools
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning.losses import NTXentLoss, IntraPairVarianceLoss, MultiSimilarityLoss, CircleLoss,SupConLoss
from utils.AugmentationBlock import AugmentationPipeline
from utils.Transformations import TriaxialRotation

from torchviz import make_dot

from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt

CUDA_LAUNCH_BLOCKING=1

torch.autograd.set_detect_anomaly(True)
def _get_sensors_indices(dataset):
    datasets = {
        "DSADS": {
            # DSADS has five IMU locations. Each one has 3 sensor types (acc, gyro, mag)
            # with 3 axes each → 9 columns per IMU.
            "T": {'1': list(range(0, 6))},     # Indices 0-8 for T (trunk)
            "A": {'1': list(range(6, 12)), '2': list(range(12, 18))},   # Indices 9-17 for right arm
            "L": {'1': list(range(18, 24)),'2':list(range(24, 30))},  
            "NSensors":3
            # The final column "activityID" is at index 45 but is not part of the sensor data.
        },
        "HAR70PLUS": {
            # HAR70PLUS has two sensor locations.
            "back": list(range(0, 3)),  # back_x, back_y, back_z → indices 0-2
            "thigh": list(range(3, 6)),  # thigh_x, thigh_y, thigh_z → indices 3-5
            "nSensor": 2
            # "activityID" is at index 6.
        },
        "HARTH": {
            # HARTH is similar to HAR70PLUS, but the label is called "label".
            "back": list(range(0, 3)),  # indices 0-2
            "thigh": list(range(3, 6)),  # indices 3-5
            # "label" is at index 6.
        },
        "MHEALTH": {
            # MHEALTH has three sensors, with some sensors giving multiple modalities.
            "L": {'1':list(range(0, 6))},  # acceleration (3-5) and gyro (6-8)
            "A": {'1':list(range(6, 12))},  # acceleration (9-11) and gyro (12-14)
            "NSensors": 2
            # "activityID" is at index 15.
        },
        "MOTIONSENSE": {
            # MOTIONSENSE is a single IMU with 3 acceleration + 3 gyro readings.
            "imu": list(range(0, 6)),  # indices 0-5
        },
        "OPPORTUNITY": {
            "T": list(range(0, 6)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
            "A": list(range(6, 12)),  # Columns 6-11
            "A": list(range(12, 18)),  # Columns 12-17
            "A": list(range(18, 24)),  # Columns 18-23
            "A": list(range(24, 30))  # Columns 24-29
        },
        "PAMAP2": {
                   "A": {'1':list(range(0, 6))},  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
                    "C": {'1':list(range(6, 12))},  # Columns 6-11
                    "L": {'1':list(range(12, 18))},  # Columns 12-17
                    "NSensors": 3
                    },
        "REALDISP": {
                    "L": {'1': list(range(0, 6)),'2':list(range(6, 12))},  # Columns 18-23
                    "A": {'1': list(range(24, 30)) , '2':list(range(30, 36)) },  # Columns 24-29
                    "T": {'1':list(range(48, 54))},
                    "NSensors": 3
                    }
    }
    return datasets[dataset]



import numpy as np

class TriaxialRotationBatch:
    """
    This class applies a random 3D rotation to each sample in a batch of triaxial signals.
    It treats the first 3 channels as acceleration and the next 3 as gyroscope.
    """

    def __init__(self, seed=42, verbose=False):
        self.seed = seed
        self.verbose = verbose
        np.random.seed(self.seed)

    def _batch_get_rotation_matrix(self, angles, axes):
        """
        Build a batch of rotation matrices for each angle/axis pair.

        angles: (N,) array
        axes:   (N,3) array, each row is the rotation axis
        Returns: (N, 3, 3) array of rotation matrices
        """
        # Normalize each axis
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)

        x = axes[:, 0]
        y = axes[:, 1]
        z = axes[:, 2]

        c = np.cos(angles)
        s = np.sin(angles)
        C = 1.0 - c

        # Precompute products
        xs = x * s
        ys = y * s
        zs = z * s
        xC = x * C
        yC = y * C
        zC = z * C
        xyC = x * yC
        yzC = y * zC
        zxC = z * xC

        N = len(angles)
        # Build rotation matrices in a vectorized way
        R = np.zeros((N, 3, 3), dtype=np.float32)
        R[:, 0, 0] = x * xC + c
        R[:, 0, 1] = xyC - zs
        R[:, 0, 2] = zxC + ys

        R[:, 1, 0] = xyC + zs
        R[:, 1, 1] = y * yC + c
        R[:, 1, 2] = yzC - xs

        R[:, 2, 0] = zxC - ys
        R[:, 2, 1] = yzC + xs
        R[:, 2, 2] = z * zC + c
        return R

    def __call__(self, batch_signals):
        """
        batch_signals: NumPy array of shape (B, N_SENSORS, 1, 6, W)
            or (B*N_SENSORS, 6, W) if you have already flattened.

        This method will:
         1) Flatten the input so that the shape is (N, 6, W).
         2) Generate a random axis/angle for each sample.
         3) Build a rotation matrix for each sample.
         4) Apply the rotation in parallel to [acc(0..2), gyro(3..5)].
         5) Return the rotated signals in the same shape as input.
        """

        # 1) Flatten if needed
        original_shape = batch_signals.shape
        # For example, if original_shape = (B, N_SENSORS, 1, 6, W),
        # we flatten to (B*N_SENSORS, 6, W).
        if len(original_shape) == 5:
            B, N_SENSORS, _, C, W = original_shape
            N = B * N_SENSORS
            # Flatten to (N, 6, W)
            signals_2d = batch_signals.reshape(N, C, W)
        elif len(original_shape) == 3:
            # Already (N, 6, W)
            signals_2d = batch_signals
            N, C, W = signals_2d.shape
        else:
            raise ValueError(
                f"Unexpected shape {original_shape}. Must be (B,N_SENSORS,1,6,W) or (N,6,W)."
            )

        # 2) Generate random axis/angle for each sample
        axes = np.random.uniform(low=-1.0, high=1.0, size=(N, 3))
        angles = np.random.uniform(low=0.0, high=2 * np.pi, size=(N,))

        # 3) Build a batch of rotation matrices: shape (N, 3, 3)
        rotation_matrices = self._batch_get_rotation_matrix(angles, axes)

        # 4) Apply rotation in parallel
        # signals_2d: (N, 6, W)
        acc = signals_2d[:, 0:3, :]   # (N, 3, W)
        gyro = signals_2d[:, 3:6, :]  # (N, 3, W)

        # We can use np.einsum for a batched matrix multiplication:
        # R: (N,3,3) and acc: (N,3,W) => out: (N,3,W)
        rotated_acc = np.einsum('nij,njw->niw', rotation_matrices, acc)
        rotated_gyro = np.einsum('nij,njw->niw', rotation_matrices, gyro)

        # Concatenate back
        rotated_2d = np.concatenate([rotated_acc, rotated_gyro], axis=1)  # (N, 6, W)

        # 5) Reshape to original
        if len(original_shape) == 5:
            rotated_batch = rotated_2d.reshape(B, N_SENSORS, 1, C, W)
        else:
            rotated_batch = rotated_2d

        if self.verbose:
            print("Applied random 3D rotations for each sample in parallel!")
        return rotated_batch



def log(message, stage="General", metric=None, level="INFO"):
    time_stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "time": time_stamp,
        "stage": stage,
        "level": level,
        "message": message
    }
    if metric is not None:
        log_entry['metrics'] = metric
    print(json.dumps(log_entry))


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr',     type=float, default=1e-3)
    parser.add_argument('--epochs', type=int,   default=150)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='PAMAP2')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model_name', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=20)
    parser.add_argument('--bs',     type=int,   default=128)
    parser.add_argument('--nsensor' ,type=int,   default=0 )
    parser.add_argument('--nsignal', type=int, default=0)
    parser.add_argument('--nclass', type=int,   default=0 )
    parser.add_argument('--window', type=int,   default=0)
    parser.add_argument('--trainsize' ,type=float,   default=1.0)
    parser.add_argument('--temperature' ,type=float,   default=0.3)
    parser.add_argument('--WClassifier' ,type=float,   default=1.0)
    parser.add_argument('--WContrastiveShared' ,type=float,   default=1.0)
    parser.add_argument('--WContrastivePosition' ,type=float,   default=1.0)
    parser.add_argument('--wandb',  action='store_true', help='Wandb flag')
    parser.add_argument('--DataAugmentation', action='store_true', help='Use Data Augmentation')

    args = parser.parse_args()

    ##Manual initialization that dependson the type of dataset

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256}
    nsensor = {'PAMAP2' :3, 'MHEALTH' :2, 'REALDISP' :3, 'DSADS':3}
    nsignal = {'PAMAP2' :6, 'MHEALTH' :6, 'REALDISP' :6, 'DSADS': 6}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33, 'DSADS': 19}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args


class Trainer():
    def __init__(self, Dataloaders, Criterion, Models, Optimizer, args):
        super(Trainer, self).__init__()
        self.MODELS = {}
        self.CRITERIONS = {}
        self.OPTIMIZERS = {}
        self.DATALOADERS = {}
        self.EARLYSTOPPERS = {}

        #We have several encoders depending on the different number of sensors.
        for key, dataloader in Dataloaders.items():
            self.DATALOADERS[key] = dataloader
        for key, model in Models.items():
            self.MODELS[key] = model.to(args.device)
        for key, criterion in Criterion.items():
            self.CRITERIONS[key] = criterion
        for key, optimizer in Optimizer.items():
            self.OPTIMIZERS[key] = optimizer
        for key, value in vars(args).items():
            setattr(self, key, value)
        for key, mode in Models.items():
            if key == 'MultiSensorHead0' or key == 'SensorAttention0':
                self.EARLYSTOPPERS[key] = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH)
            else:
                self.EARLYSTOPPERS[key] = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH)

        self.FrozenBranches = {a:False for a in range(self.nsensor)}



        self.MAPPER = {'PAMAP2':{0:0,1:1,2:2}, 'DSADS':{0:0,1:1,2:1,3:2,4:2}, 'REALDISP':{0:0,1:0,2:1,3:1,4:2}, 'MHEALTH':{0:0,1:1}}
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_CommonEncoder_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}_ID_{self.id}",
                            log_dir=DATA_PATH+'TensorboardLogs/')
            layout = {}

            for i in range(self.nsensor):
                layout[f"Sensor_{i}"] = {
                    # Branch Losses: Train and Validation
                    "BranchLossTrain": ["Multiline", [
                        f'Loss/Train/Encoder{i}',
                        f'Loss/Train/ProjectionHead{i}',
                        f'Loss/Train/ClassifierHead{i}'
                    ]],
                    "BranchLossVal": ["Multiline", [
                        f'Loss/Val/Encoder{i}',
                        f'Loss/Val/ProjectionHead{i}',
                        f'Loss/Val/ClassifierHead{i}'
                    ]],

                    # Classifier Performance: Train and Validation
                    "BranchClassifierPerformanceTrain": ["Multiline", [
                        f'Metrics/Train/Classifier_{i}/Accuracy',
                        f'Metrics/Train/Classifier_{i}/F1_Score_Macro',
                        f'Metrics/Train/Classifier_{i}/F1_Score_Weighted'
                    ]],
                    "BranchClassifierPerformanceVal": ["Multiline", [
                        f'Metrics/Val/Classifier_{i}/Accuracy',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Macro',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Weighted'
                    ]],

                    # Encoder Loss: Train and Validation
                    "EncoderLossTrainVal": ["Multiline", [
                        f'Loss/Train/Encoder{i}',
                        f'Loss/Val/Encoder{i}'
                    ]],

                    # Projection Head Loss: Train and Validation
                    "ProjectionHeadLossTrainVal": ["Multiline", [
                        f'Loss/Train/ProjectionHead{i}',
                        f'Loss/Val/ProjectionHead{i}'
                    ]],

                    # Classifier Head Loss: Train and Validation
                    "ClassifierHeadLossTrainVal": ["Multiline", [
                        f'Loss/Train/ClassifierHead{i}',
                        f'Loss/Val/ClassifierHead{i}'
                    ]],

                    # Accuracy: Train and Validation
                    "AccuracyTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier_{i}/Accuracy',
                        f'Metrics/Val/Classifier_{i}/Accuracy'
                    ]],

                    # F1 Score (Macro): Train and Validation
                    "F1ScoreMacroTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier_{i}/F1_Score_Macro',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Macro'
                    ]],

                    # F1 Score (Weighted): Train and Validation
                    "F1ScoreWeightedTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier_{i}/F1_Score_Weighted',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Weighted'
                    ]],

                    # Overall Classifier Performance Comparison
                    "OverallClassifierPerformance": ["Multiline", [
                        f'Metrics/Train/Classifier_{i}/Accuracy',
                        f'Metrics/Val/Classifier_{i}/Accuracy',
                        f'Metrics/Train/Classifier_{i}/F1_Score_Macro',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Macro',
                        f'Metrics/Train/Classifier_{i}/F1_Score_Weighted',
                        f'Metrics/Val/Classifier_{i}/F1_Score_Weighted'
                    ]]
                }

            layout['MultiSensorHeadClassifier'] =  {
                # MultiSensorHead Loss: Train and Validation
                "MultiSensorHeadLossTrainVal": ["Multiline", [
                    f'Loss/Train/MultiSensorHead0',
                    f'Loss/Val/MultiSensorHead0'
                ]],

                # MultiSensorHead Accuracy: Train and Validation
                "MultiSensorHeadAccuracyTrainVal": ["Multiline", [
                    f'Metrics/Train/MultiSensorHead0/Accuracy',
                    f'Metrics/Val/MultiSensorHead0/Accuracy'
                ]],

                # MultiSensorHead F1 Score (Macro): Train and Validation
                "MultiSensorHeadF1ScoreMacroTrainVal": ["Multiline", [
                    f'Metrics/Train/MultiSensorHead0/F1_Score_Macro',
                    f'Metrics/Val/MultiSensorHead0/F1_Score_Macro'
                ]],

                # MultiSensorHead F1 Score (Weighted): Train and Validation
                "MultiSensorHeadF1ScoreWeightedTrainVal": ["Multiline", [
                    f'Metrics/Train/MultiSensorHead0/F1_Score_Weighted',
                    f'Metrics/Val/MultiSensorHead0/F1_Score_Weighted'
                ]],

                # Overall MultiSensorHead Classifier Performance
                "MultiSensorHeadOverallPerformance": ["Multiline", [
                    f'Metrics/Train/MultiSensorHead0/Accuracy',
                    f'Metrics/Val/MultiSensorHead0/Accuracy',
                    f'Metrics/Train/MultiSensorHead0/F1_Score_Macro',
                    f'Metrics/Val/MultiSensorHead0/F1_Score_Macro',
                    f'Metrics/Train/MultiSensorHead0/F1_Score_Weighted',
                    f'Metrics/Val/MultiSensorHead0/F1_Score_Weighted'
                ]]
            }
            self.logger.define_custom_layout(layout)



    def freeze_complete_branch(self):
        """
    Checks if each branch has triggered the early stoppers for
    encoder, classifier, and projection head. 
    If so, freeze that entire branch's parameters.
    """
        for i in range(self.nsensor):
            # Check if all three stoppers have triggered AND the branch isn't already frozen
            EarlyStopperEncoder = self.EARLYSTOPPERS[f'Encoder{i}']
            EarlyStopperClassifierHead = self.EARLYSTOPPERS[f'ClassifierHead{i}']
            EarlyStopperProjectionHead = self.EARLYSTOPPERS[f'ProjectionHead{i}']


            if (EarlyStopperEncoder.early_stop and
                EarlyStopperClassifierHead.early_stop and
                EarlyStopperProjectionHead.early_stop and
                not self.FrozenBranches[i]):

                # Freeze encoder
                for param in self.MODELS[f'Encoder{i}'].parameters():
                    param.requires_grad = True

                # Freeze classifier head
                for param in self.MODELS[f'ClassifierHead{i}'].parameters():
                    param.requires_grad = True

                # Freeze projection head
                for param in self.MODELS[f'ProjectionHead{i}'].parameters():
                    param.requires_grad = True

                # Mark this branch as frozen
                self.FrozenBranches[i] = True
                print(f"Branch {i} is now frozen since all submodules triggered early stop.")

    
    def get_contrastive_loss(self, normal, rotated):
        """
        normal  : [batch_size, n_sensors, latent_dim]
        rotated : [batch_size, n_sensors, latent_dim]
        
        We interpret sensor i (for any batch entry) 
        as sharing the same label i. 
        """
        import torch

        bs, n_sensors, latent_dim = normal.shape

        # 1) Flatten along the batch dimension
        #    => shape [bs*n_sensors, latent_dim]
        normal_flat  = normal.reshape(bs * n_sensors, latent_dim)
        rotated_flat = rotated.reshape(bs * n_sensors, latent_dim)

        # 2) Build sensor labels [0..n_sensors-1], repeated for each batch entry
        #    => shape [bs*n_sensors]
        device = normal.device
        sensor_labels = torch.arange(n_sensors, device=device).unsqueeze(0).expand(bs, -1)
        sensor_labels = sensor_labels.reshape(-1)  # now [bs*n_sensors]

        # 3) Concatenate normal + rotated embeddings => [2 * bs * n_sensors, latent_dim]
        all_embeddings = torch.cat([normal_flat, rotated_flat], dim=0)

        # 4) Concatenate labels => [2 * bs * n_sensors]
        all_labels = torch.cat([sensor_labels, sensor_labels], dim=0)
        # print(all_embeddings.shape)
        # print(torch.unique(sensor_labels))

        # 5) Contrastive loss (NT-Xent) across all embeddings
        #    Each sensor i is a "class"; all sensor i's are pulled together
        ntxent_fn = NTXentLoss(temperature=0.1)
        loss_val = ntxent_fn(all_embeddings, all_labels)

        return loss_val





    def train_one_epoch(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {"ContrastiveLoss": 0.0 }
        running_loss = {"ContrastiveLoss": 0.0 }
        total_samples = {"ContrastiveLoss": 0.0 }


        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):
            # Move data to device
            samples = torch.unsqueeze(samples, 1).float()
            labels = labels.long()

            samples = samples.view(samples.size(0),   # bs
                       self.args.nsensor,# number of sensors
                       1,                 # keep this channel as 1
                       6,                 # group of 6 signals
                       samples.size(-1))  # window size
            

            seed1 = random.randrange(2**32 - 1)
            rot_transform = TriaxialRotationBatch(seed=seed1, verbose=False)
            rotated_samples = rot_transform(samples)


            sensor_samples = samples.float().to(self.args.device)
            rotated_samples = torch.Tensor(rotated_samples).float().to(self.args.device)

            # Zero gradients for all optimizers once per mini-batch
            for key, optimizer in self.OPTIMIZERS.items():
                optimizer.zero_grad()

            branch_results = {}
            branch_rotated_results = {}

            projections = torch.zeros(sensor_samples.size(0),sensor_samples.size(1), 50)
            projections_rotation = torch.zeros(rotated_samples.size(0),rotated_samples.size(1),50)
            for s in range(0,self.args.nsensor):


                # ------------------------------------------------
                # Forward pass for this sensor branch
                # ------------------------------------------------
                general_encoder = self.MODELS["CommonEncoder0"]
                encoder = self.MODELS[f"Encoder{self.MAPPER[self.args.dataset][s]}"]
                projection_head = self.MODELS[f"ProjectionHead{self.MAPPER[self.args.dataset][s]}"]

                GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples[:,s,...])
                EmbeddingsProjectionHead = encoder(GeneralEmbeddings)
                proj_out = projection_head(EmbeddingsProjectionHead)

                projections[:,s,...] = proj_out

                GeneralEmbeddings, LatentGeneralEncoder = general_encoder(rotated_samples[:,s,...])
                EmbeddingsProjectionHead = encoder(GeneralEmbeddings)
                proj_out = projection_head(EmbeddingsProjectionHead)

                projections_rotation[:,s,...] = proj_out


            # ----------------------------------------------------
            # 2B) Compute Contrastive Loss Across Sensors
            # ----------------------------------------------------
            
            contrastive_loss = self.get_contrastive_loss(projections,projections_rotation)
            contrastive_loss.backward()

            for s in range(self.args.nsensor):
                self.OPTIMIZERS[f"Encoder{self.MAPPER[self.args.dataset][s]}"].step()
                self.OPTIMIZERS[f"ProjectionHead{self.MAPPER[self.args.dataset][s]}"].step()
            # Update the common encoder optimizer
            self.OPTIMIZERS["CommonEncoder0"].step()

            running_loss["ContrastiveLoss"] += contrastive_loss * sensor_samples.size(0)
            total_samples["ContrastiveLoss"] += sensor_samples.size(0)

        average_loss["ContrastiveLoss"] = running_loss["ContrastiveLoss"] / total_samples["ContrastiveLoss"]
            

        return average_loss



    def validation(self, e):


        with torch.no_grad():

            # --------------------------------------------------------
            # 1) Freeze / unfreeze models as you currently do
            # --------------------------------------------------------
            average_loss = {"ContrastiveLoss": 0.0 }
            running_loss = {"ContrastiveLoss": 0.0 }
            total_samples = {"ContrastiveLoss": 0.0 }


            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):
                # Move data to device
                samples = torch.unsqueeze(samples, 1).float()
                labels = labels.long()

                samples = samples.view(samples.size(0),   # bs
                        self.args.nsensor,# number of sensors
                        1,                 # keep this channel as 1
                        6,                 # group of 6 signals
                        samples.size(-1))  # window size
                

                seed1 = random.randrange(2**32 - 1)
                rot_transform = TriaxialRotationBatch(seed=seed1, verbose=False)
                rotated_samples = rot_transform(samples)


                sensor_samples = samples.float().to(self.args.device)
                rotated_samples = torch.Tensor(rotated_samples).float().to(self.args.device)

                # Zero gradients for all optimizers once per mini-batch
                for key, optimizer in self.OPTIMIZERS.items():
                    optimizer.zero_grad()

                branch_results = {}
                branch_rotated_results = {}

                projections = torch.zeros(sensor_samples.size(0),sensor_samples.size(1), 50)
                projections_rotation = torch.zeros(rotated_samples.size(0),rotated_samples.size(1),50)
                for s in range(0,self.args.nsensor):


                    # ------------------------------------------------
                    # Forward pass for this sensor branch
                    # ------------------------------------------------
                    general_encoder = self.MODELS["CommonEncoder0"]
                    encoder = self.MODELS[f"Encoder{self.MAPPER[self.args.dataset][s]}"]
                    projection_head = self.MODELS[f"ProjectionHead{self.MAPPER[self.args.dataset][s]}"]

                    GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples[:,s,...])
                    EmbeddingsProjectionHead = encoder(GeneralEmbeddings)
                    proj_out = projection_head(EmbeddingsProjectionHead)

                    projections[:,s,...] = proj_out

                    GeneralEmbeddings, LatentGeneralEncoder = general_encoder(rotated_samples[:,s,...])
                    EmbeddingsProjectionHead = encoder(GeneralEmbeddings)
                    proj_out = projection_head(EmbeddingsProjectionHead)

                    projections_rotation[:,s,...] = proj_out


                # ----------------------------------------------------
                # 2B) Compute Contrastive Loss Across Sensors
                # ----------------------------------------------------
                
                contrastive_loss = self.get_contrastive_loss(projections,projections_rotation)

                running_loss["ContrastiveLoss"] += contrastive_loss * sensor_samples.size(0)
                total_samples["ContrastiveLoss"] += sensor_samples.size(0)

            average_loss["ContrastiveLoss"] = running_loss["ContrastiveLoss"] / total_samples["ContrastiveLoss"]

            return average_loss

    def soft_vote(self, predictions):
        """
        Performs soft voting by averaging probability distributions from multiple classifiers.
        Args:
            predictions (list of tensors): Each tensor should be of shape [batch_size, num_classes]
                containing probability scores for each class.
        Returns:
            torch.Tensor: Final predictions after soft voting.
        """
        # Stack predictions to get a tensor of shape (num_classifiers, batch_size, num_classes)
        predictions_stack = torch.stack(predictions, dim=0)

        # Average probabilities across classifiers (dimension 0)
        avg_probs = torch.mean(predictions_stack, dim=0)  # Shape: (batch_size, num_classes)

        # Get the final prediction per sample (class with highest average probability)
        final_preds = torch.argmax(avg_probs, dim=1)
        return final_preds

    def Tester(self):
        # Initialize metrics.
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key
        }
        classification_performance.update({"Classifier": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}
        target_list_1 = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        predictions_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}
        predictions_prob_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        softmax = nn.Softmax(dim=1)

        # Set models to train mode.
        for model in self.MODELS.values():
            model.eval()

        with torch.no_grad():

            for samples, labels, person in self.DATALOADERS['Test']:
                # Shift data to device.
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                # --- Forward Pass: Process all sensor branches in one loop ---
                branch_results = {}  # To store per-branch losses and outputs.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue

                    sensor_samples = torch.zeros(samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3))
                    sensor_labels = torch.zeros(samples.size(0)*len(sensor_index.keys()))
                    for enum, (key, indices) in enumerate(sensor_index.items()):
                        # Extract sensor-specific data
                        sensor_samples[samples.size(0)*(enum):samples.size(0)*(enum+1),:,:,:] = samples[:, :, indices, :]
                        sensor_labels[samples.size(0)*(enum):samples.size(0)*(enum+1)] = labels[:]

                    assert sensor_samples.size(2) == 6
                    sensor_samples = sensor_samples.float().to(self.device)
                    sensor_labels = sensor_labels.long().to(self.device)

                    # Retrieve sensor-specific models.
                    GeneralEncoder = self.MODELS[f"CommonEncoder0"]
                    encoder = self.MODELS[f"Encoder{id}"]
                    classifier_head = self.MODELS[f"ClassifierHead{id}"]
                    projection_head = self.MODELS[f"ProjectionHead{id}"]

                    # Compute embeddings.
                    CommonEmbeddings,latent = GeneralEncoder(sensor_samples)
                    embeddings = encoder(CommonEmbeddings)
                    # Compute classifier output and classification loss.
                    class_out = classifier_head(embeddings)
                    if len(class_out.shape) ==1:
                        class_out = torch.unsqueeze(class_out,0)
                    loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)
                    # Compute projection outputs.
                    proj_out = projection_head(embeddings)

                    # Store branch outputs.
                    branch_results[id] = {
                        'loss_class': loss_class,
                        'classifier_out': class_out,
                        'projection_out': proj_out,
                        'labels': sensor_labels
                    }

                # Here we combine the branch's classification and NPairs losses.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue

                    # Collect targets and predictions for metrics.
                    target_list[f"ClassifierHead{id}"].append(branch_results[id]['labels'].detach().cpu().numpy())
                    predictions_list[f"ClassifierHead{id}"].append(
                        torch.argmax(softmax(branch_results[id]['classifier_out']), dim=1)
                        .detach().cpu().numpy()
                    )

                    predictions_prob_list[f"ClassifierHead{id}"].append(softmax(branch_results[id]['classifier_out']).detach().cpu().numpy()
                    )
                    total_samples[f"ClassifierHead{id}"] += branch_results[id]['labels'].shape[0]
                target_list_1[f"ClassifierHead1"].append(labels.detach().cpu().numpy())

            # --- Compute Performance Metrics per Branch After the Epoch ---
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                branch_key = f'ClassifierHead{id}'
                y_true = np.concatenate(target_list[branch_key])
                y_pred = np.concatenate(predictions_list[branch_key])
                y_prob_pred = np.concatenate(predictions_prob_list[branch_key])
                labels_unique = np.unique(y_true)
                print(f"We are in {branch_key}")
                print(f"The y_true is {y_true.shape}")
                print(f"The y_pred is {y_pred.shape}")


                classification_performance[branch_key]['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[branch_key]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[branch_key]['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )

            print(classification_performance)


            # --- Compute Performance Metrics per Branch After the Epoch ---
            aux = []
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue
                
                branch_key = f'ClassifierHead{id}'
                if len(sensor_index.keys()) == 1:
                    print(torch.Tensor(np.concatenate(predictions_prob_list[branch_key])).size())
                    aux.append(torch.Tensor(np.concatenate(predictions_prob_list[branch_key])))
                else:
                    num_sensors = len(sensor_index.keys())
                    sensors = {a:[] for a in range(num_sensors)}
                    
                    index = 0
                    total_len = np.concatenate(predictions_prob_list[branch_key]).shape[0]

                    sensor_id = 0  # Start with sensor 0, and increment to distribute data
                    all_data = np.concatenate(predictions_prob_list[branch_key])

                    while index < total_len:
                        # If we do not have enough data left for a full block:
                        if index + self.bs * num_sensors > total_len:
                            # You can decide how to handle the incomplete batch. Options:
                            # 1) Break and ignore incomplete
                            # break

                            remaining_data = (total_len - index) // num_sensors
                            for sen in range(0, num_sensors):
                                # We have at least 'bs' samples
                                block = all_data[(index+(sen*remaining_data)):(index+((sen+1)*remaining_data))]
                                sensors[sen].append(block)
                            index = total_len
                            break
                        else:
                            for sen in range(0, num_sensors):
                                # We have at least 'bs' samples
                                block = all_data[(index+(sen*self.bs)):(index+((sen+1)*self.bs))]
                                sensors[sen].append(block)
                            index += self.bs*num_sensors
                    aux_1 = []
                    for k, v in sensors.items():
                        print(f"For sensor {k} we got {np.concatenate(v).shape}")
                        aux_1.append(np.concatenate(v)[np.newaxis,:,:])
                    aux.append(torch.Tensor(np.mean(np.vstack(aux_1), axis=0)))
                
            y_true = np.concatenate(target_list_1['ClassifierHead1'])

            print(f"The y_true is {y_true.shape}")


            y_pred = self.soft_vote(aux)
            classification_performance['Classifier']['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance['Classifier']['Accuracy'] = accuracy_score(
                y_true=y_true, y_pred=y_pred
            )

            print(f"The y_true is {y_true.shape}")

            print(classification_performance)

        return classification_performance

    def save_model(self, model, name, paths):
        if not os.path.exists(paths):
            # Create the directory
            os.makedirs(paths)
            print(f'Directory {paths} created')
        else:
            print(f'Directory {paths} already exists')
        torch.save(model, name)

    def freeze_encoders(self):
        """
        Freezes (no gradient updates) all models whose name contains 'Encoder'.
        Optionally sets them to eval mode.
        """
        for model_name, model in self.MODELS.items():
            if "Encoder" in model_name:
                # Freeze parameters
                for param in model.parameters():
                    param.requires_grad = False
                # Optionally set to eval() if you don't want batchnorm or dropout updates
                model.eval()
    


    def train_multi_sensor_one_epoch(self,it):
        """
        Performs one epoch of training using:
        - Multiple sensor encoders (which might be frozen/detached)
        - An attention block to fuse the sensor embeddings
        - A multi-sensor classifier head for final classification

        Returns:
            classification_metrics (dict): e.g., containing 'Accuracy', 'F1_Score', etc.
            avg_loss (float): average training loss over the epoch
        """

        # Set modules to train mode (unless encoders are frozen, you can set them to eval mode).
        # Example: if encoders are frozen, you might do:
        for key, model in self.MODELS.items():
            if "Encoder" not in key:  # let classifier, attention block, etc. be in training mode
                model.train()
            else:
                model.eval()  # if you've frozen the encoders

        # Retrieve the DataLoader for training (adjust the key if needed).
        train_loader = self.DATALOADERS['Train']


        # If you are using a single optimizer for everything, fine. If you have multiple, adjust accordingly.
        optimizerMultiSensor = self.OPTIMIZERS['MultiSensorHead0']  # or whatever name you used
        optimizerSensorAttention = self.OPTIMIZERS['SensorAttention0']  # or whatever name you used

        total_loss = 0.0
        correct = 0
        total_samples = 0
        target_list, predictions_list = [], []
        softmax = nn.Softmax(dim=1)
        # Loop over batches
        for batch_idx, (inputs, labels, person) in enumerate(train_loader):
            inputs = torch.unsqueeze(inputs, 1).float().to(self.device)
            labels = labels.long().to(self.device)

            # Clear gradients
            optimizerMultiSensor.zero_grad()
            optimizerSensorAttention.zero_grad()

            # ---- 1) Forward pass through each sensor encoder ----
            #    Suppose NSensors is your total number of sensors.
            #    inputs might have shape (batch_size, NSensors, channels, seq_len) or similar.
            #    Adjust indexing based on how you feed each sensor.
            sensor_embeddings = []
            for id, (sensor_name, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor_name == "NSensors":
                    continue

                # Extract data for this sensor along the appropriate dimension.
                # For example, if the sensor dimension is 2:
                sensor_samples = inputs[:, :, sensor_index, :].clone()

                # Pass through the corresponding encoder. If encoders are frozen, this output is detached anyway.
                GeneralEmbeddings,latent = self.MODELS[f"CommonEncoder0"](sensor_samples) 
                encoder_out = self.MODELS[f"Encoder{id}"](GeneralEmbeddings,latent)
                # You can also explicitly detach if you like:
                # encoder_out = encoder_out.detach()

                sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

            # ---- 2) Stack or concatenate embeddings for the attention block ----
            # We'll assume the attention block expects shape: (batch_size, NSensors, d)
            # If each encoder_out is (batch_size, d), stack along dim=1:
            Z = torch.stack(sensor_embeddings, dim=1)  # (batch_size, NSensors, d)

            # ---- 3) Fused representation via attention block ----
            # We'll assume you have something like self.MODELS["AttentionBlock"]
            # that returns (z_fused, attention_weights)
            z_fused, attention_weights = self.MODELS["SensorAttention0"](Z)  # shape (batch_size, d_fused)

            # ---- 4) Classify using the multi-sensor classifier head ----
            # If you have multiple heads (MultiSensorClassifierHead0, etc.),
            # pick the one you want. Here, assume just one named "MultiSensorClassifierHead"
            logits = self.MODELS["MultiSensorHead0"](z_fused)  # shape (batch_size, n_classes)

            # ---- 5) Compute classification loss ----
            loss = self.CRITERIONS['CriterionClassifierHead'](logits, labels)

            # Backprop
            loss.backward()
            optimizerMultiSensor.step()
            optimizerSensorAttention.step()

            # ---- 6) Track metrics ----
            total_loss += loss.item() * inputs.size(0)

            # E.g. for accuracy:
            _, preds = torch.max(softmax(logits), dim=1)

            predictions_list.append(preds.detach().cpu().numpy())
            target_list.append(labels.detach().cpu().numpy())


            correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            avg_weights = attention_weights.mean(dim=0).detach().cpu().numpy()

        # Compute average loss
        y_true = np.concatenate(target_list)
        y_pred = np.concatenate(predictions_list)
        labels_unique = np.unique(y_true)

        classification_performance = {
            'MultiSensorHead0': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}}

        classification_performance['MultiSensorHead0']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance['MultiSensorHead0']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance['MultiSensorHead0']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
        )

        avg_loss = total_loss / total_samples

        # # Create the figure and axes
        # fig, ax = plt.subplots(figsize=(6, 4))

        # ax.bar(range(len(avg_weights)), avg_weights, color='blue')
        # ax.set_xlabel("Sensor")
        # ax.set_ylabel("Avg Attention Weight")
        # ax.set_title("Average Attention Distribution Across Batch")

        # # Save the figure as a PNG
        # path_attention_weights = DATA_PATH + f"checkpoints/{self.dataset}/{self.experiment}/{self.seed}"
        # if not os.path.exists(path_attention_weights):
        #     # Create the directory
        #     os.makedirs(path_attention_weights)
        #     print(f'Directory {path_attention_weights} created')
        # else:
        #     print(f'Directory {path_attention_weights} already exists')
        # plt.savefig(DATA_PATH + f"checkpoints/{self.dataset}/{self.experiment}/{self.seed}/avg_attention_train{it}.png", dpi=300, bbox_inches='tight')

        # # (Optionally) close the figure to release memory if running in a loop
        # plt.close(fig)


        return classification_performance, avg_loss, avg_weights

    def validation_multi_sensor_one_epoch(self, it):
        """
        Performs one epoch of training using:
        - Multiple sensor encoders (which might be frozen/detached)
        - An attention block to fuse the sensor embeddings
        - A multi-sensor classifier head for final classification

        Returns:
            classification_metrics (dict): e.g., containing 'Accuracy', 'F1_Score', etc.
            avg_loss (float): average training loss over the epoch
        """

        # Set modules to train mode (unless encoders are frozen, you can set them to eval mode).
        # Example: if encoders are frozen, you might do:
        for key, model in self.MODELS.items():
            if "Encoder" not in key:  # let classifier, attention block, etc. be in training mode
                model.eval()
            else:
                model.eval()  # if you've frozen the encoders

        # Retrieve the DataLoader for training (adjust the key if needed).
        train_loader = self.DATALOADERS['Validation']


        total_loss = 0.0
        correct = 0
        total_samples = 0
        target_list, predictions_list = [], []
        softmax = nn.Softmax(dim=1)
        with torch.no_grad():
            # Loop over batches
            for batch_idx, (inputs, labels, person) in enumerate(train_loader):
                inputs = torch.unsqueeze(inputs, 1).float().to(self.device)
                labels = labels.long().to(self.device)

                # ---- 1) Forward pass through each sensor encoder ----
                #    Suppose NSensors is your total number of sensors.
                #    inputs might have shape (batch_size, NSensors, channels, seq_len) or similar.
                #    Adjust indexing based on how you feed each sensor.
                sensor_embeddings = []
                for id, (sensor_name, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor_name == "NSensors":
                        continue

                    # Extract data for this sensor along the appropriate dimension.
                    # For example, if the sensor dimension is 2:
                    sensor_samples = inputs[:, :, sensor_index, :].clone()

                    # Pass through the corresponding encoder. If encoders are frozen, this output is detached anyway.
                    GeneralEmbeddings,latent = self.MODELS[f"CommonEncoder0"](sensor_samples) 
                    encoder_out = self.MODELS[f"Encoder{id}"](GeneralEmbeddings,latent)
                    # You can also explicitly detach if you like:
                    # encoder_out = encoder_out.detach()

                    sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

                # ---- 2) Stack or concatenate embeddings for the attention block ----
                # We'll assume the attention block expects shape: (batch_size, NSensors, d)
                # If each encoder_out is (batch_size, d), stack along dim=1:
                Z = torch.stack(sensor_embeddings, dim=1)  # (batch_size, NSensors, d)

                # ---- 3) Fused representation via attention block ----
                # We'll assume you have something like self.MODELS["AttentionBlock"]
                # that returns (z_fused, attention_weights)
                z_fused, attention_weights = self.MODELS["SensorAttention0"](Z)  # shape (batch_size, d_fused)

                # ---- 4) Classify using the multi-sensor classifier head ----
                # If you have multiple heads (MultiSensorClassifierHead0, etc.),
                # pick the one you want. Here, assume just one named "MultiSensorClassifierHead"
                logits = self.MODELS["MultiSensorHead0"](z_fused)  # shape (batch_size, n_classes)

                # ---- 5) Compute classification loss ----
                loss = self.CRITERIONS['CriterionClassifierHead'](logits, labels)

                # ---- 6) Track metrics ----
                total_loss += loss.item() * inputs.size(0)

                # E.g. for accuracy:
                _, preds = torch.max(softmax(logits), dim=1)
                predictions_list.append(preds.detach().cpu().numpy())
                target_list.append(labels.detach().cpu().numpy())
                correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
                avg_weights = attention_weights.mean(dim=0).detach().cpu().numpy()

        # Compute average loss
        avg_loss = total_loss / total_samples
        # Compute average loss
        y_true = np.concatenate(target_list)
        y_pred = np.concatenate(predictions_list)
        labels_unique = np.unique(y_true)

        classification_performance = {'MultiSensorHead0': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}}

        classification_performance['MultiSensorHead0']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance['MultiSensorHead0']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance['MultiSensorHead0']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
        )
    #     # Create the figure and axes
    #     fig, ax = plt.subplots(figsize=(6, 4))

    #     ax.bar(range(len(avg_weights)), avg_weights, color='blue')
    #     ax.set_xlabel("Sensor")
    #     ax.set_ylabel("Avg Attention Weight")
    #     ax.set_title("Average Attention Distribution Across Batch")

    #    # Save the figure as a PNG
    #     path_attention_weights = DATA_PATH + f"checkpoints/{self.dataset}/{self.experiment}/{self.seed}"
    #     if not os.path.exists(path_attention_weights):
    #         # Create the directory
    #         os.makedirs(path_attention_weights)
    #         print(f'Directory {path_attention_weights} created')
    #     else:
    #         print(f'Directory {path_attention_weights} already exists')
    #     plt.savefig(DATA_PATH + f"checkpoints/{self.dataset}/{self.experiment}/{self.seed}/avg_attention_validation{it}.png", dpi=300, bbox_inches='tight')

    #     # (Optionally) close the figure to release memory if running in a loop
    #     plt.close(fig)




        return classification_performance, avg_loss, avg_weights

    def TesterMultiSensor(self):
        """
        Test method for multi-sensor classification using:
        - Multiple encoders (one per sensor).
        - A sensor attention module for fusing the sensor embeddings.
        - One or more MultiSensorClassifierHead(s) for final classification.

        Returns:
            classification_performance (dict): Contains Accuracy, F1 scores, etc.
        """
        # ----- 1) Initialize metrics & containers -----
        # We'll store predictions and targets for each MultiSensorClassifierHead.
        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'MultiSensorHead' in key
        }
        target_list = {key: [] for key in self.MODELS if 'MultiSensorHead' in key}
        predictions_list = {key: [] for key in self.MODELS if 'MultiSensorHead' in key}
        predictions_prob_list = {key: [] for key in self.MODELS if 'MultiSensorHead' in key}

        softmax = nn.Softmax(dim=1)

        # ----- 2) Set models to eval mode -----
        for model in self.MODELS.values():
            model.eval()

        # ----- 3) No gradient computation -----
        with torch.no_grad():
            # Retrieve your test dataloader (adjust the key if needed).
            for samples, labels, person in self.DATALOADERS['Test']:
                # Move data to device
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)

                # (Optional) shape adjustments if your data is shaped like (batch_size, 1, 6, window_size).
                # Do the same unsqueeze steps if required by your pipeline:
                # samples = torch.unsqueeze(samples, 1)  # if your pipeline needs this

                # ----- 4) Gather encoder outputs for each sensor -----
                sensor_embeddings = []
                for id, (sensor_name, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor_name == "NSensors":
                        continue

                    # Extract data for this sensor along the appropriate dimension.
                    # For example, if the sensor dimension is 2:
                    sensor_samples = samples[:, :, sensor_index, :].clone()

                    # Pass through the corresponding encoder. If encoders are frozen, this output is detached anyway.
                    GeneralEmbedding,latent = self.MODELS[f"CommonEncoder0"](sensor_samples) 
                    encoder_out = self.MODELS[f"Encoder{id}"](GeneralEmbedding,latent)
                    # You can also explicitly detach if you like:
                    # encoder_out = encoder_out.detach()

                    sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

                # ----- 5) Fuse via attention block -----
                # Stack sensor embeddings => shape (batch_size, num_sensors, d)
                Z = torch.stack(sensor_embeddings, dim=1).to(self.device)
                # Suppose your attention module is "AttentionBlock"
                # Return (z_fused, attention_weights) or however it's defined
                z_fused, att_weights = self.MODELS["SensorAttention0"](Z)  # (batch_size, d_fused), (batch_size, num_sensors)

                # ----- 6) Forward pass each MultiSensorClassifierHead -----
                # You might have one or multiple. We loop over them:
                for key in self.MODELS:
                    if 'MultiSensorHead' in key:
                        logits = self.MODELS[key](z_fused)   # shape (batch_size, n_classes)
                        probs = softmax(logits)             # shape (batch_size, n_classes)
                        preds = torch.argmax(probs, dim=1)  # shape (batch_size,)

                        # Collect predictions & targets for metric computation
                        target_list[key].append(labels.cpu().numpy())
                        predictions_list[key].append(preds.cpu().numpy())
                        predictions_prob_list[key].append(probs.cpu().numpy())

        # ----- 7) Compute performance metrics per MultiSensorClassifierHead -----
        for key in classification_performance.keys():
            y_true = np.concatenate(target_list[key])
            y_pred = np.concatenate(predictions_list[key])
            y_prob = np.concatenate(predictions_prob_list[key])

            labels_unique = np.unique(y_true)

            classification_performance[key]['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance[key]['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance[key]['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_pred)

        print(classification_performance)
        return classification_performance




    def train(self):
        log("Training starts", "Training")
        stop_training = False

        self.schedulers = {}
        for key, optimizer in self.OPTIMIZERS.items():
            self.schedulers[key] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # monitor for a decrease in loss
                factor=0.5,  # multiply LR by this factor on plateau
                patience=10,  # number of epochs to wait before reducing LR
                verbose=True
            )
        for e in range(self.epochs):
            loss = self.train_one_epoch(e)
            print(loss)
           
            if e % 1 == 0:
                # Run validation every 5 epochs.
                loss = self.validation(e)
                print(loss)


        # Majority voting function
    def majority_vote(self,predictions):
        """
        Performs majority voting on a list of predictions from multiple classifiers.
        Args:
            predictions (list of tensors): List of tensors containing predictions from each model.
        Returns:
            torch.Tensor: Final predictions after majority voting.
        """
        predictions_stack = torch.vstack(predictions)  # Shape: (num_models, batch_size)
        print(predictions_stack.shape)
        majority_preds, _ = torch.mode(predictions_stack, dim=0)  # Compute majority vote
        return majority_preds


    # # ----------------------- Evaluation Function ----------------------- #
    # def Tester(self):
    #     """
    #     Evaluates multiple MLP classifiers using majority voting.
    #     """
    #     Encoders = [value for a, value in self.MODELS.items() if 'Encoder' in a]  # List of Encoder models
    #     ClassifierHeads = [value for a, value in self.MODELS.items() if 'ClassifierHead' in a]  # List of Classifier models
    #     TestDataloader = self.DATALOADERS['Test']
    #
    #
    #
    #     # First, filter out the models that match the condition.
    #     # First, filter out the models that match the condition.
    #     classifier_keys = [key for key in self.MODELS if 'ClassifierHead' in key]
    #
    #     classification_performance = {
    #         'Classifier': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
    #     }
    #
    #     # Now, create dictionaries with keys 0 to N-1 (where N is the number of matching models).
    #     target_list = {i: [] for i in range(len(classifier_keys))}
    #     predictions_list = {i: [] for i in range(len(classifier_keys))}
    #
    #     softmax = nn.Softmax(dim=1)
    #
    #     # Set models to evaluation mode
    #     for enc, classi in zip(Encoders,ClassifierHeads):
    #         enc.eval()
    #         classi.eval()
    #
    #     with torch.no_grad():
    #         for samples, labels, person in TestDataloader:
    #             # Shift data to device.
    #             samples = torch.unsqueeze(samples, 1).float().to(args.device)
    #             labels = labels.long().to(args.device)
    #             if len(samples.shape) == 2:
    #                 samples = torch.unsqueeze(samples, 0)
    #                 labels = torch.unsqueeze(labels, 0)
    #
    #             branch_results = {}
    #             for id, classifier in enumerate(ClassifierHeads):
    #                 embeddings = Encoders[id](samples)
    #                 class_out = classifier(embeddings)
    #
    #                 predictions_list[id].append(torch.argmax(softmax(class_out), dim=1).detach().cpu().numpy())
    #                 target_list[id].append(labels.detach().cpu().numpy())
    #
    #     for id,classifier in enumerate(ClassifierHeads):
    #         y_true = np.concatenate(target_list[id])
    #
    #     all_sensor_predictions = []  # This will be a list of tensors, one tensor per sensor
    #
    #     for sensor_id in predictions_list:
    #         # Convert each prediction to a tensor if needed and combine batches
    #         sensor_preds = [
    #             torch.tensor(pred) if not torch.is_tensor(pred) else pred
    #             for pred in predictions_list[sensor_id]
    #         ]
    #
    #         # If predictions were gathered in multiple batches, concatenate them along the batch dimension.
    #         # If there's only one batch, use it directly.
    #         if len(sensor_preds) > 1:
    #             sensor_preds_combined = torch.cat(sensor_preds, dim=0)
    #         else:
    #             sensor_preds_combined = sensor_preds[0]
    #
    #         # Append the combined predictions for this sensor
    #         all_sensor_predictions.append(sensor_preds_combined)
    #
    #
    #     y_pred = self.majority_vote(all_sensor_predictions)
    #     classification_performance['Classifier']['F1_Score_Macro'] = f1_score(
    #         y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
    #     )
    #     classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(
    #         y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
    #     )
    #     classification_performance['Classifier']['Accuracy'] = accuracy_score(
    #         y_true=y_true, y_pred=y_pred
    #     )
    #
    #     return classification_performance


def print_results(classification_performance):
    # Retrieve classifier metrics from the dictionaries
    classifier_metrics = classification_performance.get('Classifier', {})

    # Prepare data for tabulation
    table_data = [
        ["F1 Score (Macro)", classifier_metrics.get("F1_Score_Macro", "N/A")],
        ["F1 Score (Weighted)", classifier_metrics.get("F1_Score_Weighted", "N/A")],
        ["Accuracy", classifier_metrics.get("Accuracy", "N/A")]
    ]

    # Print the table using a fancy grid format
    print(tabulate(table_data, headers=["Metric", "Value"], tablefmt="fancy_grid"))




def set_random_seed(SEED):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False




if __name__ == '__main__':
    args = args_parse()
    set_random_seed(args.seed)
    dataset_sensors = _get_sensors_indices(args.dataset)
    NSensors = dataset_sensors['NSensors']

    MODELS = {f"Encoder{a}":SpecializedEncoderCNN(6, args.nclass,args) for a in range(NSensors) }
    MODELS.update({f"ClassifierHead{a}": ClassifierHead(128, args) for a in range(NSensors)})
    MODELS.update({f"ProjectionHead{a}": ProjectionHead(128, args = args) for a in range(NSensors)})
    MODELS.update({f"CommonEncoder0": CommonEnocderCNN(6, args.nclass, args)})
    MODELS.update({f"MultiSensorHead0": ClassifierHead(128, args)})
    MODELS.update({f"SensorAttention0": SensorAttention(128, 64)})
    MODELS.update({f"SensorPositionHead0": SensorPositionHead(128, args)})
 


    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        'CriterionProjectioHead':NTXentLoss(temperature = 0.1),
        'CriterionSharedEncoder':SupConLoss(temperature = 0.1)
    }

    OPTIMIZER = {}

    for name, model in MODELS.items():
        if ('ClassifierHead' in name or 'ProjectionHead' in name or 'Encoder' in name) and 'CommonEncoder0' not in name:
            OPTIMIZER[name] = Adam(model.parameters(), lr = args.lr*0.1, weight_decay=1e-5)
        
        else:
            OPTIMIZER[name] = Adam(model.parameters(), lr = args.lr, weight_decay=1e-5)


    DATALOADERS = get_dataset_h5(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    # classification_performance= Trainer.Tester()


    # print(classification_performance)

    # print_results(classification_performance)
