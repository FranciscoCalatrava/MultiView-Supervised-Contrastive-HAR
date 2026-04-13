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
from utils.functions import EarlyStoppingLoss as EarlyStopping
import itertools
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning.losses import NTXentLoss, IntraPairVarianceLoss, MultiSimilarityLoss, CircleLoss,SupConLoss
from utils.AugmentationBlock import AugmentationPipeline
from utils.Transformations import TriaxialRotation

from torchviz import make_dot
import copy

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
        axes = np.repeat([[0., 0., 1.]], N, axis=0) 
        angles = np.random.uniform(low=-np.pi/15, high=np.pi/15, size=(N,))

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
        self.OPTIMIZERSStep1 = {}
        self.OPTIMIZERSStep2 = {}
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
            self.OPTIMIZERSStep1[key] = optimizer
        for key, value in vars(args).items():
            setattr(self, key, value)



        self.EARLYSTOPPERSStep1 = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH, mode = 'min', name_checkpoint = 'checkpoint_step1')
        self.EARLYSTOPPERSStep2 = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH, mode = 'max', name_checkpoint = 'checkpoint_step2')
        self.FrozenBranches = {a:False for a in range(self.nsensor)}



        self.MAPPER = {'PAMAP2':{0:0,1:1,2:2}, 'DSADS':{0:0,1:1,2:1,3:2,4:2}, 'REALDISP':{0:0,1:0,2:1,3:1,4:2}, 'MHEALTH':{0:0,1:1}}
        self.l = NTXentLoss(temperature = 0.1)
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        self.SAVE_PATH = f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/'
        self.nt_xent = NTXentLoss(temperature=0.1)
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

    
    def get_contrastive_loss(self,normal, rotated):
        loss = []
        
        for b in range(self.args.bs):
            normal_samples = normal[b,...]
            
            nsensor, latent_dim = normal_samples.shape
            labels = torch.arange(nsensor, device=self.args.device)
            embeddings = torch.cat([normal_samples,rotated[0][b,...]], dim=0)  # => [N, latent_dim]
            labels = labels.repeat(len(rotated)+1)

            # print(labels)
            

            loss.append(self.l(embeddings, labels))
        

        return torch.stack(loss).mean()


    def barlow_twins(self,z1, z2, lambd=0.01):
        """z1, z2 : [N, D]  (N = B·S)"""




        # z*: [B, S, D]
        z1 = (z1 - z1.mean((0,1), keepdim=True)) / z1.std((0,1), keepdim=True)
        z2 = (z2 - z2.mean((0,1), keepdim=True)) / z2.std((0,1), keepdim=True)

        # cross-corr per sensor
        c = torch.einsum('bsd,bsf->sdf', z1, z2) / z1.size(0)   # [S, D, D]

        diag = torch.diagonal(c, dim1=-2, dim2=-1)     # [S, D]
        on_diag  = (diag - 1).pow(2).sum()

        off_diag = (c.pow(2).sum() - diag.pow(2).sum())   # subtract the diagonal
        return on_diag + lambd * off_diag




    def train_one_epoch(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        target_list = {
            key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        predictions_list = {
            key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'

        # self.freeze_complete_branch()  # Your custom function

        # Set models to train/eval mode depending on frozen status
        for key, model in self.MODELS.items():
            match = re.search(pattern, key)
            if match:
                number = int(match.group())
                print(f"Model: {key}, Number: {number}")
            else:
                print(f"Model: {key}, Number not found")

            if self.FrozenBranches[number]:
                model.eval()
                print(f"TRAIN: Model {key} is on evaluation mode (frozen)")
            else:
                model.train()
                print(f"TRAIN: Model {key} is on training mode")

        # # If all branches are frozen, exit early
        # if all(self.FrozenBranches[b] for b in self.FrozenBranches):
        #     print(f"All branches have been frozen at epoch {e}. Stopping training.")
        #     return classification_performance, average_loss

        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):
            # Move data to device
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            if len(samples.shape) == 2:
                samples = torch.unsqueeze(samples, 0)
                labels = torch.unsqueeze(labels, 0)

            # Zero gradients for all optimizers once per mini-batch
            for key, optimizer in self.OPTIMIZERS.items():
                optimizer.zero_grad()

            # ----------------------------------------------------
            # 2A) Single loop over sensors to compute outputs for each branch
            # ----------------------------------------------------
            branch_results = {}
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                # print(f"The input samples without treatment are: {samples.size()}")
                # print(f"The input labels without treatment are: {labels.size()}")

                # print(f"The sensor index keys are {sensor_index.keys()}")
                # print(f"The sensor index keys are {len(sensor_index.keys())}")

                sensor_samples = torch.empty(samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3), dtype = torch.float32)
                sensor_labels = torch.empty(samples.size(0)*len(sensor_index.keys()),dtype = torch.long)
                

                # print(f"The empty input without treatment are: {sensor_samples.size()}")
                # print(f"The empty labels without treatment are: {sensor_labels.size()}")

                for enum, (key, indices) in enumerate(sensor_index.items()):
                    # Extract sensor-specific data
                    sensor_samples[samples.size(0)*(enum):samples.size(0)*(enum+1),:,:,:] = samples[:, :, indices, :]
                    sensor_labels[samples.size(0)*(enum):samples.size(0)*(enum+1)] = labels[:]

                sensor_samples = sensor_samples.float().to(self.device)
                sensor_labels = sensor_labels.long().to(self.device)

                assert not torch.any(sensor_samples.isnan()), "Sensor samples contain NaNs"
                assert not torch.any(sensor_labels.isnan()), "Sensor labels contain NaNs"
                assert sensor_samples.size() == (samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3)), "Incorrect sensor_samples size"
                # print(sensor_labels.size())
                # print(labels.size(0)*len(sensor_index.keys()))
                assert sensor_labels.size(0) == (labels.size(0)*len(sensor_index.keys())), "Incorrect sensor_labels size"


                if self.args.DataAugmentation:
                    # --- Data Augmentation: Jitter ---
                    jitter_prob = 0.2
                    batch_size = sensor_samples.shape[0]
                    jitter_mask = torch.rand(batch_size, device=sensor_samples.device) < jitter_prob
                    aug_indices = torch.nonzero(jitter_mask, as_tuple=False).squeeze(1)
                    if aug_indices.numel() > 0:
                        samples_to_augment = sensor_samples[aug_indices]
                        noise_std = 0.1 * samples_to_augment.std(dim=(1, 2, 3), keepdim=True)
                        jitter_noise = torch.randn_like(samples_to_augment) * noise_std
                        augmented_samples = samples_to_augment + jitter_noise
                        augmented_labels = sensor_labels[aug_indices]
                        sensor_samples = torch.cat([sensor_samples, augmented_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, augmented_labels], dim=0)

                    # --- Data Augmentation: Flip ---
                    flip_prob = 0.2
                    batch_size = sensor_samples.size(0)
                    flip_mask_batch = torch.rand(batch_size, device=sensor_samples.device) < flip_prob
                    flip_indices = torch.nonzero(flip_mask_batch, as_tuple=False).squeeze(1)
                    if flip_indices.numel() > 0:
                        samples_to_flip = sensor_samples[flip_indices].clone()
                        labels_to_flip = sensor_labels[flip_indices]
                        n_flip = samples_to_flip.size(0)
                        channel_flip_prob = 0.5
                        num_channels = samples_to_flip.shape[2]
                        channel_mask = torch.rand(n_flip, num_channels, device=samples_to_flip.device) < channel_flip_prob
                        channel_mask = channel_mask.view(n_flip, 1, num_channels, 1).expand(
                            n_flip, 1, num_channels, samples_to_flip.shape[3]
                        )
                        flipped_samples = torch.where(channel_mask, -samples_to_flip, samples_to_flip)
                        sensor_samples = torch.cat([sensor_samples, flipped_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, labels_to_flip], dim=0)

                # ------------------------------------------------
                # Forward pass for this sensor branch
                # ------------------------------------------------
                general_encoder = self.MODELS["CommonEncoder0"]
                encoder = self.MODELS[f"Encoder{id}"]
                classifier_head = self.MODELS[f"ClassifierHead{id}"]
                projection_head = self.MODELS[f"ProjectionHead{id}"]

                GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples)
                EmbeddingsClassifierHead = encoder(GeneralEmbeddings)
                # For projection, detach to block gradients to the general encoder
                EmbeddingsProjectionHead = encoder(GeneralEmbeddings.detach())

                # Classification branch
                class_out = classifier_head(EmbeddingsClassifierHead)
                if(sensor_samples.shape[0] == 1):
                    class_out = torch.unsqueeze(class_out,0) 
                loss_class = (
                    self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)
                    * self.WClassifier
                )
                # Projection branch output
                proj_out = projection_head(EmbeddingsProjectionHead)

                branch_results[id] = {
                    'loss_class': loss_class,
                    'classifier_out': class_out,
                    'labels': sensor_labels,
                    'ProjectionHeadOutput': proj_out,
                    'LatentGeneralEncoder': LatentGeneralEncoder,
                }

                # Optionally update running loss and sample counts (for reporting)
                running_loss[f"CommonEncoder0"] += loss_class.item()
                running_loss[f"Encoder{id}"] += loss_class.item()
                running_loss[f"ClassifierHead{id}"] += loss_class.item()
                running_loss[f"ProjectionHead{id}"] += loss_class.item()
                total_samples[f"ClassifierHead{id}"] += sensor_labels.size(0)

            # ----------------------------------------------------
            # 2B) Compute Contrastive Loss Across Sensors
            # ----------------------------------------------------
            all_embeddings = []
            all_GeneralEmbeddings = []
            all_labels = []
            all_labels_contrastive_shared_encoder = []
            num_sensors = len(branch_results)

            for sensor_id in branch_results:
                proj_out = branch_results[sensor_id]['ProjectionHeadOutput']
                activities = branch_results[sensor_id]['labels'].long()
                # Normalize projection output
                proj_out = F.normalize(proj_out, dim=1)
                combined_label = activities * num_sensors + sensor_id

                all_embeddings.append(proj_out)
                all_GeneralEmbeddings.append(F.normalize(branch_results[sensor_id]['LatentGeneralEncoder'], dim=1))
                all_labels.append(combined_label)
                all_labels_contrastive_shared_encoder.append(activities)

            mega_embeddings = torch.cat(all_embeddings, dim=0)
            mega_all_GeneralEmbeddings = torch.cat(all_GeneralEmbeddings, dim=0)
            mega_labels = torch.cat(all_labels, dim=0)
            mega_contrastive_shared = torch.cat(all_labels_contrastive_shared_encoder, dim=0)

            # Optional shuffling
            perm = torch.randperm(mega_embeddings.size(0))
            mega_embeddings = mega_embeddings[perm]
            mega_labels = mega_labels[perm]
            mega_contrastive_shared = mega_contrastive_shared[perm]
            mega_all_GeneralEmbeddings = mega_all_GeneralEmbeddings[perm]

            contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)
            contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](mega_all_GeneralEmbeddings, mega_contrastive_shared)

            # ----------------------------------------------------
            # 2C) Combine Losses and Backpropagate (only one backward pass per mini-batch)
            # ----------------------------------------------------
            total_class_loss = sum(branch_results[id]['loss_class'] for id in branch_results) / num_sensors
            total_loss_batch = total_class_loss + \
                (contrastive_loss) * self.WContrastivePosition + \
                (contrastive_loss_shared) * self.WContrastiveShared

            total_loss_batch.backward()

            

            # ----------------------------------------------------
            # 2D) Optimizer Steps (update each branch only once per mini-batch)
            # ----------------------------------------------------
            # Update sensor-specific optimizers
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue
                self.OPTIMIZERS[f"Encoder{id}"].step()
                self.OPTIMIZERS[f"ClassifierHead{id}"].step()
                self.OPTIMIZERS[f"ProjectionHead{id}"].step()
                # Collect targets and predictions for metrics.
                target_list[f"ClassifierHead{id}"].append(
                    branch_results[id]['labels'].detach().cpu().numpy()
                )
                predictions_list[f"ClassifierHead{id}"].append(
                    torch.argmax(softmax(branch_results[id]['classifier_out']), dim=1)
                    .detach().cpu().numpy()
                )
            # Update the common encoder optimizer
            self.OPTIMIZERS["CommonEncoder0"].step()

        # --------------------------------------------------------
        # 3) After all mini-batches in this epoch, compute metrics
        # --------------------------------------------------------
        for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
            if sensor == "NSensors":
                continue

            ClassifierKey = f"ClassifierHead{id}"
            ProjectionKey = f"ProjectionHead{id}"
            EncoderKey = f"Encoder{id}"

            if len(target_list[ClassifierKey]) > 0:
                y_true = np.concatenate(target_list[ClassifierKey])
                y_pred = np.concatenate(predictions_list[ClassifierKey])
                labels_unique = np.unique(y_true)

                classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )

            if total_samples[ClassifierKey] > 0:
                average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
                average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[ClassifierKey]
                average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]

        return classification_performance, average_loss



    def validation(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        classification_performance.update({"Classifier": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        target_list_1 = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        predictions_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        predictions_prob_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'

        # self.freeze_complete_branch()  # Your custom function

        # Set models to train/eval mode depending on frozen status
        for key, model in self.MODELS.items():
            match = re.search(pattern, key)
            if match:
                number = int(match.group())
                print(f"Model: {key}, Number: {number}")
            else:
                print(f"Model: {key}, Number not found")

            if self.FrozenBranches[number]:
                model.eval()
                print(f"TRAIN: Model {key} is on evaluation mode (frozen)")
            else:
                model.train()
                print(f"TRAIN: Model {key} is on training mode")

        # If everything is frozen, just exit
        if all(self.FrozenBranches[b] for b in self.FrozenBranches):
            print(f"All branches have been frozen at epoch {e}. Stopping training.")
            return classification_performance, average_loss
        latent_list = []
        labels_list = []
        latent_representations = {'latent':[], 'labels':[]}

        with torch.no_grad():

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):

                # Move data to device
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                # ----------------------------------------------------
                # We will accumulate total loss for this mini-batch
                # and then backprop once.
                # ----------------------------------------------------
                total_loss_batch = 0.0


                # ----------------------------------------------------
                # 2B) Forward pass over each sensor, gather losses
                # ----------------------------------------------------
                # Example of your nested loop:
                for id_outer, (sensor_outer, sensor_index_outer) in enumerate(self.SensorIndex.items()):

                    if sensor_outer == "NSensors":
                        continue
                    # We'll store results from each sensor in this loop
                    branch_results = {}

                    # Loop over sensors again
                    for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                        if sensor == "NSensors":
                            continue

                        sensor_samples = torch.zeros(samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3))
                        sensor_labels = torch.zeros(labels.size(0)*len(sensor_index.keys()))
                        for enum, (key, indices) in enumerate(sensor_index.items()):
                            # Extract sensor-specific data
                            sensor_samples[samples.size(0)*(enum):samples.size(0)*(enum+1),:,:,:] = samples[:, :, indices, :]
                            sensor_labels[labels.size(0)*(enum):labels.size(0)*(enum+1)] = labels[:]
                            # print(f"The maximum is {labels.size(0)*len(sensor_index.keys())}")
                            # print(f"The first index is {samples.size(0)*(enum)}  and {labels.size(0)*(enum)}")
                            # print(f"The second index is {samples.size(0)*(enum+1)}  and {labels.size(0)*(enum+1)}")

                        assert sensor_samples.size(2) == 6
                        sensor_samples = sensor_samples.float().to(self.device)
                        sensor_labels = sensor_labels.long().to(self.device)

                        # ------------------------------------------------
                        # Forward pass
                        # ------------------------------------------------
                        general_encoder = self.MODELS["CommonEncoder0"]
                        encoder = self.MODELS[f"Encoder{id}"]
                        classifier_head = self.MODELS[f"ClassifierHead{id}"]
                        projection_head = self.MODELS[f"ProjectionHead{id}"]

                        # (A) For classification: do NOT detach => gradient flows to general_encoder
                        GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples)
                        EmbeddingsClassifierHead = encoder(GeneralEmbeddings)

                        # (B) For projection: do detach => gradient stops at general_encoder
                        EmbeddingsProjectionHead = encoder(GeneralEmbeddings.detach())

                        # Classification
                        class_out = classifier_head(EmbeddingsClassifierHead)
                        if(sensor_samples.shape[0] == 1):
                            class_out = torch.unsqueeze(class_out,0) 
                        loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels) * self.WClassifier

                        # Projection
                        proj_out = projection_head(EmbeddingsProjectionHead)
                        
                        # Store branch outputs
                        branch_results[id] = {
                            'loss_class': loss_class,
                            'EmbeddingsForClassifierHead': EmbeddingsClassifierHead,
                            'EmbeddingsForProjectionHead': EmbeddingsProjectionHead,
                            'ProjectionHeadOutput': proj_out,
                            'GeneralEmbeddings': GeneralEmbeddings,
                            'LatentGeneralEncoder':LatentGeneralEncoder,
                            'classifier_out': class_out,
                            'labels': sensor_labels,
                        }

                    # ------------------------------------------------
                    # 2C) Contrastive loss across all sensors
                    # ------------------------------------------------
                    valid_sensors = []
                    for sid, (sname, _) in enumerate(self.SensorIndex.items()):
                        if sname != "NSensors":
                            valid_sensors.append(sid)

  
                    num_sensors = len(valid_sensors)


                    ProjectionHeadEmbeddings, ProjectionHeadLabels,ContrastiveSharedEmbeddings,ContrastiveSharedLabels = [],[],[],[]
                    ActivityLabel,SensorLabel = [],[]

                    for sensor_id in valid_sensors:
                        proj_out = branch_results[sensor_id]['ProjectionHeadOutput']
                        activities = branch_results[sensor_id]['labels'].long()
                        GeneralEmbeddings = branch_results[sensor_id]['LatentGeneralEncoder']


                        ##L2 Normalization
                        ProjectionHeadEmbeddings.append(F.normalize(proj_out, dim=1))

                        #So now we want sam
                        ProjectionHeadLabels.append(activities * num_sensors + sensor_id)
                        
                        
                        ContrastiveSharedEmbeddings.append(F.normalize(GeneralEmbeddings, dim=1))
                        ContrastiveSharedLabels.append()
                        
                        
                        ActivityLabel.append(activities)
                        
                        
                        SensorLabel.append(activities*0 +sensor_id)


                    ProjectionHeadMegaEmbeddings = torch.cat(ProjectionHeadEmbeddings, dim = 0)
                    ProjectionHeadMegaLabels = torch.cat(ProjectionHeadLabels, dim = 0)
                    ContrastiveSharedMegaEmbeddings = torch.cat(ContrastiveSharedEmbeddings,dim=0)
                    ContrastiveSharedMegaLabels = torch.cat(ContrastiveSharedLabels, dim = 0)
                    ActivityMegaLabel = torch.cat(ActivityLabel,dim=0)
                    SensorMegaLabel = torch.cat(SensorLabel, dim = 0)


                    perm = torch.randperm(ProjectionHeadMegaEmbeddings.size(0))

                    ProjectionHeadMegaEmbeddings = ProjectionHeadMegaEmbeddings[perm]
                    ProjectionHeadMegaLabels = ProjectionHeadMegaLabels[perm]
                    ContrastiveSharedMegaEmbeddings = ContrastiveSharedMegaEmbeddings[perm]
                    ContrastiveSharedMegaLabels = ContrastiveSharedMegaLabels[perm]
                    ActivityMegaLabel = ActivityMegaLabel[perm]
                    SensorMegaLabel = SensorMegaLabel[perm]

  


                    # Contrastive loss
                    contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](ProjectionHeadMegaEmbeddings, ProjectionHeadMegaLabels)
                    contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](ContrastiveSharedMegaEmbeddings, ContrastiveSharedMegaLabels)

                    # ------------------------------------------------
                    # 2D) Combine classification loss + contrastive
                    # ------------------------------------------------
                    # For this example, let's say we only add classification from id_outer
                    # (as you did with branch_results[id_outer]) plus the contrastive loss
                    total_loss_batch += branch_results[id_outer]['loss_class'] + (contrastive_loss) * self.WContrastivePosition + (contrastive_loss_shared)*self.WContrastiveShared

                    # Optionally track running loss for reporting
                    running_loss[f"CommonEncoder0"] += (branch_results[id_outer]['loss_class'].item() + (contrastive_loss_shared.item()/self.nsensor)*self.WContrastiveShared)
                    running_loss[f"Encoder{id_outer}"] += ((branch_results[id_outer]['loss_class'].item() + (contrastive_loss.item()/self.nsensor))*self.WContrastivePosition)
                    running_loss[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['loss_class'].item()
                    running_loss[f"ProjectionHead{id_outer}"] += (contrastive_loss.item()/self.nsensor)*self.WContrastivePosition
                    total_samples[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['labels'].size(0)
                    # Collect targets and predictions for metrics.
                    target_list[f"ClassifierHead{id_outer}"].append(branch_results[id_outer]['labels'].detach().cpu().numpy())
                    

                    predictions_list[f"ClassifierHead{id_outer}"].append(
                        torch.argmax(softmax(branch_results[id_outer]['classifier_out']), dim=1)
                        .detach().cpu().numpy()
                    )
                    predictions_prob_list[f"ClassifierHead{id_outer}"].append(softmax(branch_results[id_outer]['classifier_out']).detach().cpu().numpy()
                    )
                target_list_1[f"ClassifierHead1"].append(labels.detach().cpu().numpy())
                latent_representations['latent'].append(ContrastiveSharedMegaEmbeddings)
                latent_representations['labels'].append(torch.tensor([[s,a] for s,a in zip(SensorMegaLabel,ActivityMegaLabel)]))

            y_pred_list_prob = []
            if self.args.wandb:
                # Optionally log gradient norms (once per mini-batch)
                if e % 3 == 0:
                    for name_model, model in self.MODELS.items():
                        for name, param in model.named_parameters():
                            if param.grad is not None:
                                self.logger.log_scalar(f"Gradients/{name_model}/{name}_norm", param.grad.norm().item(), e)
                                self.logger.log_histogram(f"Gradients/{name_model}/{name}", param.grad, e)



            # --------------------------------------------------------
            # 3) After all mini-batches in this epoch, compute metrics
            # --------------------------------------------------------
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                ClassifierKey = f"ClassifierHead{id}"
                ProjectionKey = f"ProjectionHead{id}"
                EncoderKey = f"Encoder{id}"

                # Example if you were tracking predictions in target_list
                if len(target_list[ClassifierKey]) > 0:
                    y_true = np.concatenate(target_list[ClassifierKey])
                    y_pred = np.concatenate(predictions_list[ClassifierKey])
                    labels_unique = np.unique(y_true)

                    classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                    )
                    classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                    )
                    classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                        y_true=y_true, y_pred=y_pred
                    )

                if total_samples[ClassifierKey] > 0:
                    average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
                    average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[ClassifierKey]
                    average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]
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
            latent_representations['latent'] = torch.cat(latent_representations['latent'])
            latent_representations['labels'] = torch.cat(latent_representations['labels'])

            return classification_performance, average_loss, latent_representations




    def train_on_epoch_supervised(self):
        # --------------------------------------------------------
        # We create the different variables for the performance and other things that we will need
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            f"ClassifierHead{key}": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0} for key in range(self.ars.nsensor)
        }
        classification_performance.update({f"Ensemble": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        target_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }
        predictions_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }

        logits_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'


        # Zero gradients for all optimizers once per mini-batch
        for key, optimizer in self.OPTIMIZERSStep2.items():
            optimizer.zero_grad()


        
        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):
            # Move data to device
            samples = torch.unsqueeze(samples, 1).float()
            labels = labels.long()

            # --------------------------------------------------------
            # 3) Here we just put it the [bs,Nsensors,1,6,window]
            # --------------------------------------------------------

            samples = samples.view(samples.size(0),   # bs
                    self.args.nsensor,# number of sensors
                    1,                 # keep this channel as 1
                    6,                 # group of 6 signals
                    samples.size(-1))  # window size

            # --------------------------------------------------------
            # 4) We go thorugh every position getting the things
            # --------------------------------------------------------
            accumulated_loss = 0.0
            for s in range(self.args.nsensor):
                # ------------------------------------------------
                # Forward pass for this sensor branch
                # ------------------------------------------------
                general_encoder = self.MODELS_COPY["CommonEncoder0"]
                encoder = self.MODELS_COPY[f"Encoder{self.MAPPER[self.args.dataset][s]}"]
                classifier_head = self.MODELS_COPY[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"]



                general_encoder.train()
                encoder.train()
                classifier_head.train()

                classifier_logits = classifier_head(encoder(general_encoder(samples[:,s,...])))
                accumulated_loss += nn.CrossEntropy(classifier_logits, labels)

                predictions_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(softmax(classifier_logits))
                logits_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(classifier_logits)
                target_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(labels)

            accumulated_loss.backward()

            # Zero gradients for all optimizers once per mini-batch
            for key, optimizer in self.OPTIMIZERSStep1.items():
                optimizer.step()


        multisensor = []
        for s in range(self.args.nsensor):
            ClassifierKey = f"ClassifierHead{s}"

            y_true = np.concatenate(target_list[ClassifierKey])
            y_pred = np.concatenate(predictions_list[ClassifierKey])
            multisensor.append(np.concatenate(logits_list[ClassifierKey]))
            labels_unique = np.unique(y_true)

            classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                y_true=y_true, y_pred=y_pred
            )

        soft_voting_predicitons = self.soft_vote(multisensor)

        classification_performance['Ensemble']['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=soft_voting_predicitons, labels=labels_unique, average='macro'
        )
        classification_performance['Ensemble']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=soft_voting_predicitons, labels=labels_unique, average='weighted'
        )
        classification_performance['Ensemble']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=soft_voting_predicitons
        )


        return classification_performance
    




    def validation_on_epoch_supervised(self):
        # --------------------------------------------------------
        # We create the different variables for the performance and other things that we will need
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            f"ClassifierHead{key}": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0} for key in range(self.ars.nsensor)
        }
        classification_performance.update({f"Ensemble": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        target_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }
        predictions_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }

        logits_list = {
            f"ClassifierHead{key}": [] for key in range(self.ars.nsensor)
        }

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'


        with torch.no_grad():        
            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):
                # Move data to device
                samples = torch.unsqueeze(samples, 1).float()
                labels = labels.long()

                # --------------------------------------------------------
                # 3) Here we just put it the [bs,Nsensors,1,6,window]
                # --------------------------------------------------------

                samples = samples.view(samples.size(0),   # bs
                        self.args.nsensor,# number of sensors
                        1,                 # keep this channel as 1
                        6,                 # group of 6 signals
                        samples.size(-1))  # window size

                # --------------------------------------------------------
                # 4) We go thorugh every position getting the things
                # --------------------------------------------------------
                accumulated_loss = 0.0
                for s in range(self.args.nsensor):
                    # ------------------------------------------------
                    # Forward pass for this sensor branch
                    # ------------------------------------------------
                    general_encoder = self.MODELS_COPY["CommonEncoder0"]
                    encoder = self.MODELS_COPY[f"Encoder{self.MAPPER[self.args.dataset][s]}"]
                    classifier_head = self.MODELS_COPY[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"]



                    general_encoder.train()
                    encoder.train()
                    classifier_head.train()

                    classifier_logits = classifier_head(encoder(general_encoder(samples[:,s,...])))
                    accumulated_loss += nn.CrossEntropy(classifier_logits, labels)

                    predictions_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(softmax(classifier_logits))
                    logits_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(classifier_logits)
                    target_list[f"ClassifierHead{self.MAPPER[self.args.dataset][s]}"].append(labels)


        multisensor = []
        for s in range(self.args.nsensor):
            ClassifierKey = f"ClassifierHead{s}"

            y_true = np.concatenate(target_list[ClassifierKey])
            y_pred = np.concatenate(predictions_list[ClassifierKey])
            multisensor.append(np.concatenate(logits_list[ClassifierKey]))
            labels_unique = np.unique(y_true)

            classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                y_true=y_true, y_pred=y_pred
            )

        soft_voting_predicitons = self.soft_vote(multisensor)

        classification_performance['Ensemble']['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=soft_voting_predicitons, labels=labels_unique, average='macro'
        )
        classification_performance['Ensemble']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=soft_voting_predicitons, labels=labels_unique, average='weighted'
        )
        classification_performance['Ensemble']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=soft_voting_predicitons
        )


        return classification_performance




            








    def _freeze_model(self,model):

        for parameter in model.parameters():
            parameter.requires_grad = False
        
        return model
    
    def _unfreeze_model(self,model):

        for parameter in model.parameters():
            parameter.requires_grad = True
        
        return model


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
        predictions_prob_list_1 = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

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
                    predictions_prob_list_1[f"ClassifierHead{id}"].append(branch_results[id]['classifier_out'].detach().cpu().numpy()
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
                    print(torch.Tensor(np.concatenate(predictions_prob_list_1[branch_key])).size())
                    aux.append(torch.Tensor(np.concatenate(predictions_prob_list_1[branch_key])))
                else:
                    num_sensors = len(sensor_index.keys())
                    sensors = {a:[] for a in range(num_sensors)}
                    
                    index = 0
                    total_len = np.concatenate(predictions_prob_list_1[branch_key]).shape[0]

                    sensor_id = 0  # Start with sensor 0, and increment to distribute data
                    all_data = np.concatenate(predictions_prob_list_1[branch_key])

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

    def train_one_epoch_second_step(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        target_list = {
            key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        predictions_list = {
            key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'

        # self.freeze_complete_branch()  # Your custom function

        # Set models to train/eval mode depending on frozen status
        for key, model in self.MODELS.items():
            match = re.search(pattern, key)
            if match:
                number = int(match.group())
                print(f"Model: {key}, Number: {number}")
            else:
                print(f"Model: {key}, Number not found")

            if self.FrozenBranches[number]:
                model.eval()
                print(f"TRAIN: Model {key} is on evaluation mode (frozen)")
            else:
                model.train()
                print(f"TRAIN: Model {key} is on training mode")

        # # If all branches are frozen, exit early
        # if all(self.FrozenBranches[b] for b in self.FrozenBranches):
        #     print(f"All branches have been frozen at epoch {e}. Stopping training.")
        #     return classification_performance, average_loss

        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):
            # Move data to device
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            if len(samples.shape) == 2:
                samples = torch.unsqueeze(samples, 0)
                labels = torch.unsqueeze(labels, 0)

            # Zero gradients for all optimizers once per mini-batch
            for key, optimizer in self.OPTIMIZERSStep2.items():
                optimizer.zero_grad()

            # ----------------------------------------------------
            # 2A) Single loop over sensors to compute outputs for each branch
            # ----------------------------------------------------
            branch_results = {}
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                # print(f"The input samples without treatment are: {samples.size()}")
                # print(f"The input labels without treatment are: {labels.size()}")

                # print(f"The sensor index keys are {sensor_index.keys()}")
                # print(f"The sensor index keys are {len(sensor_index.keys())}")

                sensor_samples = torch.empty(samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3), dtype = torch.float32)
                sensor_labels = torch.empty(samples.size(0)*len(sensor_index.keys()),dtype = torch.long)
                

                # print(f"The empty input without treatment are: {sensor_samples.size()}")
                # print(f"The empty labels without treatment are: {sensor_labels.size()}")

                for enum, (key, indices) in enumerate(sensor_index.items()):
                    # Extract sensor-specific data
                    sensor_samples[samples.size(0)*(enum):samples.size(0)*(enum+1),:,:,:] = samples[:, :, indices, :]
                    sensor_labels[samples.size(0)*(enum):samples.size(0)*(enum+1)] = labels[:]

                sensor_samples = sensor_samples.float().to(self.device)
                sensor_labels = sensor_labels.long().to(self.device)

                assert not torch.any(sensor_samples.isnan()), "Sensor samples contain NaNs"
                assert not torch.any(sensor_labels.isnan()), "Sensor labels contain NaNs"
                assert sensor_samples.size() == (samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3)), "Incorrect sensor_samples size"
                # print(sensor_labels.size())
                # print(labels.size(0)*len(sensor_index.keys()))
                assert sensor_labels.size(0) == (labels.size(0)*len(sensor_index.keys())), "Incorrect sensor_labels size"


                if self.args.DataAugmentation:
                    # --- Data Augmentation: Jitter ---
                    jitter_prob = 0.2
                    batch_size = sensor_samples.shape[0]
                    jitter_mask = torch.rand(batch_size, device=sensor_samples.device) < jitter_prob
                    aug_indices = torch.nonzero(jitter_mask, as_tuple=False).squeeze(1)
                    if aug_indices.numel() > 0:
                        samples_to_augment = sensor_samples[aug_indices]
                        noise_std = 0.1 * samples_to_augment.std(dim=(1, 2, 3), keepdim=True)
                        jitter_noise = torch.randn_like(samples_to_augment) * noise_std
                        augmented_samples = samples_to_augment + jitter_noise
                        augmented_labels = sensor_labels[aug_indices]
                        sensor_samples = torch.cat([sensor_samples, augmented_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, augmented_labels], dim=0)

                    # --- Data Augmentation: Flip ---
                    flip_prob = 0.2
                    batch_size = sensor_samples.size(0)
                    flip_mask_batch = torch.rand(batch_size, device=sensor_samples.device) < flip_prob
                    flip_indices = torch.nonzero(flip_mask_batch, as_tuple=False).squeeze(1)
                    if flip_indices.numel() > 0:
                        samples_to_flip = sensor_samples[flip_indices].clone()
                        labels_to_flip = sensor_labels[flip_indices]
                        n_flip = samples_to_flip.size(0)
                        channel_flip_prob = 0.5
                        num_channels = samples_to_flip.shape[2]
                        channel_mask = torch.rand(n_flip, num_channels, device=samples_to_flip.device) < channel_flip_prob
                        channel_mask = channel_mask.view(n_flip, 1, num_channels, 1).expand(
                            n_flip, 1, num_channels, samples_to_flip.shape[3]
                        )
                        flipped_samples = torch.where(channel_mask, -samples_to_flip, samples_to_flip)
                        sensor_samples = torch.cat([sensor_samples, flipped_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, labels_to_flip], dim=0)

                # ------------------------------------------------
                # Forward pass for this sensor branch
                # ------------------------------------------------
                general_encoder = self.MODELS["CommonEncoder0"]
                encoder = self.MODELS[f"Encoder{id}"]
                classifier_head = self.MODELS[f"ClassifierHead{id}"]
                projection_head = self.MODELS[f"ProjectionHead{id}"]

                GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples)
                EmbeddingsClassifierHead = encoder(GeneralEmbeddings)
                # For projection, detach to block gradients to the general encoder
                EmbeddingsProjectionHead = encoder(GeneralEmbeddings.detach())

                # Classification branch
                class_out = classifier_head(EmbeddingsClassifierHead)
                if(sensor_samples.shape[0] == 1):
                    class_out = torch.unsqueeze(class_out,0) 
                loss_class = (
                    self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)
                    * self.WClassifier
                )
                # Projection branch output
                proj_out = projection_head(EmbeddingsProjectionHead)

                branch_results[id] = {
                    'loss_class': loss_class,
                    'classifier_out': class_out,
                    'labels': sensor_labels,
                    'ProjectionHeadOutput': proj_out,
                    'LatentGeneralEncoder': LatentGeneralEncoder,
                }

                # Optionally update running loss and sample counts (for reporting)
                running_loss[f"CommonEncoder0"] += loss_class.item()
                running_loss[f"Encoder{id}"] += loss_class.item()
                running_loss[f"ClassifierHead{id}"] += loss_class.item()
                running_loss[f"ProjectionHead{id}"] += loss_class.item()
                total_samples[f"ClassifierHead{id}"] += sensor_labels.size(0)

            # ----------------------------------------------------
            # 2B) Compute Contrastive Loss Across Sensors
            # ----------------------------------------------------
            all_embeddings = []
            all_GeneralEmbeddings = []
            all_labels = []
            all_labels_contrastive_shared_encoder = []
            num_sensors = len(branch_results)

            for sensor_id in branch_results:
                proj_out = branch_results[sensor_id]['ProjectionHeadOutput']
                activities = branch_results[sensor_id]['labels'].long()
                # Normalize projection output
                proj_out = F.normalize(proj_out, dim=1)
                combined_label = activities * num_sensors + sensor_id

                all_embeddings.append(proj_out)
                all_GeneralEmbeddings.append(F.normalize(branch_results[sensor_id]['LatentGeneralEncoder'], dim=1))
                all_labels.append(combined_label)
                all_labels_contrastive_shared_encoder.append(activities)

            mega_embeddings = torch.cat(all_embeddings, dim=0)
            mega_all_GeneralEmbeddings = torch.cat(all_GeneralEmbeddings, dim=0)
            mega_labels = torch.cat(all_labels, dim=0)
            mega_contrastive_shared = torch.cat(all_labels_contrastive_shared_encoder, dim=0)

            # Optional shuffling
            perm = torch.randperm(mega_embeddings.size(0))
            mega_embeddings = mega_embeddings[perm]
            mega_labels = mega_labels[perm]
            mega_contrastive_shared = mega_contrastive_shared[perm]
            mega_all_GeneralEmbeddings = mega_all_GeneralEmbeddings[perm]

            contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)
            contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](mega_all_GeneralEmbeddings, mega_contrastive_shared)

            # ----------------------------------------------------
            # 2C) Combine Losses and Backpropagate (only one backward pass per mini-batch)
            # ----------------------------------------------------
            total_class_loss = sum(branch_results[id]['loss_class'] for id in branch_results) / num_sensors
            total_loss_batch = total_class_loss + \
                (contrastive_loss) * self.WContrastivePosition + \
                (contrastive_loss_shared) * self.WContrastiveShared

            total_loss_batch.backward()

            

            # ----------------------------------------------------
            # 2D) Optimizer Steps (update each branch only once per mini-batch)
            # ----------------------------------------------------
            # Update sensor-specific optimizers
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue
                self.OPTIMIZERSStep2[f"Encoder{id}"].step()
                self.OPTIMIZERSStep2[f"ClassifierHead{id}"].step()
                self.OPTIMIZERSStep2[f"ProjectionHead{id}"].step()
                # Collect targets and predictions for metrics.
                target_list[f"ClassifierHead{id}"].append(
                    branch_results[id]['labels'].detach().cpu().numpy()
                )
                predictions_list[f"ClassifierHead{id}"].append(
                    torch.argmax(softmax(branch_results[id]['classifier_out']), dim=1)
                    .detach().cpu().numpy()
                )
            # Update the common encoder optimizer
            self.OPTIMIZERSStep2["CommonEncoder0"].step()

        # --------------------------------------------------------
        # 3) After all mini-batches in this epoch, compute metrics
        # --------------------------------------------------------
        for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
            if sensor == "NSensors":
                continue

            ClassifierKey = f"ClassifierHead{id}"
            ProjectionKey = f"ProjectionHead{id}"
            EncoderKey = f"Encoder{id}"

            if len(target_list[ClassifierKey]) > 0:
                y_true = np.concatenate(target_list[ClassifierKey])
                y_pred = np.concatenate(predictions_list[ClassifierKey])
                labels_unique = np.unique(y_true)

                classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )

            if total_samples[ClassifierKey] > 0:
                average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
                average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[ClassifierKey]
                average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]

        return classification_performance, average_loss



    def validation_second_step(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key
        }
        classification_performance.update({"Classifier": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        target_list_1 = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        predictions_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key or 'SensorPositionHead0' in key}
        predictions_prob_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'

        # self.freeze_complete_branch()  # Your custom function

        # Set models to train/eval mode depending on frozen status
        for key, model in self.MODELS.items():
            match = re.search(pattern, key)
            if match:
                number = int(match.group())
                print(f"Model: {key}, Number: {number}")
            else:
                print(f"Model: {key}, Number not found")

            if self.FrozenBranches[number]:
                model.eval()
                print(f"TRAIN: Model {key} is on evaluation mode (frozen)")
            else:
                model.train()
                print(f"TRAIN: Model {key} is on training mode")

        # If everything is frozen, just exit
        if all(self.FrozenBranches[b] for b in self.FrozenBranches):
            print(f"All branches have been frozen at epoch {e}. Stopping training.")
            return classification_performance, average_loss
        latent_list = []
        labels_list = []
        latent_representations = {'latent':[], 'labels':[]}

        with torch.no_grad():

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):

                # Move data to device
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                # ----------------------------------------------------
                # We will accumulate total loss for this mini-batch
                # and then backprop once.
                # ----------------------------------------------------
                total_loss_batch = 0.0


                # ----------------------------------------------------
                # 2B) Forward pass over each sensor, gather losses
                # ----------------------------------------------------
                # Example of your nested loop:
                for id_outer, (sensor_outer, sensor_index_outer) in enumerate(self.SensorIndex.items()):

                    if sensor_outer == "NSensors":
                        continue
                    # We'll store results from each sensor in this loop
                    branch_results = {}

                    # Loop over sensors again
                    for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                        if sensor == "NSensors":
                            continue

                        sensor_samples = torch.zeros(samples.size(0)*len(sensor_index.keys()), samples.size(1), 6, samples.size(3))
                        sensor_labels = torch.zeros(labels.size(0)*len(sensor_index.keys()))
                        for enum, (key, indices) in enumerate(sensor_index.items()):
                            # Extract sensor-specific data
                            sensor_samples[samples.size(0)*(enum):samples.size(0)*(enum+1),:,:,:] = samples[:, :, indices, :]
                            sensor_labels[labels.size(0)*(enum):labels.size(0)*(enum+1)] = labels[:]
                            # print(f"The maximum is {labels.size(0)*len(sensor_index.keys())}")
                            # print(f"The first index is {samples.size(0)*(enum)}  and {labels.size(0)*(enum)}")
                            # print(f"The second index is {samples.size(0)*(enum+1)}  and {labels.size(0)*(enum+1)}")

                        assert sensor_samples.size(2) == 6
                        sensor_samples = sensor_samples.float().to(self.device)
                        sensor_labels = sensor_labels.long().to(self.device)

                        # ------------------------------------------------
                        # Forward pass
                        # ------------------------------------------------
                        general_encoder = self.MODELS["CommonEncoder0"]
                        encoder = self.MODELS[f"Encoder{id}"]
                        classifier_head = self.MODELS[f"ClassifierHead{id}"]
                        projection_head = self.MODELS[f"ProjectionHead{id}"]

                        # (A) For classification: do NOT detach => gradient flows to general_encoder
                        GeneralEmbeddings, LatentGeneralEncoder = general_encoder(sensor_samples)
                        EmbeddingsClassifierHead = encoder(GeneralEmbeddings)

                        # (B) For projection: do detach => gradient stops at general_encoder
                        EmbeddingsProjectionHead = encoder(GeneralEmbeddings.detach())

                        # Classification
                        class_out = classifier_head(EmbeddingsClassifierHead)
                        if(sensor_samples.shape[0] == 1):
                            class_out = torch.unsqueeze(class_out,0) 
                        loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels) * self.WClassifier

                        # Projection
                        proj_out = projection_head(EmbeddingsProjectionHead)
                        
                        # Store branch outputs
                        branch_results[id] = {
                            'loss_class': loss_class,
                            'EmbeddingsForClassifierHead': EmbeddingsClassifierHead,
                            'EmbeddingsForProjectionHead': EmbeddingsProjectionHead,
                            'ProjectionHeadOutput': proj_out,
                            'GeneralEmbeddings': GeneralEmbeddings,
                            'LatentGeneralEncoder':LatentGeneralEncoder,
                            'classifier_out': class_out,
                            'labels': sensor_labels,
                        }

                    # ------------------------------------------------
                    # 2C) Contrastive loss across all sensors
                    # ------------------------------------------------
                    valid_sensors = []
                    for sid, (sname, _) in enumerate(self.SensorIndex.items()):
                        if sname != "NSensors":
                            valid_sensors.append(sid)

  
                    num_sensors = len(valid_sensors)


                    ProjectionHeadEmbeddings, ProjectionHeadLabels,ContrastiveSharedEmbeddings,ContrastiveSharedLabels = [],[],[],[]
                    ActivityLabel,SensorLabel = [],[]

                    for sensor_id in valid_sensors:
                        proj_out = branch_results[sensor_id]['ProjectionHeadOutput']
                        activities = branch_results[sensor_id]['labels'].long()
                        GeneralEmbeddings = branch_results[sensor_id]['LatentGeneralEncoder']


                        ##L2 Normalization
                        ProjectionHeadEmbeddings.append(F.normalize(proj_out, dim=1))
                        ProjectionHeadLabels.append(activities * num_sensors + sensor_id)
                        ContrastiveSharedEmbeddings.append(F.normalize(GeneralEmbeddings, dim=1))
                        ContrastiveSharedLabels.append(activities)
                        ActivityLabel.append(activities)
                        SensorLabel.append(activities*0 +sensor_id)


                    ProjectionHeadMegaEmbeddings = torch.cat(ProjectionHeadEmbeddings, dim = 0)
                    ProjectionHeadMegaLabels = torch.cat(ProjectionHeadLabels, dim = 0)
                    ContrastiveSharedMegaEmbeddings = torch.cat(ContrastiveSharedEmbeddings,dim=0)
                    ContrastiveSharedMegaLabels = torch.cat(ContrastiveSharedLabels, dim = 0)
                    ActivityMegaLabel = torch.cat(ActivityLabel,dim=0)
                    SensorMegaLabel = torch.cat(SensorLabel, dim = 0)


                    perm = torch.randperm(ProjectionHeadMegaEmbeddings.size(0))

                    ProjectionHeadMegaEmbeddings = ProjectionHeadMegaEmbeddings[perm]
                    ProjectionHeadMegaLabels = ProjectionHeadMegaLabels[perm]
                    ContrastiveSharedMegaEmbeddings = ContrastiveSharedMegaEmbeddings[perm]
                    ContrastiveSharedMegaLabels = ContrastiveSharedMegaLabels[perm]
                    ActivityMegaLabel = ActivityMegaLabel[perm]
                    SensorMegaLabel = SensorMegaLabel[perm]

  


                    # Contrastive loss
                    contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](ProjectionHeadMegaEmbeddings, ProjectionHeadMegaLabels)
                    contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](ContrastiveSharedMegaEmbeddings, ContrastiveSharedMegaLabels)

                    # ------------------------------------------------
                    # 2D) Combine classification loss + contrastive
                    # ------------------------------------------------
                    # For this example, let's say we only add classification from id_outer
                    # (as you did with branch_results[id_outer]) plus the contrastive loss
                    total_loss_batch += branch_results[id_outer]['loss_class'] + (contrastive_loss) * self.WContrastivePosition + (contrastive_loss_shared)*self.WContrastiveShared

                    # Optionally track running loss for reporting
                    running_loss[f"CommonEncoder0"] += (branch_results[id_outer]['loss_class'].item() + (contrastive_loss_shared.item()/self.nsensor)*self.WContrastiveShared)
                    running_loss[f"Encoder{id_outer}"] += ((branch_results[id_outer]['loss_class'].item() + (contrastive_loss.item()/self.nsensor))*self.WContrastivePosition)
                    running_loss[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['loss_class'].item()
                    running_loss[f"ProjectionHead{id_outer}"] += (contrastive_loss.item()/self.nsensor)*self.WContrastivePosition
                    total_samples[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['labels'].size(0)
                    # Collect targets and predictions for metrics.
                    target_list[f"ClassifierHead{id_outer}"].append(branch_results[id_outer]['labels'].detach().cpu().numpy())
                    

                    predictions_list[f"ClassifierHead{id_outer}"].append(
                        torch.argmax(softmax(branch_results[id_outer]['classifier_out']), dim=1)
                        .detach().cpu().numpy()
                    )
                    predictions_prob_list[f"ClassifierHead{id_outer}"].append(softmax(branch_results[id_outer]['classifier_out']).detach().cpu().numpy()
                    )
                target_list_1[f"ClassifierHead1"].append(labels.detach().cpu().numpy())
                latent_representations['latent'].append(ContrastiveSharedMegaEmbeddings)
                latent_representations['labels'].append(torch.tensor([[s,a] for s,a in zip(SensorMegaLabel,ActivityMegaLabel)]))

            y_pred_list_prob = []
            if self.args.wandb:
                # Optionally log gradient norms (once per mini-batch)
                if e % 3 == 0:
                    for name_model, model in self.MODELS.items():
                        for name, param in model.named_parameters():
                            if param.grad is not None:
                                self.logger.log_scalar(f"Gradients/{name_model}/{name}_norm", param.grad.norm().item(), e)
                                self.logger.log_histogram(f"Gradients/{name_model}/{name}", param.grad, e)



            # --------------------------------------------------------
            # 3) After all mini-batches in this epoch, compute metrics
            # --------------------------------------------------------
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                ClassifierKey = f"ClassifierHead{id}"
                ProjectionKey = f"ProjectionHead{id}"
                EncoderKey = f"Encoder{id}"

                # Example if you were tracking predictions in target_list
                if len(target_list[ClassifierKey]) > 0:
                    y_true = np.concatenate(target_list[ClassifierKey])
                    y_pred = np.concatenate(predictions_list[ClassifierKey])
                    labels_unique = np.unique(y_true)

                    classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                    )
                    classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                    )
                    classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                        y_true=y_true, y_pred=y_pred
                    )

                if total_samples[ClassifierKey] > 0:
                    average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
                    average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[ClassifierKey]
                    average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]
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
            latent_representations['latent'] = torch.cat(latent_representations['latent'])
            latent_representations['labels'] = torch.cat(latent_representations['labels'])

            return classification_performance, average_loss, latent_representations
    



    def train(self):
        log("Training starts", "Training")
        stop_training = False

        self.schedulers = {}
        for key, optimizer in self.OPTIMIZERSStep1.items():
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
                for key, scheduler in self.schedulers.items():
                    scheduler.step(loss[f'ContrastiveLoss'])

                self.EARLYSTOPPERSStep1(val_acc = loss[f'ContrastiveLoss'], MODELS = self.MODELS, OPTIMIZERS = self.OPTIMIZERSStep1, PATH = self.SAVE_PATH, epoch = e, args = self.args)
            if self.EARLYSTOPPERSStep1.early_stop:
                break
        
        ##------------------------------------------------------
        ## This is case we did not fullfill the condition for the early stopping
        ##------------------------------------------------------


            
        for keys in self.EARLYSTOPPERSStep1.best_model_state.keys():
            print(f"We are saving the model")
            print(keys)
            self.MODELS[keys].load_state_dict(self.EARLYSTOPPERSStep1.best_model_state[keys])
            self.OPTIMIZERSStep1[keys].load_state_dict(self.EARLYSTOPPERSStep1.best_optimizer_state[keys])


        self.OPTIMIZERSStep2 = {key : Adam(self.MODELS[key].parameters(), lr = args.lr, weight_decay=1e-5) for key in self.MODELS.keys()}



        self.schedulers = {}
        for key, optimizer in self.OPTIMIZERSStep2.items():
            self.schedulers[key] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # monitor for a decrease in loss
                factor=0.5,  # multiply LR by this factor on plateau
                patience=10,  # number of epochs to wait before reducing LR
                verbose=True
            )
        for e in range(self.epochs):
            classification_metrics, loss = self.train_one_epoch_second_step(e)
            print(classification_metrics)
            if not all(self.FrozenBranches[b] for b in self.FrozenBranches):
                for i in range(self.nsensor):
                    if self.args.wandb:
                        # Log Training Losses
                        self.logger.log_scalar(f'Loss/Train/Encoder{i}', loss[f'Encoder{i}'], e)
                        self.logger.log_scalar(f'Loss/Train/ProjectionHead{i}', loss[f'ProjectionHead{i}'], e)
                        self.logger.log_scalar(f'Loss/Train/ClassifierHead{i}', loss[f'ClassifierHead{i}'], e)
                        

                        # Log training metrics
                        self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/Accuracy',
                                        classification_metrics[f"ClassifierHead{i}"]['Accuracy'], e)
                        self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/F1_Score_Macro',
                                        classification_metrics[f"ClassifierHead{i}"]['F1_Score_Macro'], e)
                        self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/F1_Score_Weighted',
                                        classification_metrics[f"ClassifierHead{i}"]['F1_Score_Weighted'], e)
                if self.args.wandb:
                    # Log training metrics
                    self.logger.log_scalar(f'Loss/Train/SensorPositionHead0', loss[f'SensorPositionHead0'], e)
                    self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/Accuracy',
                                    classification_metrics[f"SensorPositionHead0"]['Accuracy'], e)
                    self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/F1_Score_Macro',
                                    classification_metrics[f"SensorPositionHead0"]['F1_Score_Macro'], e)
                    self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/F1_Score_Weighted',
                                    classification_metrics[f"SensorPositionHead0"]['F1_Score_Weighted'], e)
                    

                if e % 1 == 0:
                    log("Training Metrics", metric=classification_metrics)
                    # Run validation every 5 epochs.
                    val_classification_metrics, val_loss, latent = self.validation_second_step(e)
                    log("Validation Metrics", metric=val_classification_metrics)

                    print(val_classification_metrics)
                    averageEarlyStoppingMetric = 0.0
                    for i in range(self.nsensor):
                        # Log Validation Losses
                        if self.args.wandb:
                            self.logger.log_scalar(f'Loss/Val/Encoder{i}', val_loss[f'Encoder{i}'], e)
                            self.logger.log_scalar(f'Loss/Val/ProjectionHead{i}', val_loss[f'ProjectionHead{i}'], e)
                            self.logger.log_scalar(f'Loss/Val/ClassifierHead{i}', val_loss[f'ClassifierHead{i}'], e)

                            # Log Validation Metrics
                            self.logger.log_scalar(f'Metrics/Val/Classifier_{i}/Accuracy',
                                            val_classification_metrics[f"ClassifierHead{i}"]['Accuracy'], e)
                            self.logger.log_scalar(f'Metrics/Val/Classifier_{i}/F1_Score_Macro',
                                            val_classification_metrics[f"ClassifierHead{i}"]['F1_Score_Macro'], e)
                            self.logger.log_scalar(f'Metrics/Val/Classifier_{i}/F1_Score_Weighted',
                                            val_classification_metrics[f"ClassifierHead{i}"]['F1_Score_Weighted'], e)
                            
                        averageEarlyStoppingMetric += val_classification_metrics[f"ClassifierHead{i}"]['F1_Score_Weighted']
                        for key, scheduler in self.schedulers.items():
                            if (f"{i}" in key) and (key != 'MultiSensorHead0' and key != 'SensorAttention0'):
                                scheduler.step(val_loss[f'Encoder{i}'])

                    if self.args.wandb:
                        if e % 5 ==0:
                            print(f"The latent is {latent['latent'].shape}")
                            print(f"The labels is {latent['labels'].shape}")
                            self.logger.log_embedding(latent= latent['latent'], metadata=latent['labels'], global_step=e, tag=f"Latent Projection Epoch {e}",header=["Sensor", "Activity"])
                            self.logger.flush()
                            print(f"We print the embedding space")             

                    self.EARLYSTOPPERSStep2(val_acc = val_classification_metrics[f"Classifier"]['F1_Score_Macro'], MODELS = self.MODELS, OPTIMIZERS = self.OPTIMIZERSStep2, PATH = self.SAVE_PATH, epoch = e, args = self.args)
                    if self.args.wandb:
                        self.logger.log_scalar(f'Loss/Val/SensorPositionHead0', val_loss[f'SensorPositionHead0'], e)
                        self.logger.log_scalar(f'Metrics/Val/SensorPositionHead0/Accuracy',
                                        val_classification_metrics[f"SensorPositionHead0"]['Accuracy'], e)
                        self.logger.log_scalar(f'Metrics/Val/SensorPositionHead0/F1_Score_Macro',
                                        val_classification_metrics[f"SensorPositionHead0"]['F1_Score_Macro'], e)
                        self.logger.log_scalar(f'Metrics/Val/SensorPositionHead0/F1_Score_Weighted',
                                        val_classification_metrics[f"SensorPositionHead0"]['F1_Score_Weighted'], e)
            if self.EARLYSTOPPERSStep2.early_stop:
                break

        for keys in self.EARLYSTOPPERSStep2.best_model_state.keys():
            print(f"We are saving the model")
            print(keys)
            self.MODELS[keys].load_state_dict(self.EARLYSTOPPERSStep2.best_model_state[keys])
            self.OPTIMIZERSStep1[keys].load_state_dict(self.EARLYSTOPPERSStep2.best_optimizer_state[keys])
        self.Tester()


        ##------------------------------------------------------
        ## We save the things in the models folders
        ##------------------------------------------------------

        path_models = os.path.join(self.root,self.SAVE_PATH)
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists
        log(f"Saving models in {path_models}")

        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)
    

        if self.wandb == True:
            self.logger.close()

        log("Training finished")


        
        


            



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
