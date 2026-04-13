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
from models.cnn import HAR_CNN
from models.ProjectionHead import ProjectionHead
from models.AttentionBlock import SensorAttention
from utils.logger import Logger
from utils.functions import get_dataloader, EarlyStopping
import itertools
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning.losses import NTXentLoss, IntraPairVarianceLoss

from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt

CUDA_LAUNCH_BLOCKING=1

torch.autograd.set_detect_anomaly(True)
def _get_sensors_indices(dataset):
    datasets = {
        "DSADS": {
            # DSADS has five IMU locations. Each one has 3 sensor types (acc, gyro, mag)
            # with 3 axes each → 9 columns per IMU.
            "T": list(range(0, 6)),  # Indices 0-8 for T (trunk)
            "RA": list(range(6, 12)),  # Indices 9-17 for right arm
            "LA": list(range(12, 18)),  # Indices 18-26 for left arm
            "RL": list(range(18, 24)),  # Indices 27-35 for right leg
            "LL": list(range(24, 30)),  # Indices 36-44 for left leg
            "NSensors":5
            # The final column "activityID" is at index 45 but is not part of the sensor data.
        },
        "HAR70PLUS": {
            # HAR70PLUS has two sensor locations.
            "back": list(range(0, 3)),  # back_x, back_y, back_z → indices 0-2
            "thigh": list(range(3, 6)),  # thigh_x, thigh_y, thigh_z → indices 3-5
            "nSensor": 5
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
            "left_ankle_sensor": list(range(0, 6)),  # acceleration (3-5) and gyro (6-8)
            "right_lower_arm_sensor": list(range(6, 12)),  # acceleration (9-11) and gyro (12-14)
            "NSensors": 2
            # "activityID" is at index 15.
        },
        "MOTIONSENSE": {
            # MOTIONSENSE is a single IMU with 3 acceleration + 3 gyro readings.
            "imu": list(range(0, 6)),  # indices 0-5
        },
        "OPPORTUNITY": {
            "BACK": list(range(0, 6)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
            "RUA": list(range(6, 12)),  # Columns 6-11
            "RLA": list(range(12, 18)),  # Columns 12-17
            "LUA": list(range(18, 24)),  # Columns 18-23
            "LLA": list(range(24, 30))  # Columns 24-29
        },
        "PAMAP2": {
                   "BACK": list(range(0, 6)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
                    "RUA": list(range(6, 12)),  # Columns 6-11
                    "RLA": list(range(12, 18)),  # Columns 12-17
                    "NSensors": 3
                    },
        "REALDISP": {
                    "1": list(range(0, 6)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
                    "2": list(range(6, 12)),  # Columns 6-11
                    "3": list(range(12, 18)),  # Columns 12-17
                    "4": list(range(18, 24)),  # Columns 18-23
                    "5": list(range(24, 30)),  # Columns 24-29
                    "NSensors": 5
                    }
    }
    return datasets[dataset]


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
    parser.add_argument('--epochs', type=int,   default=20)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='PAMAP2')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model_name', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=0)
    parser.add_argument('--wandb',  type=bool,  default=True)
    parser.add_argument('--bs',     type=int,   default=128)
    parser.add_argument('--nsensor' ,type=int,   default=0 )
    parser.add_argument('--nsignal', type=int, default=0)
    parser.add_argument('--nclass', type=int,   default=0 )
    parser.add_argument('--window', type=int,   default=0)
    parser.add_argument('--trainsize' ,type=float,   default=1.0)

    args = parser.parse_args()

    ##Manual initialization that dependson the type of dataset

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256}
    nsensor = {'PAMAP2' :3, 'MHEALTH' :2, 'REALDISP' :9, 'DSADS':5}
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

        #We have several encoders depending on the different number of sensors.
        for key, dataloader in Dataloaders.items():
            setattr(dataloader, key, dataloader)
            self.DATALOADERS[key] = dataloader
        for key, model in Models.items():
            setattr(self, key, model.to(args.device))
            self.MODELS[key] = model
        for key, criterion in Criterion.items():
            setattr(self, key, criterion)
            self.CRITERIONS[key] = criterion
        for key, optimizer in Optimizer.items():
            setattr(self, "Optimizer"+key, optimizer)
            self.OPTIMIZERS[key] = optimizer
        for key, value in vars(args).items():
            setattr(self, key, value)
        self.SensorIndex = _get_sensors_indices(self.dataset)
        if self.wandb:
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}",
                            log_dir=DATA_PATH+'TensorboardLogs/')
            for key,model in self.MODELS.items():
                dummy_input = None
                if 'ClassifierHead' in key or 'ProjectionHead' in key:
                    dummy_input = torch.randn(2, 128).to(self.device)
                elif 'Encoder' in key:
                    dummy_input = torch.randn(2, 1, self.nsignal, self.window).to(self.device)
                elif 'MultiSensor' in key:
                    dummy_input = torch.randn(2, self.nsignal, 128).to(self.device)
                elif 'SensorAttention' in key:
                    dummy_input = torch.randn(2, self.nsignal,128).to(self.device)

                self.logger.log_graph(model, dummy_input)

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




    def train_one_epoch(self):
        # Initialize metrics.
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key
        }
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}
        predictions_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        softmax = nn.Softmax(dim=1)

        # Set models to train mode.
        for model in self.MODELS.values():
            model.train()

        for samples, labels, person in self.DATALOADERS['Train']:
            # Shift data to device.
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            if len(samples.shape) == 2:
                samples = torch.unsqueeze(samples, 0)
                labels = torch.unsqueeze(labels, 0)

            for id_outer, (sensor_outer, sensor_index_outer) in enumerate(self.SensorIndex.items()):
                if sensor_outer == "NSensors":
                        continue
                # --- Forward Pass: Process all sensor branches in one loop ---
                branch_results = {}  # To store per-branch losses and outputs.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue


                   # Get sensor-specific data.
                    sensor_samples = samples[:, :, sensor_index, :].clone()  # Shape: (batch_size, 1, 6, window_size)
                    sensor_labels = labels.clone()  # Shape: (batch_size, ...)

                    batch_size, _, num_channels, window_size = sensor_samples.shape

                    ### Jitter Augmentation with New Augmented Samples

                    jitter_prob = 0.4  # 20% chance per sample

                    # Generate a mask over the batch dimension to decide which samples to augment.
                    jitter_mask = torch.rand(batch_size, device=sensor_samples.device) < jitter_prob

                    # Get indices of samples selected for augmentation.
                    aug_indices = torch.nonzero(jitter_mask, as_tuple=False).squeeze(1)  # shape: (n_aug,)

                    if aug_indices.numel() > 0:
                        # Extract the samples to augment.
                        samples_to_augment = sensor_samples[aug_indices]  # Shape: (n_aug, 1, 6, window_size)

                        # Compute per-sample standard deviation over channels, time, and window dimensions.
                        # This returns a tensor of shape (n_aug, 1, 1, 1)
                        noise_std = 0.1 * samples_to_augment.std(dim=(1, 2, 3), keepdim=True)

                        # Generate jitter noise: a random tensor for each sample scaled by its own noise_std.
                        jitter_noise = torch.randn_like(samples_to_augment) * noise_std

                        # Create the augmented samples.
                        augmented_samples = samples_to_augment + jitter_noise

                        # Get the corresponding labels for the augmented samples.
                        augmented_labels = sensor_labels[aug_indices]

                        # Concatenate the original samples and labels with the augmented ones.
                        sensor_samples = torch.cat([sensor_samples, augmented_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, augmented_labels], dim=0)

                    ### 2) RANDOM-CHANNEL FLIP (SYMMETRY) AUGMENTATION
                    flip_prob = 0.4  # Probability for flipping (any) channels per sample

                    # Updated batch size after jitter augmentation
                    batch_size = sensor_samples.size(0)
                    flip_mask_batch = torch.rand(batch_size, device=sensor_samples.device) < flip_prob
                    flip_indices = torch.nonzero(flip_mask_batch, as_tuple=False).squeeze(1)

                    if flip_indices.numel() > 0:
                        samples_to_flip = sensor_samples[flip_indices].clone()  # (n_flip, 1, num_channels, window_size)
                        labels_to_flip  = sensor_labels[flip_indices]
                        n_flip = samples_to_flip.size(0)

                        # For each sample, randomly choose which channels to flip:
                        # We'll create a boolean mask of shape (n_flip, num_channels) where True = "flip this channel."
                        # Then we expand it to match (n_flip, 1, num_channels, window_size) so it can be used in torch.where.
                        channel_flip_prob = 0.5  # Probability of flipping each channel for each selected sample
                        channel_mask = torch.rand(n_flip, num_channels, device=samples_to_flip.device) < channel_flip_prob
                        # Expand it across the "1" and "window_size" dimensions
                        channel_mask = channel_mask.view(n_flip, 1, num_channels, 1).expand(n_flip, 1, num_channels, window_size)

                        # Flip (invert) values where channel_mask is True
                        flipped_samples = torch.where(channel_mask, -samples_to_flip, samples_to_flip)

                        # Concatenate the flipped samples
                        sensor_samples = torch.cat([sensor_samples, flipped_samples], dim=0)
                        sensor_labels = torch.cat([sensor_labels, labels_to_flip], dim=0)
                    encoder = getattr(self, f"Encoder{id}")
                    classifier_head = getattr(self, f"ClassifierHead{id}")
                    projection_head = getattr(self, f"ProjectionHead{id}")

                    # Compute embeddings.
                    embeddings = encoder(sensor_samples)
                    # Compute classifier output and classification loss.
                    class_out = classifier_head(embeddings)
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
        

                projections = []
                labels_projections = []

                mini_contrastive_losses = []


                # print(sensor_samples.shape)
                # print(sensor_labels.shape)
                # print(sensor_samples.shape[0] == sensor_labels.shape[0])


                    # Instantiate the NTXentLoss once
                contrastive_loss_fn = NTXentLoss(temperature=0.07)

                # Identify valid sensors (skip "NSensors")
                valid_sensors = []
                for sid, (sname, _) in enumerate(self.SensorIndex.items()):
                    if sname != "NSensors":
                        valid_sensors.append(sid)

                # We'll gather all embeddings and labels here
                all_embeddings = []
                all_labels = []  # This will contain our "combined" labels for (activity, sensor)

                # Number of valid sensors
                num_sensors = len(valid_sensors)

                for sensor_id in valid_sensors:
                    projections = branch_results[sensor_id]['projection_out']  # (Nsamples, D)
                    activities = branch_results[sensor_id]['labels'].long()    # (Nsamples,)

                    # OPTIONAL: L2-normalize sensor embeddings before concatenation
                    projections = F.normalize(projections, dim=1)

                    # Build a combined label = activity * num_sensors + sensor_id
                    # Example: If activity=2 and sensor_id=0, label=2*num_sensors+0
                    # If activity=2 and sensor_id=1, label=2*num_sensors+1
                    # This guarantees that same (activity, sensor) => same label
                    # and same activity but different sensor => different label
                    combined_label = activities

                    all_embeddings.append(projections)
                    all_labels.append(combined_label)

                # Concatenate everything into one mega-batch
                mega_embeddings = torch.cat(all_embeddings, dim=0)  # shape: (sum(Nsamples), D)
                mega_labels = torch.cat(all_labels, dim=0)          # shape: (sum(Nsamples),)

                # Compute the contrastive loss across all samples at once
                contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)

                #t(contrastive_loss)

        

                branch_loss = branch_results[id_outer]['loss_class'] + contrastive_loss
                # print(f"Branch {id} total loss: {branch_loss.item():.4f}")

                # Zero only this branch's optimizers.
                self.OPTIMIZERS[f"Encoder{id_outer}"].zero_grad()
                self.OPTIMIZERS[f"ClassifierHead{id_outer}"].zero_grad()
                self.OPTIMIZERS[f"ProjectionHead{id_outer}"].zero_grad()

                # Backward and update.
                branch_loss.backward()
                self.OPTIMIZERS[f"Encoder{id_outer}"].step()
                self.OPTIMIZERS[f"ClassifierHead{id_outer}"].step()
                self.OPTIMIZERS[f"ProjectionHead{id_outer}"].step()

                # Update running losses.
                running_loss[f"Encoder{id_outer}"] += branch_loss.item()
                running_loss[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['loss_class'].item()
                running_loss[f"ProjectionHead{id_outer}"] += (contrastive_loss).item()

                # Collect targets and predictions for metrics.
                target_list[f"ClassifierHead{id_outer}"].append(branch_results[id_outer]['labels'].detach().cpu().numpy())
                predictions_list[f"ClassifierHead{id_outer}"].append(
                    torch.argmax(softmax(branch_results[id_outer]['classifier_out']), dim=1)
                    .detach().cpu().numpy()
                )
                total_samples[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['labels'].shape[0]


        # --- Compute Performance Metrics per Branch After the Epoch ---
        for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
            if sensor == "NSensors":
                continue

            ClassifierKey = f"ClassifierHead{id}"
            ProjectionKey = f"ProjectionHead{id}"
            EncoderKey = f"Encoder{id}"

            branch_key = f'ClassifierHead{id}'
            branch_key_1 = f'ProjectionHead{id}'
            y_true = np.concatenate(target_list[branch_key])
            y_pred = np.concatenate(predictions_list[branch_key])
            labels_unique = np.unique(y_true)



            classification_performance[branch_key]['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance[branch_key]['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance[branch_key]['Accuracy'] = accuracy_score(
                y_true=y_true, y_pred=y_pred
            )
            average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[branch_key]
            average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[branch_key]
            average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[branch_key]

        return classification_performance, average_loss

    def validation(self, it):
        # Initialize metrics.
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in self.MODELS if 'ClassifierHead' in key
        }
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}
        predictions_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}

        softmax = nn.Softmax(dim=1)
        # Set models to train mode.
        for model in self.MODELS.values():
            model.eval()

        with torch.no_grad():

            for samples, labels, person in self.DATALOADERS['Validation']:
                 # Shift data to device.
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                if len(samples.shape) == 2:
                    samples = torch.unsqueeze(samples, 0)
                    labels = torch.unsqueeze(labels, 0)
                for id_outer, (sensor_outer, sensor_index_outer) in enumerate(self.SensorIndex.items()):
                    if sensor_outer == "NSensors":
                            continue
                    # --- Forward Pass: Process all sensor branches in one loop ---
                    branch_results = {}  # To store per-branch losses and outputs.
                    for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                        if sensor == "NSensors":
                            continue

                    # Get sensor-specific data.
                        sensor_samples = samples[:, :, sensor_index, :].clone()  # Shape: (batch_size, 1, 6, window_size)
                        sensor_labels = labels.clone()

                        # Retrieve sensor-specific models.
                        encoder = getattr(self, f"Encoder{id}")
                        classifier_head = getattr(self, f"ClassifierHead{id}")
                        projection_head = getattr(self, f"ProjectionHead{id}")

                        # Compute embeddings.
                        embeddings = encoder(sensor_samples)
                        # Compute classifier output and classification loss.
                        class_out = classifier_head(embeddings)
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
            

                    projections = []
                    labels_projections = []

                        # Identify valid sensors (skip "NSensors")
                    valid_sensors = []
                    for sid, (sname, _) in enumerate(self.SensorIndex.items()):
                        if sname != "NSensors":
                            valid_sensors.append(sid)

                    # We'll gather all embeddings and labels here
                    all_embeddings = []
                    all_labels = []  # This will contain our "combined" labels for (activity, sensor)

                    # Number of valid sensors
                    num_sensors = len(valid_sensors)

                    for sensor_id in valid_sensors:
                        projections = branch_results[sensor_id]['projection_out']  # (Nsamples, D)
                        activities = branch_results[sensor_id]['labels'].long()    # (Nsamples,)

                        # OPTIONAL: L2-normalize sensor embeddings before concatenation
                        projections = F.normalize(projections, dim=1)

                        # Build a combined label = activity * num_sensors + sensor_id
                        # Example: If activity=2 and sensor_id=0, label=2*num_sensors+0
                        # If activity=2 and sensor_id=1, label=2*num_sensors+1
                        # This guarantees that same (activity, sensor) => same label
                        # and same activity but different sensor => different label
                        combined_label = activities

                        all_embeddings.append(projections)
                        all_labels.append(combined_label)

                    # Concatenate everything into one mega-batch
                    mega_embeddings = torch.cat(all_embeddings, dim=0)  # shape: (sum(Nsamples), D)
                    mega_labels = torch.cat(all_labels, dim=0)          # shape: (sum(Nsamples),)

                    # Compute the contrastive loss across all samples at once
                    contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)

                    branch_loss = branch_results[id_outer]['loss_class'] + contrastive_loss

                    # Update running losses.
                    running_loss[f"Encoder{id_outer}"] += branch_loss.item()
                    running_loss[f"ClassifierHead{id_outer}"] += branch_results[id_outer]['loss_class'].item()
                    running_loss[f"ProjectionHead{id_outer}"] += (contrastive_loss).item()

                    # Collect targets and predictions for metrics.
                    target_list[f"ClassifierHead{id_outer}"].append(labels.detach().cpu().numpy())
                    predictions_list[f"ClassifierHead{id_outer}"].append(
                        torch.argmax(softmax(branch_results[id_outer]['classifier_out']), dim=1)
                        .detach().cpu().numpy()
                    )
                    total_samples[f"ClassifierHead{id_outer}"] += labels.shape[0]

            # --- Compute Performance Metrics per Branch After the Epoch ---
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue
                ClassifierKey = f"ClassifierHead{id}"
                ProjectionKey = f"ProjectionHead{id}"
                EncoderKey = f"Encoder{id}"

                branch_key = f'ClassifierHead{id}'
                branch_key_1 = f'ProjectionHead{id}'
                y_true = np.concatenate(target_list[branch_key])
                y_pred = np.concatenate(predictions_list[branch_key])
                labels_unique = np.unique(y_true)



                classification_performance[branch_key]['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[branch_key]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[branch_key]['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )
                average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[branch_key]
                average_loss[ProjectionKey] = running_loss[ProjectionKey] / total_samples[branch_key]
                average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[branch_key]

        return classification_performance, average_loss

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
        target_list = {key: [] for key in self.MODELS if 'ClassifierHead' in key}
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
                if len(samples.shape) == 2:
                    samples = torch.unsqueeze(samples, 0)
                    labels = torch.unsqueeze(labels, 0)

                # --- Forward Pass: Process all sensor branches in one loop ---
                branch_results = {}  # To store per-branch losses and outputs.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue

                    # Get sensor-specific data.
                    sensor_samples = samples[:, :, sensor_index, :].clone()
                    sensor_labels = labels.clone()

                    # Retrieve sensor-specific models.
                    encoder = getattr(self, f"Encoder{id}")
                    classifier_head = getattr(self, f"ClassifierHead{id}")
                    projection_head = getattr(self, f"ProjectionHead{id}")

                    # Compute embeddings.
                    embeddings = encoder(sensor_samples)
                    # Compute classifier output and classification loss.
                    class_out = classifier_head(embeddings)
                    loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)
                    # Compute projection outputs.
                    proj_out = projection_head(embeddings)

                    # Store branch outputs.
                    branch_results[id] = {
                        'loss_class': loss_class,
                        'classifier_out': class_out,
                        'projection_out': proj_out,
                    }

                # --- Global NPairs Loss: Compute per-branch NPairs loss separately ---
                # Since NPairsLoss doesn't support per-sample reduction, we run it for each branch.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue

                    # Get the branch's projections.
                    branch_projections = branch_results[id]['projection_out']
                    # Create a label tensor for this branch (all samples have the same label).
                    branch_labels = torch.full((branch_projections.size(0),), id, device=branch_projections.device)
                    # Compute NPairs loss for this branch.
                    branch_npairs_loss = self.CRITERIONS['CriterionProjectioHead'](branch_projections, branch_labels)
                    branch_results[id]['loss_contrast'] = branch_npairs_loss

                # --- Backward Pass: Update each branch separately ---
                # Here we combine the branch's classification and NPairs losses.
                for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                    if sensor == "NSensors":
                        continue

                    # Collect targets and predictions for metrics.
                    target_list[f"ClassifierHead{id}"].append(labels.detach().cpu().numpy())
                    predictions_list[f"ClassifierHead{id}"].append(
                        torch.argmax(softmax(branch_results[id]['classifier_out']), dim=1)
                        .detach().cpu().numpy()
                    )

                    predictions_prob_list[f"ClassifierHead{id}"].append(softmax(branch_results[id]['classifier_out']).detach().cpu().numpy()
                    )
                    total_samples[f"ClassifierHead{id}"] += labels.shape[0]
                    total_samples[f"ProjectionHead{id}"] += branch_projections.size(0)

            # --- Compute Performance Metrics per Branch After the Epoch ---
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                branch_key = f'ClassifierHead{id}'
                y_true = np.concatenate(target_list[branch_key])
                y_pred = np.concatenate(predictions_list[branch_key])
                y_prob_pred = np.concatenate(predictions_prob_list[branch_key])
                labels_unique = np.unique(y_true)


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

            y_pred_list_prob= []

            # --- Compute Performance Metrics per Branch After the Epoch ---
            for id, (sensor, sensor_index) in enumerate(self.SensorIndex.items()):
                if sensor == "NSensors":
                    continue

                branch_key = f'ClassifierHead{id}'
                y_pred_list_prob.append(torch.tensor(np.concatenate(predictions_prob_list[branch_key])))

            self.soft_vote(y_pred_list_prob)
            classification_performance = {'Classifier':{'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0} }
            classification_performance['Classifier']['F1_Score_Macro'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
            )
            classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(
                y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
            )
            classification_performance['Classifier']['Accuracy'] = accuracy_score(
                y_true=y_true, y_pred=y_pred
            )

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
                encoder_out = self.MODELS[f"Encoder{id}"](sensor_samples)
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
                    encoder_out = self.MODELS[f"Encoder{id}"](sensor_samples)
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
                    encoder_out = self.MODELS[f"Encoder{id}"](sensor_samples)
                    # You can also explicitly detach if you like:
                    # encoder_out = encoder_out.detach()

                    sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

                # ----- 5) Fuse via attention block -----
                # Stack sensor embeddings => shape (batch_size, num_sensors, d)
                Z = torch.stack(sensor_embeddings, dim=1)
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

        self.schedulers = {}
        for key, optimizer in self.OPTIMIZERS.items():
            self.schedulers[key] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # monitor for a decrease in loss
                factor=0.1,  # multiply LR by this factor on plateau
                patience=5,  # number of epochs to wait before reducing LR
                verbose=True
            )
        for e in range(self.epochs):
            classification_metrics, loss = self.train_one_epoch()
            print(classification_metrics)
            for i in range(self.nsensor):
                # Log Training Losses
                print([a for a in self.MODELS if ('ClassifierHead' in a) or ('ProjectionHead' in a) or ('Encoder' in a)])
                print("Hello")
                print(i)
                print("Bye")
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

            if e % 1 == 0:
                log("Training Metrics", metric=classification_metrics)
                # Run validation every 5 epochs.
                val_classification_metrics, val_loss = self.validation(e)
                log("Validation Metrics", metric=val_classification_metrics)

                print(val_classification_metrics)
                for i in range(self.nsensor):
                    # Log Validation Losses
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

                    # Example: if loss_val_dict is keyed by optimizer name (or a corresponding key), then update each scheduler:
                    for key, scheduler in self.schedulers.items():
                        if (f"{i}" in key) and (key != 'MultiSensorHead0' and key != 'SensorAttention0'):
                            print(key)
                            scheduler.step(val_loss[f'Encoder{i}'])
                            print(scheduler.get_last_lr())
            self.Tester()
        
        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/ActivityBased/{self.experiment}/{self.seed}/{self.id}/'
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists
        log(f"Saving models in {path_models}")

        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)

        for e in range(100):
            classification_metrics, avg_loss, avg_weights = self.train_multi_sensor_one_epoch(e)

            self.logger.log_scalar(f'Loss/Train/MultiSensorHead0', avg_loss, e)

            # Log training metrics
            self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/Accuracy',
                              classification_metrics[f"MultiSensorHead0"]['Accuracy'], e)
            self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/F1_Score_Macro',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], e)
            self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/F1_Score_Weighted',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Weighted'], e)

            # Log attention weights evolution per sensor
            for i, weight in enumerate(avg_weights):
                self.logger.log_scalar(f'Attention Weights/Train/Sensor_{i}', weight, e)

            # Create a bar plot using Matplotlib for attention weights
            plt.figure(figsize=(8, 4))
            plt.bar(range(len(avg_weights)), avg_weights)
            plt.xlabel("Sensor")
            plt.ylabel("Attention Weight")
            plt.title("Average Attention per Sensor")
            plt.grid(True)

            # Log the figure to TensorBoard
            self.logger.writer.add_figure("Attention Weights", plt.gcf(), global_step=e)

            classification_metrics, avg_loss, avg_weights = self.validation_multi_sensor_one_epoch(e)
            self.logger.log_scalar(f'Loss/Val/MultiSensorHead0', avg_loss, e)

            # Log validation metrics
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/Accuracy',
                              classification_metrics[f"MultiSensorHead0"]['Accuracy'], e)
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Macro',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], e)
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Weighted',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Weighted'], e)

            # Log attention weights evolution per sensor
            for i, weight in enumerate(avg_weights):
                self.logger.log_scalar(f'Attention Weights/Val/Sensor_{i}', weight, e)
            
            for key, scheduler in self.schedulers.items():
                if key in ['MultiSensorHead0', 'SensorAttention0']:
                    print(key)
                    scheduler.step(avg_loss)
                    print(scheduler.get_last_lr())

            classification_metrics = self.TesterMultiSensor()

            # Log test metrics
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/Accuracy',
                            classification_metrics[f"MultiSensorHead0"]['Accuracy'], e)
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/F1_Score_Macro',
                            classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], e)
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/F1_Score_Weighted',
                            classification_metrics[f"MultiSensorHead0"]['F1_Score_Weighted'], e)


        if self.wandb == True:
            self.logger.close()

        log("Training finished")

        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/ActivityBased/{self.experiment}/{self.seed}/{self.id}/'
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists
        log(f"Saving models in {path_models}")

        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)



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




if __name__ == '__main__':
    args = args_parse()
    dataset_sensors = _get_sensors_indices(args.dataset)
    NSensors = dataset_sensors['NSensors']

    MODELS = {f"Encoder{a}":HAR_CNN(6, args.nclass, args) for a in range(NSensors) }
    MODELS.update({f"ClassifierHead{a}": ClassifierHead(128, args) for a in range(NSensors)})
    MODELS.update({f"ProjectionHead{a}": ProjectionHead(128, args) for a in range(NSensors)})
    MODELS.update({f"MultiSensorHead0": ClassifierHead(128, args)})
    MODELS.update({f"SensorAttention0": SensorAttention(128, 64)})



    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        'CriterionProjectioHead':NTXentLoss()
    }

    OPTIMIZER = {name: Adam(model.parameters(), lr = args.lr) for name, model in MODELS.items()}

    DATALOADERS = get_dataloader(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    classification_performance= Trainer.Tester()


    print(classification_performance)

    print_results(classification_performance)
