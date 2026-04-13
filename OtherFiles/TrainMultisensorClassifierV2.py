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
from datetime import datetime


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
        self.EARLYSTOPPERS = {}
        self.args = args
        for key, mode in Models.items():
            if key == 'MultiSensorHead0' or key == 'SensorAttention0':
                self.EARLYSTOPPERS[key] = EarlyStopping(patience = 10, delta= 0.001, path = DATA_PATH)
            else:
                self.EARLYSTOPPERS[key] = EarlyStopping(patience = 10, delta= 0.001, path = DATA_PATH)
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_ClassifierMultisensor_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}__id_{self.id}",
                            log_dir=DATA_PATH+'TensorboardLogs/')
            # for key,model in self.MODELS.items():
            #     dummy_input = None
            #     if 'ClassifierHead' in key or 'ProjectionHead' in key:
            #         dummy_input = torch.randn(2, 128).to(self.device)
            #     elif 'Encoder' in key:
            #         dummy_input = torch.randn(2, 1, self.nsignal, self.window).to(self.device)
            #     elif 'MultiSensor' in key:
            #         dummy_input = torch.randn(2, self.nsignal*128).to(self.device)
            #     elif 'SensorAttention' in key:
            #         dummy_input = torch.randn(2, self.nsignal,128).to(self.device)

            #     self.logger.log_graph(model, dummy_input)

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
        optimizerMultiSensor = self.OPTIMIZERS['MultiSensorHead0'] # or whatever name you used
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
            # optimizerSensorAttention.zero_grad()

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
                GeneralEncoder,_ = self.MODELS[f"CommonEncoder0"](sensor_samples)
                encoder_out = self.MODELS[f"Encoder{id}"](GeneralEncoder)
                # You can also explicitly detach if you like:
                # encoder_out = encoder_out.detach()

                sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

            # # ---- 2) Stack or concatenate embeddings for the attention block ----
            # # We'll assume the attention block expects shape: (batch_size, NSensors, d)
            # # If each encoder_out is (batch_size, d), stack along dim=1:
            Z = torch.stack(sensor_embeddings, dim=1)  # (batch_size, NSensors, d)

            # # ---- 3) Fused representation via attention block ----
            # # We'll assume you have something like self.MODELS["AttentionBlock"]
            # # that returns (z_fused, attention_weights)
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
            # optimizerSensorAttention.step()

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
        avg_weights = None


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
                    GeneralEncoder,_ = self.MODELS[f"CommonEncoder0"](sensor_samples)
                    encoder_out = self.MODELS[f"Encoder{id}"](GeneralEncoder)
                    # You can also explicitly detach if you like:
                    # encoder_out = encoder_out.detach()

                    sensor_embeddings.append(encoder_out)  # shape: (batch_size, d)

                # ---- 2) Stack or concatenate embeddings for the attention block ----
                # We'll assume the attention block expects shape: (batch_size, NSensors, d)
                # If each encoder_out is (batch_size, d), stack along dim=1:
                Z = torch.stack(sensor_embeddings, dim=1)  # (batch_size, NSensors, d)

                # # ---- 3) Fused representation via attention block ----
                # # We'll assume you have something like self.MODELS["AttentionBlock"]
                # # that returns (z_fused, attention_weights)
                z_fused, attention_weights = self.MODELS["SensorAttention0"](Z)  # shape (batch_size, d_fused)

                # # ---- 4) Classify using the multi-sensor classifier head ----
                # # If you have multiple heads (MultiSensorClassifierHead0, etc.),
                # # pick the one you want. Here, assume just one named "MultiSensorClassifierHead"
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

        avg_weights = None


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
                    GeneralEncoder,_ = self.MODELS[f"CommonEncoder0"](sensor_samples)
                    encoder_out = self.MODELS[f"Encoder{id}"](GeneralEncoder)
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
        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/'
        self.schedulers = {}
        stopTraining = False
        for key, optimizer in self.OPTIMIZERS.items():
            self.schedulers[key] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # monitor for a decrease in loss
                factor=0.1,  # multiply LR by this factor on plateau
                patience=5,  # number of epochs to wait before reducing LR
                verbose=True
            )

        for model_name, model in self.MODELS.items():
            print(model_name)
            if 'MultiSensorHead' not in model_name:
                print(model_name)
                save_path = os.path.join(path_models, f"{model_name}.pt")
                log(f"Saving {model_name} to {save_path}")
                self.MODELS[model_name] = torch.load(save_path).to(self.device)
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

            # # Log attention weights evolution per sensor
            # for i, weight in enumerate(avg_weights):
            #     self.logger.log_scalar(f'Attention Weights/Train/Sensor_{i}', weight, e)

            # # Create a bar plot using Matplotlib for attention weights
            # plt.figure(figsize=(8, 4))
            # plt.bar(range(len(avg_weights)), avg_weights)
            # plt.xlabel("Sensor")
            # plt.ylabel("Attention Weight")
            # plt.title("Average Attention per Sensor")
            # plt.grid(True)

            # # Log the figure to TensorBoard
            # self.logger.writer.add_figure("Attention Weights", plt.gcf(), global_step=e)

            classification_metrics, avg_loss, avg_weights = self.validation_multi_sensor_one_epoch(e)
            self.logger.log_scalar(f'Loss/Val/MultiSensorHead0', avg_loss, e)

            # Log validation metrics
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/Accuracy',
                              classification_metrics[f"MultiSensorHead0"]['Accuracy'], e)
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Macro',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], e)
            self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Weighted',
                              classification_metrics[f"MultiSensorHead0"]['F1_Score_Weighted'], e)

            # # Log attention weights evolution per sensor
            # for i, weight in enumerate(avg_weights):
            #     self.logger.log_scalar(f'Attention Weights/Val/Sensor_{i}', weight, e)
            
            for key, scheduler in self.schedulers.items():
                if key in ['MultiSensorHead0', 'SensorAttention0']:
                    print(key)
                    scheduler.step(avg_loss)
                    print(scheduler.get_last_lr())
                    PATH = f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/classifier/'
                    self.EARLYSTOPPERS[key](classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], self.MODELS[key],key,PATH,self.args)
                    if self.EARLYSTOPPERS[key].counter == self.EARLYSTOPPERS[key].patience:
                        stopTraining = True
                        model_tmp = self.EARLYSTOPPERS[key].save_checkpoint( classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'],key,PATH,self.args)
                        self.MODELS[key] = model_tmp

            classification_metrics = self.TesterMultiSensor()

            # Log test metrics
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/Accuracy',
                            classification_metrics[f"MultiSensorHead0"]['Accuracy'], e)
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/F1_Score_Macro',
                            classification_metrics[f"MultiSensorHead0"]['F1_Score_Macro'], e)
            self.logger.log_scalar(f'Metrics/Test/MultiSensorHead0/F1_Score_Weighted',
                            classification_metrics[f"MultiSensorHead0"]['F1_Score_Weighted'], e)
            
            if stopTraining == True:
                print("We have trigger the early stopping")
                break


        if self.wandb == True:
            self.logger.close()

        log("Training finished")

        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/UnisensorEncoder/{self.experiment}/{self.seed}/{self.id}/classifier/'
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
    old_seed = args.seed
    args.seed = 0
    dataset_sensors = _get_sensors_indices(args.dataset)
    NSensors = dataset_sensors['NSensors']
    
    MODELS = {f"Encoder{a}":HAR_CNN(6, args.nclass, args) for a in range(NSensors) }
    MODELS.update({f"CommonEncoder0":HAR_CNN(6, args.nclass, args) })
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
    args.seed = old_seed


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()
    classification_performance= Trainer.TesterMultiSensor()




    print(classification_performance)

    print_results(classification_performance)
