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



# ╔═══════════════════════════════════════╗
# ║ Models we need for this baseline      ║
# ╚═══════════════════════════════════════╝

from models.ClassifierHead import ClassifierHead
from models.CommonEncoderV1 import CommonEnocderCNN
from models.SpecializedEnocderV4 import SpecializedEncoderCNN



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
                    "6":list(range(30, 36)),
                    "7":list(range(36, 42)),
                    "8":list(range(42, 48)),
                    "9":list(range(48, 54)),
                    "NSensors": 9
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
    parser.add_argument('--lr',     type=float, default=1e-4)
    parser.add_argument('--epochs', type=int,   default=60)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='PAMAP2')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model_name', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=1)
    parser.add_argument('--wandb',  type=bool,  default=True)
    parser.add_argument('--bs',     type=int,   default=128)
    parser.add_argument('--sensorPosition',     type=int,   default=0)
    parser.add_argument('--nsensor' ,type=int,   default=0 )
    parser.add_argument('--nsignal', type=int, default=0)
    parser.add_argument('--nclass', type=int,   default=0 )
    parser.add_argument('--window', type=int,   default=0)
    parser.add_argument('--trainsize' ,type=float,   default=1.0)
    parser.add_argument('--temperature' ,type=float,   default=0.1)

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
            self.EARLYSTOPPERS[key] = EarlyStopping(patience = 20, delta= 0.001, path = DATA_PATH)

        self.FrozenBranches = {a:False for a in range(self.nsensor)}
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_AllInSingleSensorBaseline_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}_ID_{self.id}",
                            log_dir=DATA_PATH+'TensorboardLogs/')


            layout = {}

            for i in range(self.nsensor):
                layout[f"Sensor_{i}"] = {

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
                    ]]
                }
            self.logger.define_custom_layout(layout)


    def train_one_epoch(self,e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}

        classification_performance = {
            f"ClassifierHead{key}": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
        }
        target_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}
        predictions_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'


        DatasetInformation = _get_sensors_indices(self.dataset)
        KeysDatasetInformation = list(DatasetInformation.keys())
        sensor_index = DatasetInformation[KeysDatasetInformation[self.sensorPosition]]
        SensorList = []

        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):

            batch_size, num_signals, window_size = samples.shape
            num_sensors = self.nsensor  # Change according to your data
            signals_per_sensor = num_signals // num_sensors  # Ensuring division is exact

            samples = samples.view(batch_size * num_sensors, signals_per_sensor, window_size)
            samples = torch.unsqueeze(samples, 1).float().to(self.device)  # Adding channel dim if needed
            labels = labels.repeat_interleave(num_sensors).long().to(self.device)
            LabelSensor = torch.arange(num_sensors).repeat(batch_size)

            perm = torch.randperm(samples.size(0))
            FinalDataSamples = samples[perm]
            FinalLabels = labels[perm]
            FinalSensorLabel = LabelSensor[perm]


            self.OPTIMIZERS[f"CommonEncoder{self.sensorPosition}"].zero_grad()
            self.OPTIMIZERS[f"Encoder{self.sensorPosition}"].zero_grad()
            self.OPTIMIZERS[f"ClassifierHead{self.sensorPosition}"].zero_grad()


            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------
            general_encoder = self.MODELS[f"CommonEncoder{self.sensorPosition}"]
            encoder = self.MODELS[f"Encoder{self.sensorPosition}"]
            classifier_head = self.MODELS[f"ClassifierHead{self.sensorPosition}"]

            # (A) For classification: do NOT detach => gradient flows to general_encoder
            GeneralEmbeddings, features = general_encoder(FinalDataSamples)
            EmbeddingsClassifierHead = encoder(GeneralEmbeddings, features)

            # Classification
            class_out = classifier_head(EmbeddingsClassifierHead)
            loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, FinalLabels)


            running_loss[f"ClassifierHead{self.sensorPosition}"] += loss_class.item()
            total_samples[f"ClassifierHead{self.sensorPosition}"] += FinalLabels.size(0)

            # ----------------------------------------------------
            # 2E) Backprop and optimizer step for this mini-batch
            # ----------------------------------------------------
            loss_class.backward()

            self.OPTIMIZERS[F"CommonEncoder{self.sensorPosition}"].step()
            self.OPTIMIZERS[f"Encoder{self.sensorPosition}"].step()
            self.OPTIMIZERS[f"ClassifierHead{self.sensorPosition}"].step()

            # Collect targets and predictions for metrics.
            target_list[f"ClassifierHead{self.sensorPosition}"].append(FinalLabels.detach().cpu().numpy())
            SensorList.append(FinalSensorLabel.detach().cpu().numpy())
            # Collect targets and predictions for metrics.
            predictions_list[f"ClassifierHead{self.sensorPosition}"].append(
                torch.argmax(softmax(class_out), dim=1)
                .detach().cpu().numpy()
            )

        PredicitonResultsPerSensor = {a:{'y_true':None, 'y_pred':None} for a in range(self.nsensor)}
        ClassifierKey = f"ClassifierHead{self.sensorPosition}"
        EncoderKey = f"Encoder{self.sensorPosition}"
        y_true = np.concatenate(target_list[ClassifierKey])
        y_pred = np.concatenate(predictions_list[ClassifierKey])
        SensorInfo = np.concatenate(SensorList)



        for key, value in PredicitonResultsPerSensor.items():
            mask = np.where(SensorInfo == int(key))
            PredicitonResultsPerSensor[key]['y_true'] = y_true[mask]
            PredicitonResultsPerSensor[key]['y_pred'] = y_pred[mask]
        
            ClassifierKey = f"ClassifierHead{key}"
            EncoderKey = f"Encoder{key}"
            labels_unique = np.unique(y_true[mask])

            classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='macro'
            )
            classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='weighted'
            )
            classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                y_true=y_true[mask], y_pred=y_pred[mask]
            )
        ClassifierKey = f"ClassifierHead{self.sensorPosition}"
        EncoderKey = f"Encoder{self.sensorPosition}"
        

        average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
        average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]

        return classification_performance, average_loss


    def validation(self, e):
        with torch.no_grad():
           # --------------------------------------------------------
            # 1) Freeze / unfreeze models as you currently do
            # --------------------------------------------------------
            average_loss = {key: 0.0 for key in self.MODELS.keys()}
            running_loss = {key: 0.0 for key in self.MODELS.keys()}
            total_samples = {key: 0 for key in self.MODELS.keys()}

            classification_performance = {
            f"ClassifierHead{key}": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
            }
            target_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}
            predictions_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}

            softmax = nn.Softmax(dim=1)
            pattern = r'\d+'


            DatasetInformation = _get_sensors_indices(self.dataset)
            KeysDatasetInformation = list(DatasetInformation.keys())
            sensor_index = DatasetInformation[KeysDatasetInformation[self.sensorPosition]]
            SensorList = []

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):

                batch_size, num_signals, window_size = samples.shape
                num_sensors = self.nsensor  # Change according to your data
                signals_per_sensor = num_signals // num_sensors  # Ensuring division is exact

                samples = samples.view(batch_size * num_sensors, signals_per_sensor, window_size)
                samples = torch.unsqueeze(samples, 1).float().to(self.device)  # Adding channel dim if needed
                labels = labels.repeat_interleave(num_sensors).long().to(self.device)
                LabelSensor = torch.arange(num_sensors).repeat(batch_size)

                perm = torch.randperm(samples.size(0))
                FinalDataSamples = samples[perm]
                FinalLabels = labels[perm]
                FinalSensorLabel = LabelSensor[perm]

                # ----------------------------------------------
                # Forward pass
                # ------------------------------------------------
                general_encoder = self.MODELS[f"CommonEncoder{self.sensorPosition}"]
                encoder = self.MODELS[f"Encoder{self.sensorPosition}"]
                classifier_head = self.MODELS[f"ClassifierHead{self.sensorPosition}"]

                # (A) For classification: do NOT detach => gradient flows to general_encoder
                GeneralEmbeddings, features = general_encoder(FinalDataSamples)
                EmbeddingsClassifierHead = encoder(GeneralEmbeddings, features)

                # Classification
                class_out = classifier_head(EmbeddingsClassifierHead)
                loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, FinalLabels)


                running_loss[f"ClassifierHead{self.sensorPosition}"] += loss_class.item()
                total_samples[f"ClassifierHead{self.sensorPosition}"] += FinalLabels.size(0)

                # Collect targets and predictions for metrics.
                target_list[f"ClassifierHead{self.sensorPosition}"].append(FinalLabels.detach().cpu().numpy())
                SensorList.append(FinalSensorLabel.detach().cpu().numpy())
                # Collect targets and predictions for metrics.
                predictions_list[f"ClassifierHead{self.sensorPosition}"].append(
                    torch.argmax(softmax(class_out), dim=1)
                    .detach().cpu().numpy()
                )

            PredicitonResultsPerSensor = {a:{'y_true':None, 'y_pred':None} for a in range(self.nsensor)}
            ClassifierKey = f"ClassifierHead{self.sensorPosition}"
            EncoderKey = f"Encoder{self.sensorPosition}"
            y_true = np.concatenate(target_list[ClassifierKey])
            y_pred = np.concatenate(predictions_list[ClassifierKey])
            SensorInfo = np.concatenate(SensorList)



            for key, value in PredicitonResultsPerSensor.items():
                mask = np.where(SensorInfo == int(key))
                PredicitonResultsPerSensor[key]['y_true'] = y_true[mask]
                PredicitonResultsPerSensor[key]['y_pred'] = y_pred[mask]
            
                ClassifierKey = f"ClassifierHead{key}"
                EncoderKey = f"Encoder{key}"
                labels_unique = np.unique(y_true[mask])

                classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                    y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='macro'
                )
                classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='weighted'
                )
                classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                    y_true=y_true[mask], y_pred=y_pred[mask]
                )
            ClassifierKey = f"ClassifierHead{self.sensorPosition}"
            EncoderKey = f"Encoder{self.sensorPosition}"

            average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]
            average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[ClassifierKey]

            return classification_performance, average_loss

    def Tester(self):
        with torch.no_grad():
           # --------------------------------------------------------
            # 1) Freeze / unfreeze models as you currently do
            # --------------------------------------------------------
            average_loss = {key: 0.0 for key in self.MODELS.keys()}
            running_loss = {key: 0.0 for key in self.MODELS.keys()}
            total_samples = {key: 0 for key in self.MODELS.keys()}

            classification_performance = {
            f"ClassifierHead{key}": {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
            }
            target_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}
            predictions_list = {f"ClassifierHead{key}": [] for key in range(self.nsensor)}

            softmax = nn.Softmax(dim=1)
            pattern = r'\d+'


            DatasetInformation = _get_sensors_indices(self.dataset)
            KeysDatasetInformation = list(DatasetInformation.keys())
            sensor_index = DatasetInformation[KeysDatasetInformation[self.sensorPosition]]
            SensorList = []

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):

                batch_size, num_signals, window_size = samples.shape
                num_sensors = self.nsensor  # Change according to your data
                signals_per_sensor = num_signals // num_sensors  # Ensuring division is exact

                samples = samples.view(batch_size * num_sensors, signals_per_sensor, window_size)
                samples = torch.unsqueeze(samples, 1).float().to(self.device)  # Adding channel dim if needed
                labels = labels.repeat_interleave(num_sensors).long().to(self.device)
                LabelSensor = torch.arange(num_sensors).repeat(batch_size)

                perm = torch.randperm(samples.size(0))
                FinalDataSamples = samples[perm]
                FinalLabels = labels[perm]
                FinalSensorLabel = LabelSensor[perm]

                # ----------------------------------------------
                # Forward pass
                # ------------------------------------------------
                general_encoder = self.MODELS[f"CommonEncoder{self.sensorPosition}"]
                encoder = self.MODELS[f"Encoder{self.sensorPosition}"]
                classifier_head = self.MODELS[f"ClassifierHead{self.sensorPosition}"]

                # (A) For classification: do NOT detach => gradient flows to general_encoder
                GeneralEmbeddings, features = general_encoder(FinalDataSamples)
                EmbeddingsClassifierHead = encoder(GeneralEmbeddings, features)

                # Classification
                class_out = classifier_head(EmbeddingsClassifierHead)
                loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, FinalLabels)


                running_loss[f"ClassifierHead{self.sensorPosition}"] += loss_class.item()
                total_samples[f"ClassifierHead{self.sensorPosition}"] += FinalLabels.size(0)

                # Collect targets and predictions for metrics.
                target_list[f"ClassifierHead{self.sensorPosition}"].append(FinalLabels.detach().cpu().numpy())
                SensorList.append(FinalSensorLabel.detach().cpu().numpy())
                # Collect targets and predictions for metrics.
                predictions_list[f"ClassifierHead{self.sensorPosition}"].append(
                    torch.argmax(softmax(class_out), dim=1)
                    .detach().cpu().numpy()
                )

            PredicitonResultsPerSensor = {a:{'y_true':None, 'y_pred':None} for a in range(self.nsensor)}
            ClassifierKey = f"ClassifierHead{self.sensorPosition}"
            EncoderKey = f"Encoder{self.sensorPosition}"
            y_true = np.concatenate(target_list[ClassifierKey])
            y_pred = np.concatenate(predictions_list[ClassifierKey])
            SensorInfo = np.concatenate(SensorList)



            for key, value in PredicitonResultsPerSensor.items():
                mask = np.where(SensorInfo == int(key))
                PredicitonResultsPerSensor[key]['y_true'] = y_true[mask]
                PredicitonResultsPerSensor[key]['y_pred'] = y_pred[mask]
            
                ClassifierKey = f"ClassifierHead{key}"
                labels_unique = np.unique(y_true[mask])

                classification_performance[ClassifierKey]['F1_Score_Macro'] = f1_score(
                    y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='macro'
                )
                classification_performance[ClassifierKey]['F1_Score_Weighted'] = f1_score(
                    y_true=y_true[mask], y_pred=y_pred[mask], labels=labels_unique, average='weighted'
                )
                classification_performance[ClassifierKey]['Accuracy'] = accuracy_score(
                    y_true=y_true[mask], y_pred=y_pred[mask]
                )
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
    

    



    def train(self):
        log("Training starts", "Training")

        self.schedulers = {}
        for key, optimizer in self.OPTIMIZERS.items():
            self.schedulers[key] = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',  # monitor for a decrease in loss
                factor=0.5,  # multiply LR by this factor on plateau
                patience=10,  # number of epochs to wait before reducing LR
                verbose=True
            )
        BreakTrainingLoop = False
        for e in range(self.epochs):
            classification_metrics, loss = self.train_one_epoch(e)
            print(classification_metrics)
            # Log Training Losses
            self.logger.log_scalar(f'Loss/Train/ClassifierHead{self.sensorPosition}', loss[f'ClassifierHead{self.sensorPosition}'], e)


            for sensor in range(self.nsensor):
                # Log training metrics
                self.logger.log_scalar(f'Metrics/Train/Classifier_{sensor}/Accuracy',
                                classification_metrics[f"ClassifierHead{sensor}"]['Accuracy'], e)
                self.logger.log_scalar(f'Metrics/Train/Classifier_{sensor}/F1_Score_Macro',
                                classification_metrics[f"ClassifierHead{sensor}"]['F1_Score_Macro'], e)
                self.logger.log_scalar(f'Metrics/Train/Classifier_{sensor}/F1_Score_Weighted',
                                classification_metrics[f"ClassifierHead{sensor}"]['F1_Score_Weighted'], e)


            if e % 1 == 0:
                log("Training Metrics", metric=classification_metrics)
                # Run validation every 5 epochs.
                val_classification_metrics, val_loss = self.validation(e)
                log("Validation Metrics", metric=val_classification_metrics)

                print(val_classification_metrics)

                # Log Validation Losses
                self.logger.log_scalar(f'Loss/Val/ClassifierHead{self.sensorPosition}', val_loss[f'ClassifierHead{self.sensorPosition}'], e)

                for sensor in range(self.nsensor):
                    # Log Validation Metrics
                    self.logger.log_scalar(f'Metrics/Val/Classifier_{sensor}/Accuracy',
                                    val_classification_metrics[f"ClassifierHead{sensor}"]['Accuracy'], e)
                    self.logger.log_scalar(f'Metrics/Val/Classifier_{sensor}/F1_Score_Macro',
                                    val_classification_metrics[f"ClassifierHead{sensor}"]['F1_Score_Macro'], e)
                    self.logger.log_scalar(f'Metrics/Val/Classifier_{sensor}/F1_Score_Weighted',
                                        val_classification_metrics[f"ClassifierHead{sensor}"]['F1_Score_Weighted'], e)

                counter = 0
                # Example: if loss_val_dict is keyed by optimizer name (or a corresponding key), then update each scheduler:
                for key, scheduler in self.schedulers.items():
                    PATH = f'models/{args.dataset}/InterpersonContrastive/AllInSingleSensorBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
                    print(key)
                    scheduler.step(val_loss[f'ClassifierHead{self.sensorPosition}'])
                    print(scheduler.get_last_lr())
                    EarlyStoppingValue = 0.0
                    for a in range(self.nsensor):
                        EarlyStoppingValue += val_classification_metrics[f"ClassifierHead{self.sensorPosition}"]['F1_Score_Weighted'] / self.nsensor

                    self.EARLYSTOPPERS[key](EarlyStoppingValue, self.MODELS[key],key,PATH,self.args)
                    
                    if self.EARLYSTOPPERS[key].counter == self.EARLYSTOPPERS[key].patience:
                        model_tmp = self.EARLYSTOPPERS[key].save_checkpoint( EarlyStoppingValue,key,PATH,self.args)
                        self.MODELS[key] = model_tmp
                        counter +=1
                        if counter == 3:
                            BreakTrainingLoop = True
            self.Tester()
            if BreakTrainingLoop == True:
                print("We reached the paitience")
                break
        self.Tester()

        
        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/AllInSingleSensorBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists
        log(f"Saving models in {path_models}")

        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)
    

        if self.wandb == True:
            self.logger.close()

        log("Training finished")







def print_results(classification_performance,args):
    # Retrieve classifier metrics from the dictionaries
    classifier_metrics = classification_performance.get(f"ClassifierHead{args.sensorPosition}", {})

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
    MODELS = {}
    a = args.sensorPosition
    
    assert a < NSensors

    MODELS.update({f"Encoder{a}":SpecializedEncoderCNN(6, args.nclass, args)})
    MODELS.update({f"ClassifierHead{a}": ClassifierHead(128, args)})
    MODELS.update({f"CommonEncoder{a}": CommonEnocderCNN(6, args.nclass, args)})
 


    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
    }

    OPTIMIZER = {name: Adam(model.parameters(), lr = args.lr) for name, model in MODELS.items()}

    DATALOADERS = get_dataloader(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    classification_performance= Trainer.Tester()


    print(classification_performance)

    print_results(classification_performance, args)
