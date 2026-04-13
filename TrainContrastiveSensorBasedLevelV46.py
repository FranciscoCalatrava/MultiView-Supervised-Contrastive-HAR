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
from models.MultiBranchVersion import MultiBranchModel
from utils.logger import Logger
from utils.functions import get_dataloader, EarlyStopping
import itertools
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.losses import SupConLoss
from pytorch_metric_learning.losses import NTXentLoss, IntraPairVarianceLoss, MultiSimilarityLoss, CircleLoss,SupConLoss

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
            "L": list(range(0, 6)),  # acceleration (3-5) and gyro (6-8)
            "A": list(range(6, 12)),  # acceleration (9-11) and gyro (12-14)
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
    parser.add_argument('--epochs', type=int,   default=300)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='PAMAP2')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model_name', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=20)
    parser.add_argument('--wandb',  type=bool,  default=True)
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

    args = parser.parse_args()

    ##Manual initialization that dependson the type of dataset

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256}
    nsensor = {'PAMAP2' :3, 'MHEALTH' :2, 'REALDISP' :3, 'DSADS':5}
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


        self.SensorMapper = {
            'PAMAP2':{0:0,1:1,2:2},
            'MHEALTH':{0:2,1:0,2:2},
            'DSADS':{0:2,1:0,2:0,3:1,4:1}
        }



        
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



    def train_one_epoch(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}
    
        classification_performance = {
            f'{key}': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
        }
        predictions_list = {
            f'{key}': [] for key in range(self.nsensor)
        }

        target_list = {
            f'{key}': [] for key in range(self.nsensor)
        }

        sensor_ids_list = []
        original_sensor_ids_list = []
        

        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'

        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):
            # Move data to device
            samples = torch.unsqueeze(samples, 1).float()
            labels = labels.long().to(self.device)

            n_sensors = samples.size(2) // 6
            samples = samples.view(samples.size(0), 1, n_sensors, 6, samples.size(-1))
            samples = samples.permute(0, 2, 1, 3, 4).contiguous()
            bs_sensors = samples.size(0)*samples.size(1)
            samples_reshaped = samples.view(bs_sensors, 1, 6, samples.size(-1))
            sensor_ids = torch.arange(n_sensors)  # [0,1,2] if n_sensors=3
            sensor_ids = sensor_ids.unsqueeze(0).expand(samples.size(0), n_sensors).contiguous().view(-1)

            samples_reshaped = samples_reshaped.to(self.device)

            original_ids = sensor_ids
            original_sensor_ids_list.append(original_ids)

            sensor_ids = torch.Tensor([self.SensorMapper[self.dataset][int(a.item())] for a in sensor_ids])
            sensor_ids = sensor_ids.long().to(self.device)
            sensor_ids_list.append(sensor_ids)



            # Zero gradients for all optimizers once per mini-batch
            for key, optimizer in self.OPTIMIZERS.items():
                optimizer.zero_grad()

            multi_branch_model = self.MODELS['MultiBranch'].to(self.device)

            # print(f"The input shape is {samples_reshaped.shape}")

            shared_projections, projections, classification = multi_branch_model(samples_reshaped, sensor_ids)


            # ----------------------------------------------------
            # 2B) Compute Contrastive Loss Across Sensors
            # ----------------------------------------------------

            total_classification_loss = 0.0
            all_projections_list = []
            all_shared_projections_list = []
            all_labels_list = []
            all_shared_labels_list = []

            for a,b, in zip(projections,classification):
                if classification[b].size(0) == labels.size(0):
                    new_labels = labels
                else:
                    ratio = classification[b].size(0) // labels.size(0)
                    new_labels = labels.repeat(ratio)


                all_projections_list.append(F.normalize(projections[a],dim = 1))
                # print(shared_projections[a].shape)
                all_shared_projections_list.append(F.normalize(shared_projections[a],dim = 1))
                combined_label = new_labels *n_sensors + int(a)
                all_labels_list.append(combined_label)
                all_shared_labels_list.append(new_labels)
                ##We get the classification loss 
                total_classification_loss += self.CRITERIONS['CriterionClassifierHead'](classification[b], new_labels)
                predictions_list[b].append(softmax(classification[b]).detach().cpu().numpy())
                target_list[b].append(labels.detach().cpu().numpy())


            mega_embeddings = torch.cat(all_projections_list, dim=0)
            mega_all_GeneralEmbeddings = torch.cat(all_shared_projections_list, dim=0)
            mega_labels = torch.cat(all_labels_list, dim=0)
            mega_contrastive_shared = torch.cat(all_shared_labels_list, dim=0)

            # Optional shuffling
            perm = torch.randperm(mega_embeddings.size(0))
            mega_embeddings = mega_embeddings[perm]
            mega_labels = mega_labels[perm]
            mega_contrastive_shared = mega_contrastive_shared[perm]
            mega_all_GeneralEmbeddings = mega_all_GeneralEmbeddings[perm]

            # print(mega_all_GeneralEmbeddings.shape)

            contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)
            contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](mega_all_GeneralEmbeddings, mega_contrastive_shared)

            # ----------------------------------------------------
            # 2C) Combine Losses and Backpropagate (only one backward pass per mini-batch)
            # ----------------------------------------------------
            total_class_loss = total_classification_loss * self.WClassifier
            total_loss_batch = total_class_loss + \
                (contrastive_loss) * self.WContrastivePosition + \
                (contrastive_loss_shared) * self.WContrastiveShared

            total_loss_batch.backward()
            self.OPTIMIZERS["MultiBranch"].step()

            running_loss['MultiBranch'] += total_loss_batch.item() * samples_reshaped.size(0)
            total_samples['MultiBranch'] += samples_reshaped.size(0)

        # --------------------------------------------------------
        # 3) After all mini-batches in this epoch, compute metrics
        # --------------------------------------------------------
        tensor_sensor_ids = torch.cat(sensor_ids_list)
        tensor_original_sensor_ids = torch.cat(original_sensor_ids_list)
        for id in range(self.nsensor):
            
            mask = torch.where(tensor_sensor_ids == id)
            print(mask)

            masked_original_ids = tensor_original_sensor_ids[mask[0].cpu()]

            if torch.unique(masked_original_ids).size() == 1:
                y_true = np.concatenate(target_list[f'{id}'])
                y_pred =np.argmax(np.concatenate(predictions_list[f'{id}']), axis=1)
                labels_unique = np.unique(y_true)

                classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )
            else:
                for a in torch.unique(masked_original_ids):
                    y_true = np.concatenate(target_list[f'{id}'])
                    mask_1 = torch.where(masked_original_ids == a)
                    y_pred = np.argmax(np.concatenate(predictions_list[f'{id}'])[mask_1[0].cpu().numpy()], axis=1)
                    labels_unique = np.unique(y_true)

                    classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                    )
                    classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                    )
                    classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                        y_true=y_true, y_pred=y_pred
                    )


            if total_samples["MultiBranch"] > 0:
                average_loss["MultiBranch"] = running_loss["MultiBranch"] / total_samples["MultiBranch"]

        return classification_performance, average_loss



    def validation(self, e):
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}
    
        classification_performance = {
            f'{key}': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
        }
        classification_performance.update({'3':{'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        predictions_list = {
            f'{key}': [] for key in range(self.nsensor)
        }

        target_list = {
            f'{key}': [] for key in range(self.nsensor)
        }
        
        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'


        original_sensor_ids_list = []
        sensor_ids_list=[]
        multi_branch_model = self.MODELS['MultiBranch'].to(self.device)
        multi_branch_model = multi_branch_model.eval()

    
        with torch.no_grad():

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):
                # Move data to device
                samples = torch.unsqueeze(samples, 1).float()
                labels = labels.long().to(self.device)

                n_sensors = samples.size(2) // 6
                samples = samples.view(samples.size(0), 1, n_sensors, 6, samples.size(-1))
                samples = samples.permute(0, 2, 1, 3, 4).contiguous()
                bs_sensors = samples.size(0)*samples.size(1)
                samples_reshaped = samples.view(bs_sensors, 1, 6, samples.size(-1))
                sensor_ids = torch.arange(n_sensors)  # [0,1,2] if n_sensors=3
                sensor_ids = sensor_ids.unsqueeze(0).expand(samples.size(0), n_sensors).contiguous().view(-1)

                original_ids = sensor_ids
                original_sensor_ids_list.append(original_ids)

                sensor_ids = torch.Tensor([self.SensorMapper[self.dataset][int(a.item())] for a in sensor_ids])
                sensor_ids = sensor_ids.long().to(self.device)
                sensor_ids_list.append(sensor_ids)
                samples_reshaped = samples_reshaped.to(self.device)


                

                # print(f"The input shape is {samples_reshaped.shape}")

                shared_projections, projections, classification = multi_branch_model(samples_reshaped, sensor_ids)


                # ----------------------------------------------------
                # 2B) Compute Contrastive Loss Across Sensors
                # ----------------------------------------------------

                total_classification_loss = 0.0
                all_projections_list = []
                all_shared_projections_list = []
                all_labels_list = []
                all_shared_labels_list = []

                for a,b, in zip(projections,classification):
                    if classification[b].size(0) == labels.size(0):
                        new_labels = labels
                    else:
                        ratio = classification[b].size(0) // labels.size(0)
                        new_labels = labels.repeat(ratio)
                    all_projections_list.append(F.normalize(projections[a],dim = 1))
                    # print(shared_projections[a].shape)
                    all_shared_projections_list.append(F.normalize(shared_projections[a],dim = 1))
                    combined_label = new_labels *n_sensors + int(a)
                    all_labels_list.append(combined_label)
                    all_shared_labels_list.append(new_labels)
                    ##We get the classification loss 
                    total_classification_loss += self.CRITERIONS['CriterionClassifierHead'](classification[b], new_labels)
                    predictions_list[b].append(softmax(classification[b]).detach().cpu().numpy())
                    target_list[b].append(labels.detach().cpu().numpy())

            mega_embeddings = torch.cat(all_projections_list, dim=0)
            mega_all_GeneralEmbeddings = torch.cat(all_shared_projections_list, dim=0)
            mega_labels = torch.cat(all_labels_list, dim=0)
            mega_contrastive_shared = torch.cat(all_shared_labels_list, dim=0)

            # Optional shuffling
            perm = torch.randperm(mega_embeddings.size(0))
            mega_embeddings = mega_embeddings[perm]
            mega_labels = mega_labels[perm]
            mega_contrastive_shared = mega_contrastive_shared[perm]
            mega_all_GeneralEmbeddings = mega_all_GeneralEmbeddings[perm]

            # print(mega_all_GeneralEmbeddings.shape)

            contrastive_loss = self.CRITERIONS['CriterionProjectioHead'](mega_embeddings, mega_labels)
            contrastive_loss_shared = self.CRITERIONS['CriterionSharedEncoder'](mega_all_GeneralEmbeddings, mega_contrastive_shared)

            # ----------------------------------------------------
            # 2C) Combine Losses and Backpropagate (only one backward pass per mini-batch)
            # ----------------------------------------------------
            total_class_loss = total_classification_loss * self.WClassifier
            total_loss_batch = total_class_loss + \
                (contrastive_loss) * self.WContrastivePosition + \
                (contrastive_loss_shared) * self.WContrastiveShared

  


            running_loss['MultiBranch'] += total_loss_batch.item() * samples_reshaped.size(0)
            total_samples['MultiBranch'] += samples_reshaped.size(0)

        # --------------------------------------------------------
        # 3) After all mini-batches in this epoch, compute metrics
        # --------------------------------------------------------
        tensor_sensor_ids = torch.cat(sensor_ids_list)
        tensor_original_sensor_ids = torch.cat(original_sensor_ids_list)
        aux = []
        for id in range(self.nsensor):
            y_true = np.concatenate(target_list[f'{id}'])

            mask = torch.where(tensor_sensor_ids == id)

            masked_original_ids = tensor_original_sensor_ids[mask[0].cpu()]

            if torch.unique(masked_original_ids).size() == 1:

                print(np.concatenate(predictions_list[f'{id}']).shape)

                y_pred = np.argmax(np.concatenate(predictions_list[f'{id}']), axis=1)
                labels_unique = np.unique(y_true)

                classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )

                aux.append(torch.Tensor(np.concatenate(predictions_list[f'{id}'])))
            else:
                for a in torch.unique(masked_original_ids):
                    mask_1 = torch.where(masked_original_ids == a)
                    y_pred = np.argmax(np.concatenate(predictions_list[f'{id}'])[mask_1[0].cpu().numpy()], axis=1)
                    labels_unique = np.unique(y_true)

                    classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                    )
                    classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                    )
                    classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                        y_true=y_true, y_pred=y_pred
                    )
                    aux.append(torch.Tensor(np.concatenate(predictions_list[f'{id}'])[mask_1]))
                    


        if total_samples["MultiBranch"] > 0:
            average_loss["MultiBranch"] = running_loss["MultiBranch"] / total_samples["MultiBranch"]

        print(f"The y_true is {y_true.shape}")


        y_pred = self.soft_vote(aux)
        classification_performance['3']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance['3']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance['3']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
        )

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
        # --------------------------------------------------------
        # 1) Freeze / unfreeze models as you currently do
        # --------------------------------------------------------
        average_loss = {key: 0.0 for key in self.MODELS.keys()}
        running_loss = {key: 0.0 for key in self.MODELS.keys()}
        total_samples = {key: 0 for key in self.MODELS.keys()}
    
        classification_performance = {
            f'{key}': {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
            for key in range(self.nsensor)
        }
        classification_performance.update({'3':{'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}})
        predictions_list = {
            f'{key}': [] for key in range(self.nsensor)
        }

        target_list = {
            f'{key}': [] for key in range(self.nsensor)
        }
        
        softmax = nn.Softmax(dim=1)
        pattern = r'\d+'


        original_sensor_ids_list = []
        sensor_ids_list=[]
        multi_branch_model = self.MODELS['MultiBranch'].to(self.device)
        multi_branch_model = multi_branch_model.eval()

    
        with torch.no_grad():

            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Test']):
                # Move data to device
                samples = torch.unsqueeze(samples, 1).float()
                labels = labels.long().to(self.device)

                n_sensors = samples.size(2) // 6
                samples = samples.view(samples.size(0), 1, n_sensors, 6, samples.size(-1))
                samples = samples.permute(0, 2, 1, 3, 4).contiguous()
                bs_sensors = samples.size(0)*samples.size(1)
                samples_reshaped = samples.view(bs_sensors, 1, 6, samples.size(-1))
                sensor_ids = torch.arange(n_sensors)  # [0,1,2] if n_sensors=3
                sensor_ids = sensor_ids.unsqueeze(0).expand(samples.size(0), n_sensors).contiguous().view(-1)

                original_ids = sensor_ids
                original_sensor_ids_list.append(original_ids)

                sensor_ids = torch.Tensor([self.SensorMapper[self.dataset][int(a.item())] for a in sensor_ids])
                sensor_ids = sensor_ids.long().to(self.device)
                sensor_ids_list.append(sensor_ids)
                samples_reshaped = samples_reshaped.to(self.device)


                # print(f"The input shape is {samples_reshaped.shape}")

                shared_projections, projections, classification = multi_branch_model(samples_reshaped, sensor_ids)




                for a,b, in zip(projections,classification):
                    predictions_list[b].append(softmax(classification[b]).detach().cpu().numpy())
                    target_list[b].append(labels.detach().cpu().numpy())


        # --------------------------------------------------------
        # 3) After all mini-batches in this epoch, compute metrics
        # --------------------------------------------------------
        tensor_sensor_ids = torch.cat(sensor_ids_list)
        tensor_original_sensor_ids = torch.cat(original_sensor_ids_list)
        aux = []
        for id in range(self.nsensor):
            y_true = np.concatenate(target_list[f'{id}'])

            mask = torch.where(tensor_sensor_ids == id)

            masked_original_ids = tensor_original_sensor_ids[mask[0].cpu()]

            if torch.unique(masked_original_ids).size() == 1:

                print(np.concatenate(predictions_list[f'{id}']).shape)

                y_pred = np.argmax(np.concatenate(predictions_list[f'{id}']), axis=1)
                labels_unique = np.unique(y_true)

                classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                )
                classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                )
                classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                    y_true=y_true, y_pred=y_pred
                )

                aux.append(torch.Tensor(np.concatenate(predictions_list[f'{id}'])))
            else:
                for a in torch.unique(masked_original_ids):
                    mask_1 = torch.where(masked_original_ids == a)
                    y_pred = np.argmax(np.concatenate(predictions_list[f'{id}'])[mask_1[0].cpu().numpy()], axis=1)
                    labels_unique = np.unique(y_true)

                    classification_performance[f'{id}']['F1_Score_Macro'] = f1_score(
                    y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
                    )
                    classification_performance[f'{id}']['F1_Score_Weighted'] = f1_score(
                        y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
                    )
                    classification_performance[f'{id}']['Accuracy'] = accuracy_score(
                        y_true=y_true, y_pred=y_pred
                    )
                    aux.append(torch.Tensor(np.concatenate(predictions_list[f'{id}'])[mask_1]))
                    


        if total_samples["MultiBranch"] > 0:
            average_loss["MultiBranch"] = running_loss["MultiBranch"] / total_samples["MultiBranch"]

        print(f"The y_true is {y_true.shape}")


        y_pred = self.soft_vote(aux)
        classification_performance['3']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance['3']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance['3']['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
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
            classification_metrics, loss = self.train_one_epoch(e)
            log("Training Metrics", metric=classification_metrics)
            # Run validation every 5 epochs.
            val_classification_metrics, val_loss = self.validation(e)
            log("Validation Metrics", metric=val_classification_metrics)

            test_metrics = self.Tester()
            print(test_metrics)
            # if not all(self.FrozenBranches[b] for b in self.FrozenBranches):
            #     for i in range(self.nsensor):
            #         # Log Training Losses
            #         self.logger.log_scalar(f'Loss/Train/Encoder{i}', loss[f'Encoder{i}'], e)
            #         self.logger.log_scalar(f'Loss/Train/ProjectionHead{i}', loss[f'ProjectionHead{i}'], e)
            #         self.logger.log_scalar(f'Loss/Train/ClassifierHead{i}', loss[f'ClassifierHead{i}'], e)
                    

            #         # Log training metrics
            #         self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/Accuracy',
            #                         classification_metrics[f"ClassifierHead{i}"]['Accuracy'], e)
            #         self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/F1_Score_Macro',
            #                         classification_metrics[f"ClassifierHead{i}"]['F1_Score_Macro'], e)
            #         self.logger.log_scalar(f'Metrics/Train/Classifier_{i}/F1_Score_Weighted',
            #                         classification_metrics[f"ClassifierHead{i}"]['F1_Score_Weighted'], e)
            #     # Log training metrics
            #     self.logger.log_scalar(f'Loss/Train/SensorPositionHead0', loss[f'SensorPositionHead0'], e)
            #     self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/Accuracy',
            #                     classification_metrics[f"SensorPositionHead0"]['Accuracy'], e)
            #     self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/F1_Score_Macro',
            #                     classification_metrics[f"SensorPositionHead0"]['F1_Score_Macro'], e)
            #     self.logger.log_scalar(f'Metrics/Train/SensorPositionHead0/F1_Score_Weighted',
            #                     classification_metrics[f"SensorPositionHead0"]['F1_Score_Weighted'], e)
                    
            for key, optimizer in self.OPTIMIZERS.items():
                self.schedulers[key].step(val_loss["MultiBranch"])
            ########################################
            # 4) Check if all branches are frozen
            ########################################
            if stop_training == True:
                break
            if all(self.FrozenBranches[b] for b in self.FrozenBranches):
                print(f"All branches have been frozen at epoch {e}. Stopping training.")
                break
        
        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/'
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists
        log(f"Saving models in {path_models}")

        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)
    

        if self.wandb == True:
            self.logger.close()

        log("Training finished")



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

    MODELS = {f"MultiBranch":MultiBranchModel(args)}
 


    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        'CriterionProjectioHead':NTXentLoss(temperature = 0.1),
        'CriterionSharedEncoder':SupConLoss(temperature = 0.1)
    }

    OPTIMIZER = {}

    for name, model in MODELS.items():
        OPTIMIZER[name] = Adam(model.parameters(), lr = args.lr, weight_decay=1e-5)


    DATALOADERS = get_dataloader(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    classification_performance= Trainer.Tester()


    print(classification_performance)

    print_results(classification_performance)
