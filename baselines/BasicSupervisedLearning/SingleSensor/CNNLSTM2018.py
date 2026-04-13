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


import copy

import random
import re
import argparse
import json
from datetime import datetime
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
from tabulate import tabulate
import itertools



# ╔═════════════════════════════════╗
# ║ PYTORCH                         ║
# ╚═════════════════════════════════╝
import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F


# ╔═════════════════════════════════╗
# ║ MODELS & UTILS                  ║
# ╚═════════════════════════════════╝
from utils.logger import Logger
from utils.functions import get_dataloader, get_dataset_h5
from utils.functions import EarlyStopping1 as EarlyStopping


CUDA_LAUNCH_BLOCKING=1

torch.autograd.set_detect_anomaly(True)

def set_random_seed(SEED):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class CNNLSTM2016(nn.Module):
    def __init__(self, SILDE_WINDOW, no_of_class, no_of_sensor_channel):
        super().__init__()
        
        self.no_of_class = no_of_class
        
        self.conv_channel = 64
        self.kernel_size = (5, 1)
        self.hidden_dim = 128
        self.no_of_conv_layer = 4
        self.lstm_dropout = 0.5
        self.final_sequence_length = SILDE_WINDOW - self.no_of_conv_layer * (self.kernel_size[0] - 1)
        self.lstm1_input_size = self.conv_channel * no_of_sensor_channel
        
        # self.input_bn = nn.BatchNorm2d(no_of_sensor_channel, affine = False)
        
        self.cnn2d_1 = nn.Conv2d(in_channels = 1, out_channels = self.conv_channel, kernel_size = self.kernel_size)
        # self.conv1_bn = nn.BatchNorm2d(self.conv_channel)
        
        self.cnn2d_2 = nn.Conv2d(in_channels = self.conv_channel, out_channels = self.conv_channel, kernel_size = self.kernel_size)
        # self.conv2_bn = nn.BatchNorm2d(self.conv_channel)
        
        self.cnn2d_3 = nn.Conv2d(in_channels = self.conv_channel, out_channels = self.conv_channel, kernel_size = self.kernel_size)
        # self.conv3_bn = nn.BatchNorm2d(self.conv_channel)
        
        self.cnn2d_4 = nn.Conv2d(in_channels = self.conv_channel, out_channels = self.conv_channel, kernel_size = self.kernel_size)
        # self.conv4_bn = nn.BatchNorm2d(self.conv_channel)
        
        #self.conv_bn = nn.BatchNorm1d(self.final_sequence_length)
        # self.conv_bn = nn.BatchNorm2d(no_of_sensor_channel, affine = False)
        #self.relu = nn.ReLU()
        
        
        # self.lstm = nn.LSTM(batch_first = True, num_layers = 2, input_size  = self.lstm1_input_size, hidden_size = self.hidden_dim)
        # self.lstm_bn = nn.BatchNorm1d(self.final_sequence_length, affine = False)
        
        self.lstm1 = nn.LSTM(batch_first = True, input_size  = self.lstm1_input_size, hidden_size = self.hidden_dim)
        self.lstm1_bn = nn.BatchNorm1d(self.final_sequence_length)
        
        self.lstm2 = nn.LSTM(batch_first = True, input_size  = self.hidden_dim, hidden_size = self.hidden_dim)
        self.lstm2_bn = nn.BatchNorm1d(self.final_sequence_length)

        self.fc1 = nn.Linear(128, self.no_of_class)
        
    def forward(self, x):
        # print(x.shape)
        x = torch.transpose(x,2,3)
        
        # x = torch.transpose(x, 1, 3)
        # x = self.input_bn(x)
        # x = torch.transpose(x, 1, 3)
        
        x = self.cnn2d_1(x)
        x = F.relu(x)

        
        x = self.cnn2d_2(x)
        x = F.relu(x)


        x = self.cnn2d_3(x)
        x = F.relu(x)


        x = self.cnn2d_4(x)
        x = F.relu(x)

        
        # x = torch.transpose(x, 1, 3)
        # x = self.conv_bn(x)
        # x = torch.transpose(x, 1, 3)
        
        x = torch.transpose(x, 1, 2)
        x = torch.reshape(x, (x.size()[0], x.size()[1], -1))
        
        
        # x, hidden = self.lstm(x)
        # x = self.lstm_bn(x)
        
        x, hidden = self.lstm1(x)
        x = self.lstm1_bn(x)
        #hidden = self.lstm1_bn(hidden)
        x, hidden = self.lstm2(x)
        x = self.lstm2_bn(x)

        
        #print(x.size())
        feature_map = x[:,-1,:]
        #print(x.size())
        
        x = self.fc1(feature_map)
        #x = F.softmax(x)
        #int(x.size()[0] / self.final_sequence_length)
        # x = torch.reshape(x, (-1, self.final_sequence_length, self.no_of_class))
        # x = x[:, -1, :]
        #print(x.size())
        #tensor_to_csv(x, 'layer_fc1_data')
        #tensor_to_csv(x, 'output_data')
        return x

def _get_sensors_indices(dataset):
    datasets = {
        "DSADS": {
            "T": list(range(0, 6)),  # Indices 0-8 for T (trunk)
            "RA": list(range(6, 12)),  # Indices 9-17 for right arm
            "LA": list(range(12, 18)),  # Indices 18-26 for left arm
            "RL": list(range(18, 24)),  # Indices 27-35 for right leg
            "LL": list(range(24, 30)),  # Indices 36-44 for left leg
            "NSensors":5
        },
        "MHEALTH": {
            "left_ankle_sensor": list(range(0, 6)),  # acceleration (3-5) and gyro (6-8)
            "right_lower_arm_sensor": list(range(6, 12)),  # acceleration (9-11) and gyro (12-14)
            "NSensors": 2
            # "activityID" is at index 15.
        },
        "PAMAP2": {
                   "BACK": list(range(0, 6)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
                    "RUA": list(range(6, 12)),  # Columns 6-11
                    "RLA": list(range(12, 18)),  # Columns 12-17
                    "NSensors": 3
                    },
        "OPPORTUNITY": {
                'T' : range(0,6),
                'A' : range(26,32),
                'a1': range(52,58),
                "NSensors": 3},
        "REALDISP": {
                    "1": list(range(30, 36)),  # Columns 0-5: [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
                    "2": list(range(48, 54)),  # Columns 6-11
                    "3": list(range(0, 6)),  # Columns 24-29
                    "4":list(range(24, 30)),
                    "5":list(range(12, 18)),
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


import torch
from typing import Dict, Any

def _recursive_compare(a: Any, b: Any) -> bool:
    """
    Recursively compare nested dict/list/tuple/Tensor/scalar structures.
    Returns True if they match exactly.
    """
    # dict vs dict
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            print(f"Key sets differ: {set(a.keys())} vs {set(b.keys())}")
            return False
        return all(_recursive_compare(a[k], b[k]) for k in a)

    # list/tuple vs list/tuple
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            print(f"Lengths differ: {len(a)} vs {len(b)}")
            return False
        return all(_recursive_compare(x, y) for x, y in zip(a, b))

    # Tensor vs Tensor
    if torch.is_tensor(a) and torch.is_tensor(b):
        return torch.equal(a, b)

    # scalars, strings, etc.
    return a == b


def compare_models_and_optimizers(
    current_models:     Dict[str, torch.nn.Module],
    ckpt_models:        Dict[str, torch.nn.Module],
    current_optims:     Dict[str, torch.optim.Optimizer],
    ckpt_optims:        Dict[str, torch.optim.Optimizer],
) -> Dict[str, bool]:
    """
    For each key in current_models/current_optims, compare against the corresponding
    module/optimizer in ckpt_models/ckpt_optims. Returns a dict:
       {
         "model:<name>": True|False,
         "optim:<name>": True|False,
         ...
       }
    True means their state_dicts match exactly.
    """
    results: Dict[str, bool] = {}

    # --- compare models ---
    for name, model in current_models.items():
        if name not in ckpt_models:
            print(f"❗ model '{name}' not found in checkpoint.")
            results[f"model:{name}"] = False
            continue

        sd_cur = model.state_dict()
        sd_ckp = ckpt_models[name].state_dict()
        same = True
        for param in sd_cur:
            if param not in sd_ckp or not torch.equal(sd_cur[param], sd_ckp[param]):
                print(f"🔍 model '{name}' param '{param}' differs.")
                same = False
                break
        results[f"model:{name}"] = same

    # --- compare optimizers ---
    for name, optim in current_optims.items():
        if name not in ckpt_optims:
            print(f"❗ optimizer '{name}' not found in checkpoint.")
            results[f"optim:{name}"] = False
            continue

        sd_cur = optim.state_dict()
        sd_ckp = ckpt_optims[name].state_dict()
        same   = _recursive_compare(sd_cur, sd_ckp)
        if not same:
            print(f"🔍 optimizer '{name}' state differs.")
        results[f"optim:{name}"] = same

    return results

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
    parser.add_argument('--id',     type=int,   default=0)
    parser.add_argument('--wandb',   action='store_true', help='In case you want to log the things')
    parser.add_argument('--DataAugmentation', action='store_true', help='Use Data Augmentation')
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

    window  = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256, 'OPPORTUNITY':76}
    nsensor = {'PAMAP2' :3,   'MHEALTH' :2,   'REALDISP' :3,   'DSADS':3,   'OPPORTUNITY':2}
    nsignal = {'PAMAP2' :6,   'MHEALTH' :6,   'REALDISP' :6,   'DSADS':6,   'OPPORTUNITY':6}
    nclass  = {'PAMAP2' :12,  'MHEALTH' :12,  'REALDISP' :33,  'DSADS':19,  'OPPORTUNITY':5}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args

class Trainer():
    def __init__(self, Dataloaders, Criterion, Models, Optimizer, args):
        super(Trainer, self).__init__()
        self.MODELS        = {}
        self.CRITERIONS    = {}
        self.OPTIMIZERS    = {}
        self.DATALOADERS   = {}
        self.EARLYSTOPPERS = {}


        self.SAVE_PATH     = f'models/{args.dataset}/InterpersonContrastive/CNNLSTMOrdonezBaseline/SingleSensor/{args.experiment}/{args.seed}/{args.id}/{args.sensorPosition}/'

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
        self.EARLYSTOPPERS = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH)

        self.FrozenBranches = {a:False for a in range(self.nsensor)}
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_CNNLSTMSingleSensor_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}_ID_{self.id}_SensorPosition_{self.sensorPosition}",
                            log_dir=DATA_PATH+'TensorboardLogs/')


            layout = {}

            for i in range(self.nsensor):
                layout['sensor'] = {
                    # Classifier Head Loss: Train and Validation
                    "ClassifierHeadLossTrainVal": ["Multiline", [
                        f'Loss/Train/Classifier',
                        f'Loss/Val/Classifier'
                    ]],

                    # Accuracy: Train and Validation
                    "AccuracyTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier/Accuracy',
                        f'Metrics/Val/Classifier/Accuracy'
                    ]],

                    # F1 Score (Macro): Train and Validation
                    "F1ScoreMacroTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier/F1_Score_Macro',
                        f'Metrics/Val/Classifier/F1_Score_Macro'
                    ]],

                    # F1 Score (Weighted): Train and Validation
                    "F1ScoreWeightedTrainVal": ["Multiline", [
                        f'Metrics/Train/Classifier/F1_Score_Weighted',
                        f'Metrics/Val/Classifier/F1_Score_Weighted'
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
            key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0} for key in self.MODELS
        }
        target_list = {key: [] for key in self.MODELS}
        predictions_list = {key: [] for key in self.MODELS}

        SensorInformationDictionary = _get_sensors_indices(self.args.dataset)
        SensorInformationDictionaryKeysList = list(SensorInformationDictionary.keys())
        SensorIndices = SensorInformationDictionary[SensorInformationDictionaryKeysList[self.sensorPosition]]

        softmax = nn.Softmax(dim=1)
        for key, model in self.MODELS.items():
            self.MODELS[key] = model.train()

        encoder = self.MODELS[f"Encoder"]
        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):

            # ------------------------------------------------------------------------
            # Prepare data. In this case, it is suppose to be bs,window,nsensors
            # ------------------------------------------------------------------------
            sensor_samples = torch.unsqueeze(samples[:,SensorIndices,:], 1).float().to(self.device)
            sensor_labels = labels.long().to(self.device)

            if self.DataAugmentation == True:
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
            # Initializing optimizers to zero
            # ------------------------------------------------
            self.OPTIMIZERS[f"Encoder"].zero_grad()

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------

            # print(sensor_samples.shape)
            
            
            class_out = encoder(sensor_samples)
            if((sensor_samples.shape[0] == 1) and (len(class_out.shape))==1):
                class_out = torch.unsqueeze(class_out,0)

            # ------------------------------------------------
            # Calculating classification loss
            # ------------------------------------------------
            loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)


            running_loss[f"Encoder"] += loss_class.item()
            total_samples[f"Encoder"] += labels.size(0)

            # ----------------------------------------------------
            # 2E) Backprop and optimizer step for this mini-batch
            # ----------------------------------------------------
            loss_class.backward()

            self.OPTIMIZERS[f"Encoder"].step()

            # Collect targets and predictions for metrics.
            target_list[f"Encoder"].append(sensor_labels.detach().cpu().numpy())
            # Collect targets and predictions for metrics.
            predictions_list[f"Encoder"].append(
                torch.argmax(softmax(class_out), dim=1)
                .detach().cpu().numpy()
            )


        EncoderKey = f"Encoder"

        y_true = np.concatenate(target_list[EncoderKey])
        y_pred = np.concatenate(predictions_list[EncoderKey])
        labels_unique = np.unique(y_true)

        classification_performance[EncoderKey]['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance[EncoderKey]['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance[EncoderKey]['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
        )


        average_loss[EncoderKey] = running_loss[EncoderKey] / total_samples[EncoderKey]

        return classification_performance, average_loss


    def validation(self, e):
        for key, model in self.MODELS.items():
            self.MODELS[key] = model.eval()
        with torch.no_grad():
            # --------------------------------------------------------
            # 1) Freeze / unfreeze models as you currently do
            # --------------------------------------------------------
            average_loss = {key: 0.0 for key in self.MODELS.keys()}
            running_loss = {key: 0.0 for key in self.MODELS.keys()}
            total_samples = {key: 0 for key in self.MODELS.keys()}

            classification_performance = {
                key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
                for key in self.MODELS
            }
            target_list = {key: [] for key in self.MODELS}
            predictions_list = {key: [] for key in self.MODELS}

            softmax = nn.Softmax(dim=1)
            pattern = r'\d+'

            SensorInformationDictionary = _get_sensors_indices(self.args.dataset)
            SensorInformationDictionaryKeysList = list(SensorInformationDictionary.keys())
            SensorIndices = SensorInformationDictionary[SensorInformationDictionaryKeysList[self.sensorPosition]]
            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Validation']):

                # Move data to device
                sensor_samples = torch.unsqueeze(samples[:,SensorIndices,:], 1).float().to(self.device)
                sensor_labels = labels.long().to(self.device)

                self.OPTIMIZERS[f"Encoder"].zero_grad()


                # ------------------------------------------------
                # Forward pass
                # ------------------------------------------------
                encoder = self.MODELS[f"Encoder"]

                # (A) For classification: do NOT detach => gradient flows to general_encoder
                class_out = encoder(sensor_samples)
                if((sensor_samples.shape[0] == 1) and (len(class_out.shape))==1):
                    class_out = torch.unsqueeze(class_out,0)

                loss_class = self.CRITERIONS['CriterionClassifierHead'](class_out, sensor_labels)


                running_loss[f"Encoder"] += loss_class.item()
                total_samples[f"Encoder"] += labels.size(0)


                # Collect targets and predictions for metrics.
                target_list[f"Encoder"].append(labels.detach().cpu().numpy())
                # Collect targets and predictions for metrics.
                predictions_list[f"Encoder"].append(
                    torch.argmax(softmax(class_out), dim=1)
                    .detach().cpu().numpy()
                )


            ClassifierKey = f"Encoder"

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


            average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]

            return classification_performance, average_loss


    def Tester(self):
        for key, model in self.MODELS.items():
            self.MODELS[key] = model.eval()
        with torch.no_grad():
            # --------------------------------------------------------
            # 1) Freeze / unfreeze models as you currently do
            # --------------------------------------------------------
            average_loss = {key: 0.0 for key in self.MODELS.keys()}
            running_loss = {key: 0.0 for key in self.MODELS.keys()}
            total_samples = {key: 0 for key in self.MODELS.keys()}

            classification_performance = {
                key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
                for key in self.MODELS 
            }
            target_list = {key: [] for key in self.MODELS}
            predictions_list = {key: [] for key in self.MODELS}

            softmax = nn.Softmax(dim=1)
            pattern = r'\d+'
            SensorInformationDictionary = _get_sensors_indices(self.args.dataset)
            SensorInformationDictionaryKeysList = list(SensorInformationDictionary.keys())
            SensorIndices = SensorInformationDictionary[SensorInformationDictionaryKeysList[self.sensorPosition]]
            # --------------------------------------------------------
            # 2) Iterate over mini-batches from the DataLoader
            # --------------------------------------------------------
            for i, (samples, labels, person) in enumerate(self.DATALOADERS['Test']):

                # Move data to device
                sensor_samples = torch.unsqueeze(samples[:,SensorIndices,:], 1).float().to(self.device)
                sensor_labels = labels.long().to(self.device)

                # ------------------------------------------------
                # Forward pass
                # ------------------------------------------------
                encoder = self.MODELS[f"Encoder"]

                # (A) For classification: do NOT detach => gradient flows to general_encoder
                class_out = encoder(sensor_samples)
                if((sensor_samples.shape[0] == 1) and (len(class_out.shape))==1):
                    class_out = torch.unsqueeze(class_out,0)
                
                total_samples[f"Encoder"] += sensor_labels.size(0)
                # Collect targets and predictions for metrics.
                target_list[f"Encoder"].append(sensor_labels.detach().cpu().numpy())
                # Collect targets and predictions for metrics.
                predictions_list[f"Encoder"].append(
                    torch.argmax(softmax(class_out), dim=1)
                    .detach().cpu().numpy()
                )


            ClassifierKey = f"Encoder"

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


            average_loss[ClassifierKey] = running_loss[ClassifierKey] / total_samples[ClassifierKey]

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
    

    
    def save_hyperparameters(self, path):
        # Convert Namespace to dictionary
        args_dict = vars(self.args)
        print(f"We saved the hyperparameter in {path}")
        # Save to JSON
        with open(path + "hyperparameters.json", "w") as f:
            json.dump(args_dict, f, indent=4)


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
            log("Training Metrics", metric=classification_metrics)

            if self.args.wandb:
                # Log Training Losses
                self.logger.log_scalar(f'Loss/Train/Classifier', loss[f'Encoder'], e)
                

                # Log training metrics
                self.logger.log_scalar(f'Metrics/Train/Classifier/Accuracy',
                                classification_metrics[f"Encoder"]['Accuracy'], e)
                self.logger.log_scalar(f'Metrics/Train/Classifier/F1_Score_Macro',
                                classification_metrics[f"Encoder"]['F1_Score_Macro'], e)
                self.logger.log_scalar(f'Metrics/Train/Classifier/F1_Score_Weighted',
                                classification_metrics[f"Encoder"]['F1_Score_Weighted'], e)


            if e % 1 == 0:
                
                # Run validation every 5 epochs.
                val_classification_metrics, val_loss = self.validation(e)
                log("Validation Metrics", metric=val_classification_metrics)
                if self.args.wandb:
                    # Log Validation Losses
                    self.logger.log_scalar(f'Loss/Val/Classifier', val_loss[f'Encoder'], e)

                    # Log Validation Metrics
                    self.logger.log_scalar(f'Metrics/Val/Classifier/Accuracy',
                                    val_classification_metrics[f"Encoder"]['Accuracy'], e)
                    self.logger.log_scalar(f'Metrics/Val/Classifier/F1_Score_Macro',
                                    val_classification_metrics[f"Encoder"]['F1_Score_Macro'], e)
                    self.logger.log_scalar(f'Metrics/Val/Classifier/F1_Score_Weighted',
                                        val_classification_metrics[f"Encoder"]['F1_Score_Weighted'], e)

                # Example: if loss_val_dict is keyed by optimizer name (or a corresponding key), then update each scheduler:
                for key, scheduler in self.schedulers.items():
                    scheduler.step(val_loss[f'Encoder'])
                self.EARLYSTOPPERS(val_acc = val_classification_metrics[f"Encoder"]['F1_Score_Weighted'], MODELS = self.MODELS, OPTIMIZERS = self.OPTIMIZERS, PATH = self.SAVE_PATH, epoch = e, args = self.args)
            
            if self.EARLYSTOPPERS.early_stop:
                print("We reached the paitience")
                break

        ##------------------------------------------------------
        ## This is case we did not fullfill the condition for the early stopping
        ##------------------------------------------------------
            
        for keys in self.EARLYSTOPPERS.best_model_state.keys():
            print(f"We are saving the model")
            print(keys)
            self.MODELS[keys].load_state_dict(self.EARLYSTOPPERS.best_model_state[keys])
            self.OPTIMIZERS[keys].load_state_dict(self.EARLYSTOPPERS.best_optimizer_state[keys])


        ##------------------------------------------------------
        ## We save the things in the models folders
        ##------------------------------------------------------

        path_models = os.path.join(self.root,self.SAVE_PATH)
        os.makedirs(path_models, exist_ok=True)  # Ensure the directory exists


        log(f"Saving models in {path_models}")
        try:
            self.save_hyperparameters(path_models)    
        except Exception as e:
            print(f"Could not save hyperparameters, continuing anyway.\nError was: {e}")


        for model_name, model in self.MODELS.items():
            save_path = os.path.join(path_models, f"{model_name}.pt")
            log(f"Saving {model_name} to {save_path}")
            self.save_model(model, save_path, path_models)
    

        if self.wandb == True:
            self.logger.close()

        log("Training finished")







def print_results(classification_performance,args):
    # Retrieve classifier metrics from the dictionaries
    classifier_metrics = classification_performance.get(f"Encoder", {})

    # Prepare data for tabulation
    table_data = [
        ["F1 Score (Macro)", classifier_metrics.get("F1_Score_Macro", "N/A")],
        ["F1 Score (Weighted)", classifier_metrics.get("F1_Score_Weighted", "N/A")],
        ["Accuracy", classifier_metrics.get("Accuracy", "N/A")]
    ]

    # Print the table using a fancy grid format
    print(tabulate(table_data, headers=["Metric", "Value"], tablefmt="fancy_grid"))




if __name__ == '__main__':
    args            = args_parse()
    set_random_seed(args.seed)
    dataset_sensors = _get_sensors_indices(args.dataset)
    NSensors        = dataset_sensors['NSensors']
    MODELS          = {}
    CRITERION       = {'CriterionClassifierHead': nn.CrossEntropyLoss()}
    MODELS.update({f"Encoder":CNNLSTM2016(SILDE_WINDOW = args.window, no_of_class = args.nclass, no_of_sensor_channel = args.nsignal)})
    OPTIMIZER       = {name: Adam(model.parameters(), lr = args.lr,weight_decay=1e-5) for name, model in MODELS.items()}
    DATALOADERS     = get_dataset_h5(args)
 


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()
