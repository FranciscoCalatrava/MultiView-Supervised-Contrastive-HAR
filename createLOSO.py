import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from datetime import datetime
import argparse
from time import sleep
from tabulate import tabulate
import pandas as pd


# Environment variables integration
DATA_PATH = os.getenv('CONTRASTIVE_DATA_ROOT')
ROOT_PATH = os.getenv('CONTRASTIVE_ROOT')

if ROOT_PATH is not None:
    sys.path.append(ROOT_PATH)
else:
    print("Environment variable not found.")

# Import your modules after updating the path

import collections
import re
import wandb
from utils.logger import Logger
from utils.functions import get_dataloader, get_dataset_h5_self
import itertools
from pytorch_metric_learning.losses import NPairsLoss, SupConLoss, NTXentLoss, IntraPairVarianceLoss
from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt
from utils.functions import get_dataloader_LOSO_Evaluations, get_dataloader
import h5py


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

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


def _get_sensors_indices(dataset):
    datasets = {
        "DSADS": {
            "T": list(range(0, 6)),
            "RA": list(range(6, 12)),
            "LA": list(range(12, 18)),
            "RL": list(range(18, 24)),
            "LL": list(range(24, 30)),
            "NSensors": 5
        },
        "HAR70PLUS": {
            "back": list(range(0, 3)),
            "thigh": list(range(3, 6)),
            "NSensors": 2
        },
        "HARTH": {
            "back": list(range(0, 3)),
            "thigh": list(range(3, 6)),
        },
        "MHEALTH": {
            "left_ankle_sensor": list(range(0, 6)),
            "right_lower_arm_sensor": list(range(6, 12)),
            "NSensors": 2
        },
        "MOTIONSENSE": {
            "imu": list(range(0, 6)),
        },
        "OPPORTUNITY": {
            "BACK": list(range(0, 6)),
            "RUA": list(range(6, 12)),
            "RLA": list(range(12, 18)),
            "LUA": list(range(18, 24)),
            "LLA": list(range(24, 30))
        },
        "PAMAP2": {
            "BACK": list(range(0, 6)),
            "RUA": list(range(6, 12)),
            "RLA": list(range(12, 18)),
            "NSensors": 3
        },
        "REALDISP": {
            "1": list(range(0, 6)),
            "2": list(range(6, 12)),
            "3": list(range(12, 18)),
            "4": list(range(18, 24)),
            "5": list(range(24, 30)),
            "6": list(range(30, 36)),
            "7": list(range(36, 42)),
            "8": list(range(42, 48)),
            "9": list(range(48, 54)),
            "NSensors": 9
        },
         "OPPORTUNITY": {
                'T' : range(0,6),
                'A' : range(12,18),
                'a1': range(24,30),
                "NSensors": 3},
    }
    return datasets[dataset]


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

    # Manual initialization based on dataset.
    window  = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256, 'OPPORTUNITY':76}
    nsensor = {'PAMAP2' :3,   'MHEALTH' :2,   'REALDISP' :3,   'DSADS':3,   'OPPORTUNITY':2}
    nsignal = {'PAMAP2' :6,   'MHEALTH' :6,   'REALDISP' :6,   'DSADS':6,   'OPPORTUNITY':6}
    nclass  = {'PAMAP2' :12,  'MHEALTH' :12,  'REALDISP' :33,  'DSADS':19,  'OPPORTUNITY':5}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args


# -----------------------------------------------------------------------------
# Main Evaluation Loop with LOSO for PAMAP2 and 3 Approaches
# -----------------------------------------------------------------------------

if __name__ == '__main__':

    args = args_parse()
    DATALOADERS = {}


    PARTICIPANTS = {'REALDISP': range(1,18),
                    'PAMAP2': range(1,9),
                    'MHEALTH':range(1,11),
                    'DSADS':range(1,9),
                    'OPPORTUNITY': range(1,5)
                    }
    
    for participant in PARTICIPANTS[args.dataset]:
        args.experiment = participant
        dat = get_dataloader(args)
        DATALOADERS.update({participant:dat['Test']})
    
    # Path where the HDF5 file will be saved
    save_path = DATA_PATH + f'datasets/{args.dataset}/normal/Test/'
    hdf5_filename = 'LOSOTestSelf.h5'

    # Ensure the directory exists
    os.makedirs(save_path, exist_ok=True)

    # Full path to the file
    full_path = os.path.join(save_path, hdf5_filename)

    # Save to HDF5
    with h5py.File(full_path, 'w') as hdf:
        for participant, data_loader in DATALOADERS.items():
            # Assuming data_loader can be converted directly, adjust as necessary for your dataloader structure
            group = hdf.create_group(str(participant))
            # Here you'd need to save the actual data. This is a placeholder and will need adjustment based on data structure.
            for idx, (data, labels, person) in enumerate(data_loader):
                group.create_dataset(f'data_{idx}', data=data.numpy())
                group.create_dataset(f'labels_{idx}', data=labels.numpy())