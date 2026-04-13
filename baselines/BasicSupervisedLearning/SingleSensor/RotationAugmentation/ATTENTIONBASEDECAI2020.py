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




import random
import re
import argparse
import wandb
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
from utils.functions import get_dataloader,get_dataset_h5
from utils.functions import EarlyStopping1 as EarlyStopping


CUDA_LAUNCH_BLOCKING=1

torch.autograd.set_detect_anomaly(True)


from unittest.mock import inplace

import torch
import torch.nn as nn
import torch.nn.functional as F
from select import epoll


class SensorAttention(nn.Module):
    def __init__(self, input_shape, n_filters, kernel_size, dilation_rate):
        '''
        :param input_shape: In our case, the input shape should be (window_size, signals)
        :param n_filters: Number of filters for the convolutional layer (128)
        :param kernel_size: Kernel for the first convolutional layer (3)
        :param dilation_rate: Dilation for the first convolutional layer (2)
        '''
        super(SensorAttention,self).__init__()
        self.input_shape = input_shape
        self.layer_norm = nn.LayerNorm((self.input_shape[-1])) ##THe layer normalization is applied over the signals
        self.conv1 = nn.Conv2d(1, n_filters, kernel_size, dilation=dilation_rate, padding='same')
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(n_filters, 1, kernel_size, padding='same')
        self.softmax = nn.Softmax(dim=3) ## The softmax is applied over the signals

    def forward(self, x):
        x = self.layer_norm(x)
        # print(x)
        # print(x.shape)
        x1 = torch.unsqueeze(x, 1) ## At this point, the input should be 1 channel x D sensors x Ws size
        # print(x1.shape)
        x1 = self.relu1(self.conv1(x1))
        x1 = self.conv2(x1)
        # print(x1.shape)
        x1 = self.softmax(x1)
        x1 = torch.squeeze(x1)
        # print(x1.shape)
        return torch.mul(x,x1)

class PositionalEncoding(nn.Module):
    def __init__(self, position, d_model):
        super(PositionalEncoding, self).__init__()
        self.pos_encoding = self.positional_encoding(position, d_model)

    def get_angles(self, position, i, d_model):
        angles = 1 / torch.pow(10000, (2 * (i // 2)) / d_model)
        return position * angles

    def positional_encoding(self, position, d_model):
        position = torch.arange(position, dtype=torch.float32).unsqueeze(1)
        i = torch.arange(d_model, dtype=torch.float32).unsqueeze(0)
        angle_rads = self.get_angles(position, i, d_model)

        # apply sin to even indices; cos to odd indices
        sines = torch.sin(angle_rads[:, 0::2])
        cosines = torch.cos(angle_rads[:, 1::2])

        pos_encoding = torch.zeros_like(angle_rads)
        pos_encoding[:, 0::2] = sines
        pos_encoding[:, 1::2] = cosines

        return pos_encoding.unsqueeze(0)

    def forward(self, x):
      # print(f"This is the pos encoding shape {self.pos_encoding.shape}")
      # print(x.shape)
      return x + torch.transpose(self.pos_encoding,2,1).to(x.device)

class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model):
        super(MultiHeadAttention,self).__init__()
        self.n_head = n_head
        self.d_model = d_model


        # print(f"The division is {self.d_model%self.n_head}")

        ##This is just for testing that the depth dimension will be the same for all the heads
        assert self.d_model % self.n_head == 0

        self.depth = (self.d_model // self.n_head)

        self.Wq = nn.Linear(self.d_model, self.d_model)
        self.Wv = nn.Linear(self.d_model, self.d_model)
        self.Wk = nn.Linear(self.d_model, self.d_model)

        self.final_dense = nn.Linear(self.d_model, self.d_model)

    def split_heads(self, input, batch_size):
        output = input.reshape(batch_size, -1, self.n_head, self.depth).transpose(2,1)
        return output

    def scaled_dot_product_attention(self,q,k,v,mask):
        x = torch.matmul(q, torch.permute(k,[0,1,3,2]))
        scaled_attention_logits = x/(torch.sqrt(torch.tensor(k.size(1))))

        if mask is not None:
            scaled_attention_logits += mask*1e-9
        attention_weights = nn.Softmax(dim = -1)(scaled_attention_logits)
        output = torch.matmul(attention_weights, v)
        return output, attention_weights


    def forward(self, q, k, v, mask):
        '''
        :param q: This will be the input for each linear transformation. Even though the variable name is different, it is the same input
        :param k: This will be the input for each linear transformation. Even though the variable name is different, it is the same input
        :param v: This will be the input for each linear transformation. Even though the variable name is different, it is the same input
        :param mask:
        :return:
        '''


        batch_size = q.size(0)

        q = self.Wq(q)
        k = self.Wk(k)
        v = self.Wv(v)

        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)

        scaled_attention, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)

        scaled_attention = torch.permute(scaled_attention,[0,2,1,3])
        concat_attention = torch.reshape(scaled_attention, (batch_size, -1, self.d_model))

        output = self.final_dense(concat_attention)

        return output, attention_weights
from collections import OrderedDict


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super(EncoderLayer, self).__init__()

        self.mha = MultiHeadAttention(num_heads,d_model)
        self.ffn = self.point_wise_feed_forward_network(d_model, dff)


        self.layernorm1 = nn.LayerNorm(d_model,eps=1e-6)
        self.layernorm2 = nn.LayerNorm(d_model,eps = 1e-6)

        self.dropout1 = nn.Dropout(rate)
        self.dropout2 = nn.Dropout(rate)



    def point_wise_feed_forward_network(self, d_model, dff):
        return nn.Sequential(OrderedDict([
            ('linear1',nn.Linear(d_model, dff)),  # (batch_size, seq_len, dff)
            ('relu1',nn.ReLU()),
            ('linear2',nn.Linear(dff, d_model))  # (batch_size, seq_len, d_model)
        ]))

    def forward(self, x, mask = None):
        attn_output, _ = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output)

        out1 = self.layernorm1(x + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        out2 = self.layernorm2(out1 + ffn_output)

        return out2



class AttentionWithContext(nn.Module):
    def __init__(self, feature_dim, bias=True, return_attention=False):
        super(AttentionWithContext, self).__init__()
        self.feature_dim = feature_dim
        self.return_attention = return_attention
        self.bias = bias

        self.W = nn.Parameter(torch.Tensor(feature_dim, feature_dim))
        self.u = nn.Parameter(torch.Tensor(feature_dim))

        if bias:
            self.b = nn.Parameter(torch.zeros(feature_dim))

        # Uniform initialization for 2D weight matrix
        nn.init.xavier_uniform_(self.W)
        # Normal or uniform initialization for 1D context vector
        nn.init.normal_(self.u, std=0.01)
        if bias:
            nn.init.zeros_(self.b)

    def forward(self, x):
        # x shape: (batch_size, seq_len, features)
        u = torch.tanh(torch.matmul(x, self.W) + self.b) if self.bias else torch.tanh(torch.matmul(x, self.W))
        a = torch.matmul(u, self.u)  # (batch_size, seq_len)

        a = F.softmax(a, dim=1)  # (batch_size, seq_len)
        weighted_input = x * a.unsqueeze(-1)  # (batch_size, seq_len, features)
        output = weighted_input.sum(1)  # (batch_size, features)

        if self.return_attention:
            return output, a
        return output

class Attention_Based_Model(nn.Module):
    def __init__(self, sensor_attention_args, n_timesteps, n_features, n_outputs, _dff=512, d_model=128, nh=4, dropout_rate=0.2, use_pe=True):
        '''

        :param n_timesteps:
        :param n_features:
        :param n_outputs:
        :param _dff:
        :param d_model:
        :param nh:
        :param dropout_rate:
        :param use_pe:
        '''
        super(Attention_Based_Model,self).__init__()

        self.input_shape = sensor_attention_args['input_shape']
        self.use_pe = use_pe
        self.d_model = d_model

        self.sens_attention = SensorAttention(sensor_attention_args['input_shape'], sensor_attention_args['n_filters'], sensor_attention_args['kernel_size'], sensor_attention_args['dilation_rate'])
        self.conv1 = nn.Conv1d(self.input_shape[0],d_model, kernel_size=1, padding='same')
        self.relu1 = nn.ReLU(inplace = False)
        self.use_pe = use_pe
        self.pos_encoder = PositionalEncoding(self.input_shape[1], d_model)
        self.dropout = nn.Dropout(dropout_rate)
        self.encoder_layer1 = EncoderLayer(d_model=d_model, num_heads=nh, dff=_dff, rate=dropout_rate)
        self.encoder_layer2 = EncoderLayer(d_model=d_model, num_heads=nh, dff=_dff, rate=dropout_rate)
        self.attention = AttentionWithContext(feature_dim=d_model)
        self.fc1 = nn.Linear(d_model, n_outputs * 4)
        self.relu2 = nn.ReLU(inplace=False)
        self.fc_dropout = nn.Dropout(0.2)
        self.output_layer = nn.Linear(n_outputs * 4, n_outputs)

    def forward(self, inputs):
        x = torch.squeeze(torch.transpose(inputs, 3,2))
        if len(x.size()) == 2:
            x = x.unsqueeze(0)
        # print(x.shape)
        x = self.sens_attention(x)
        # print(x.shape)
        x = self.relu1(self.conv1(x))
        # print(x.shape)
        if self.use_pe:
            x = x* torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
            # print(x.shape)
            x = self.pos_encoder(x)
            x = self.dropout(x)
        # print(x.shape)
        x = torch.transpose(x,2,1)

        x = self.encoder_layer1(x)
        x = self.encoder_layer2(x)

        x = self.attention(x)

        x = self.relu2(self.fc1(x))
        x = self.fc_dropout(x)

        predictions = self.output_layer(x)
        return predictions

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

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'DSADS':256}
    nsensor = {'PAMAP2' :3, 'MHEALTH' :2, 'REALDISP' :5, 'DSADS':5}
    nsignal = {'PAMAP2' :6, 'MHEALTH' :6, 'REALDISP' :6, 'DSADS': 6}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33, 'DSADS': 19}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args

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
            self.EARLYSTOPPERS[key] = EarlyStopping(patience = 25, delta= 0.001, path = DATA_PATH)

        self.FrozenBranches = {a:False for a in range(self.nsensor)}
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_SingleSensorAttentionBased_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}_ID_{self.id}_SensorPosition_{self.sensorPosition}",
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

        softmax = nn.Softmax(dim=1)
        for key, model in self.MODELS.items():
            self.MODELS[key] = model.train()
        SensorInformationDictionary = _get_sensors_indices(self.args.dataset)
        SensorInformationDictionaryKeysList = list(SensorInformationDictionary.keys())
        SensorIndices = SensorInformationDictionary[SensorInformationDictionaryKeysList[self.sensorPosition]]
        print(SensorIndices)
        # --------------------------------------------------------
        # 2) Iterate over mini-batches from the DataLoader
        # --------------------------------------------------------
        for i, (samples, labels, person) in enumerate(self.DATALOADERS['Train']):

            # ------------------------------------------------------------------------
            # Prepare data. In this case, it is suppose to be bs,window,nsensors
            # ------------------------------------------------------------------------
            sensor_samples = torch.unsqueeze(torch.unsqueeze(samples[:,SensorIndices,:], 1),1).float()
            sensor_labels = labels.long()

            if self.DataAugmentation == True:
                seed1 = random.randrange(2**32 - 1)
                rot_transform = TriaxialRotationBatch(seed=seed1, verbose=False)
                rotated_samples_1 = torch.Tensor(rot_transform(sensor_samples))
                # print(rotated_samples_1.shape)
                sensor_samples = torch.cat((sensor_samples, rotated_samples_1),dim = 0)
                sensor_labels = torch.cat((sensor_labels, sensor_labels), dim = 0)
            sensor_samples = torch.unsqueeze(torch.squeeze(sensor_samples),1).float().to(self.args.device)
            sensor_labels = sensor_labels.long().to(self.args.device)

            # ------------------------------------------------
            # Initializing optimizers to zero
            # ------------------------------------------------
            self.OPTIMIZERS[f"Encoder"].zero_grad()

            # ------------------------------------------------
            # Forward pass
            # ------------------------------------------------
            encoder = self.MODELS[f"Encoder"]
            class_out = encoder(sensor_samples)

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

                if(sensor_samples.shape[0] == 1):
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
                total_samples[f"Encoder"] += labels.size(0)
                # print(sensor_labels.detach().cpu().numpy().shape)
                # print(torch.argmax(softmax(class_out), dim=1).detach().cpu().numpy().shape)


                # Collect targets and predictions for metrics.
                target_list[f"Encoder"].append(sensor_labels.detach().cpu().numpy())
                # Collect targets and predictions for metrics.
                predictions_list[f"Encoder"].append(torch.argmax(softmax(class_out), dim=1).detach().cpu().numpy())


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

            # Log Training Losses
            if self.args.wandb:
                self.logger.log_scalar(f'Loss/Train/Classifier', loss[f'Encoder'], e)
            

            if self.args.wandb:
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
                    PATH = f'models/{args.dataset}/InterpersonContrastive/ATTENTIONECAI2020/SingleSensor/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
                    scheduler.step(val_loss[f'Encoder'])
                    self.EARLYSTOPPERS[key](val_classification_metrics[f"Encoder"]['F1_Score_Weighted'], self.MODELS[key],key,PATH,self.args)
                    
                    if self.EARLYSTOPPERS[key].counter == self.EARLYSTOPPERS[key].patience:
                        self.MODELS[key] = self.EARLYSTOPPERS[key].best_model
                        BreakTrainingLoop = True
            if BreakTrainingLoop == True:
                print("We reached the paitience")
                break
        

        ##------------------------------------------------------
        ## This is case we did not fullfill the condition for the early stopping
        ##------------------------------------------------------
            
        for keys in self.EARLYSTOPPERS.keys():
            print(f"We are saving the model")
            self.MODELS[keys] = self.EARLYSTOPPERS[key].best_model
            
        ##------------------------------------------------------
        ## We save the things in the models folders
        ##------------------------------------------------------

        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/ATTENTIONECAI2020/SingleSensor/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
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
    args = args_parse()
    dataset_sensors = _get_sensors_indices(args.dataset)
    NSensors = dataset_sensors['NSensors']
    MODELS = {}
    
    MODELS.update({f"Encoder":Attention_Based_Model({'input_shape': (args.window,args.nsignal),
                                 'n_filters': 128,
                                 'kernel_size': 3,
                                 'dilation_rate':2},args.window, args.nsensor*args.nsignal, args.nclass)})
 


    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
    }

    OPTIMIZER = {name: Adam(model.parameters(), lr = args.lr,weight_decay=1e-5) for name, model in MODELS.items()}

    DATALOADERS = get_dataset_h5(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()