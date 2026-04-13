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

# ╔═════════════════════════════════╗
# ║ Other Packages initialization   ║
# ╚═════════════════════════════════╝

import torch
import numpy as np
import datetime
import h5py
import torch
from torch.utils.data import TensorDataset, DataLoader
import random
import yaml
import importlib
import pkgutil
import torch
import copy

# ╔═════════════════════════════════╗
# ║ Functions                       ║
# ╚═════════════════════════════════╝

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np

class SelfAttention_interaction(nn.Module):
    """

    """
    def __init__(self, sensor_channel, n_channels):
        super(SelfAttention_interaction, self).__init__()

        self.query         = nn.Linear(n_channels, n_channels, bias=False)
        self.key           = nn.Linear(n_channels, n_channels, bias=False)
        self.value         = nn.Linear(n_channels, n_channels, bias=False)
        self.gamma         = nn.Parameter(torch.tensor([0.]))


        #self.fc1            = nn.Linear(n_channels, n_channels, bias=False)
        #self.fc_activation = nn.ReLU() 
        #self.fc2            = nn.Linear(n_channels, n_channels, bias=False)
        #self.beta         = nn.Parameter(torch.tensor([0.]))
    def forward(self, x):

        # 输入尺寸是 batch  sensor_channel feature_dim
        #print(x.shape)

        f, g, h = self.query(x), self.key(x), self.value(x)
        
        beta = F.softmax(torch.bmm(f, g.permute(0, 2, 1).contiguous()), dim=1)

        o = self.gamma * torch.bmm(h.permute(0, 2, 1).contiguous(), beta) + x.permute(0, 2, 1).contiguous()
        o = o.permute(0, 2, 1).contiguous()


        #o = self.beta  * self.fc2(self.fc_activation(self.fc1(o)))  +  o
        # 输出是 batch  sensor_channel feature_dim 1 
        return o



class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 4, dim_head = 16, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer_interaction(nn.Module):
    def __init__(self, sensor_channel, dim, depth=1, heads=4, dim_head=16, mlp_dim=16, dropout = 0.):
        super(Transformer_interaction,self).__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout = dropout))
            ]))

    def forward(self, x):


        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return x

class Identity(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super(Identity, self).__init__()

    def forward(self, x):
        return x

class seperate_FC_interaction(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super(seperate_FC_interaction, self).__init__()
        self.fc_filter = nn.Linear(filter_num ,filter_num)
        self.fc_channel  = nn.Linear(sensor_channel ,sensor_channel)
    def forward(self,x):
        # input b C F 
        #x = x.permute(0,1,3,2)
        x = self.fc_channel(x.permute(0,2,1)).permute(0,2,1)#.squeeze(3)
        x = self.fc_filter(x)#.permute(0,2,1)
        return x

crosschannel_interaction = {"attn":SelfAttention_interaction,
                            "transformer": Transformer_interaction,
                            "identity": Identity,
                            "FCinter" : seperate_FC_interaction}

class FilterWeighted_Aggregation(nn.Module):
    """

    """
    def __init__(self, sensor_channel, n_channels):
        super(FilterWeighted_Aggregation, self).__init__()
        self.value_projection = nn.Linear(n_channels, n_channels)
        self.value_activation = nn.ReLU() 
        
        self.weight_projection = nn.Linear(n_channels, n_channels)
        self.weighs_activation = nn.Tanh() 
        self.softmatx = nn.Softmax(dim=1)        
        #self.fc            = nn.Linear(n_channels, n_channels)
        #self.fc_activation = nn.ReLU() 
        
    def forward(self, x):
        
        # 输入是 batch  sensor_channel feature_dim


        weights = self.weighs_activation(self.weight_projection(x))
        weights = self.softmatx(weights)
        
        values  = self.value_activation(self.value_projection(x))

        values  = torch.mul(values, weights)
        o       = torch.sum(values,dim=1)


        #o       = self.fc_activation(self.fc(o))
        # 返回是 batch feature_dim
        return o

class NaiveWeighted_Aggregation(nn.Module):
    """
    Temporal attention module
    """
    def __init__(self, sensor_channel, hidden_dim):
        super(NaiveWeighted_Aggregation, self).__init__()
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = torch.nn.Softmax(dim=1)

    def forward(self, x):

        # 输入是 batch  sensor_channel feature_dim
        #   B C F

        out = self.fc(x).squeeze(2)

        weights_att = self.sm(out).unsqueeze(2)
        context = torch.sum(weights_att * x, 1)
        return context




class Weighted_Aggregation(nn.Module):
    """
    Temporal attention module
    """
    def __init__(self, sensor_channel, hidden_dim):
        super(Weighted_Aggregation, self).__init__()
        self.weight_projection = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh() 
        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = torch.nn.Softmax(dim=1)

    def forward(self, x):

        # 输入是 batch  sensor_channel feature_dim
        #   B C F
        x = self.weighs_activation(self.weight_projection(x))
        out = self.fc(x).squeeze(2)

        weights_att = self.sm(out).unsqueeze(2)
        context = torch.sum(weights_att * x, 1)
        return context




class FC(nn.Module):

    def __init__(self, channel_in, channel_out):
        super(FC, self).__init__()
        self.fc = nn.Linear(channel_in ,channel_out)

    def forward(self, x):
        x = self.fc(x)
        return(x)

class seperate_FC_channel_first(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super(seperate_FC_channel_first, self).__init__()
        self.fc_channel = nn.Linear(sensor_channel ,1)
        self.fc_filter  = nn.Linear(filter_num ,filter_num)
    def forward(self,x):
        # input b L C F 
        x = x.permute(0,1,3,2)
        x = self.fc_channel(x).squeeze(3)
        x = self.fc_filter(x)
        return x

class seperate_FC_filter_first(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super(seperate_FC_filter_first, self).__init__()
        self.fc_filter = nn.Linear(filter_num ,1)
        self.fc_channel  = nn.Linear(sensor_channel ,filter_num)
        self.activation = nn.ReLU() 
    def forward(self,x):
        # input b L C F 
        #x = x.permute(0,1,3,2)
        x = self.fc_filter(x).squeeze(3)
        x = self.fc_channel(x)
        x = self.activation(x)
        return x


class seperate_FC_filter_first_v2(nn.Module):
    def __init__(self, sensor_channel, filter_num):
        super(seperate_FC_filter_first_v2, self).__init__()
        #self.fc_filter_1 = nn.Linear(filter_num ,int(filter_num/2))
        #self.fc_channel_1  = nn.Linear(sensor_channel ,max(5, int(sensor_channel/2)))
        #self.activation = nn.ReLU() 

        #self.fc_filter_2 = nn.Linear(int(filter_num/2),1)
        #self.fc_channel_2  = nn.Linear(max(5, int(sensor_channel/2)) ,filter_num)

        self.fc_filter_1 = nn.Linear(filter_num ,filter_num)
        self.fc_channel_1  = nn.Linear(sensor_channel ,sensor_channel)
        self.activation = nn.ReLU() 

        self.fc_filter_2 = nn.Linear(filter_num,1)
        self.fc_channel_2  = nn.Linear(sensor_channel ,filter_num)


    def forward(self,x):
        # input b L C F 
        #x = x.permute(0,1,3,2)

        x = self.activation(self.fc_filter_1(x))#.squeeze(3)
        x = x.permute(0,1,3,2)
        x = self.activation(self.fc_channel_1(x))
        x = x.permute(0,1,3,2)

        x = self.fc_filter_2(x).squeeze(3)
        x = self.activation(self.fc_channel_2(x))
        return x


class FC_Weighted_Aggregation(nn.Module):
    """
    Temporal attention module
    """
    def __init__(self, sensor_channel, hidden_dim):
        super(FC_Weighted_Aggregation, self).__init__()
		
        self.fc_filter_1 = nn.Linear(hidden_dim ,hidden_dim)
        self.fc_channel_1  = nn.Linear(sensor_channel ,sensor_channel)
        self.activation = nn.ReLU() 


        self.fc = nn.Linear(hidden_dim, 1)
        self.sm = torch.nn.Softmax(dim=1)

    def forward(self, x):

        # 输入是 batch  sensor_channel feature_dim
        #   B C F
        x   = self.activation(self.fc_filter_1(x)).permute(0,2,1)
        x   = self.activation(self.fc_channel_1(x)).permute(0,2,1)

        out = self.fc(x).squeeze(2)

        weights_att = self.sm(out).unsqueeze(2)
        context = torch.sum(weights_att * x, 1)
        return context


crosschannel_aggregation = {"filter": FilterWeighted_Aggregation,
                            "naive" : NaiveWeighted_Aggregation,
                            "FCnaive":FC_Weighted_Aggregation,
                            "naive2": Weighted_Aggregation,
                            "FC" : FC,
                            "SFCF" : seperate_FC_filter_first,
                            "SFCF2": seperate_FC_filter_first_v2,
                            "SFCC" : seperate_FC_channel_first}



class temporal_GRU(nn.Module):
    """

    """
    def __init__(self, sensor_channel, filter_num):
        super(temporal_GRU, self).__init__()
        self.rnn = nn.GRU(
            filter_num,
            filter_num,
            1,
            bidirectional=False,
            batch_first = True
        )
    def forward(self, x):
        # Batch length Filter
        outputs, h = self.rnn(x)
        return outputs


class temporal_LSTM(nn.Module):
    """

    """
    def __init__(self, sensor_channel, filter_num):
        super(temporal_LSTM, self).__init__()
        self.lstm = nn.LSTM(filter_num, 
                            filter_num, 
                            batch_first =True)
    def forward(self, x):
        # Batch length Filter
        outputs, h = self.lstm(x)
        return outputs

class temporal_conv_1d(nn.Module):
    def __init__(self, sensor_channel, filter_num, nb_layers=2):
        super(temporal_conv_1d, self).__init__()
        filter_num_list=[filter_num]
        filter_num_step=int(filter_num/nb_layers)
        for i in range(nb_layers-1):
            #filter_num_list.append((1+i)*filter_num_step)
            filter_num_list.append(filter_num)
        #filter_num_list.append(1)
        filter_num_list.append(filter_num)
        layers_conv = []
        for i in range(nb_layers):
            in_channel  = filter_num_list[i]
            out_channel = filter_num_list[i+1]
            layers_conv.append(nn.Sequential(
                nn.Conv1d(in_channel, out_channel, 5, padding="same",padding_mode="replicate"),
                nn.ReLU(inplace=True)))
        self.layers_conv = nn.ModuleList(layers_conv)

    def forward(self,x):
        x = x.permute(0,2,1)
        for layer in self.layers_conv:
            x = layer(x)
        x = x.permute(0,2,1)
        return x

temporal_interaction = {"gru": temporal_GRU,
                        "lstm": temporal_LSTM,
                        "attn"   :SelfAttention_interaction,
                        "transformer": Transformer_interaction,
                        "identity" : Identity,
                        "conv"      : temporal_conv_1d}

class Temporal_Weighted_Aggregation(nn.Module):
    """
    Temporal attention module
    """
    def __init__(self, sensor_channel, hidden_dim):
        super(Temporal_Weighted_Aggregation, self).__init__()

        self.fc_1 = nn.Linear(hidden_dim, hidden_dim)
        self.weighs_activation = nn.Tanh() 
        self.fc_2 = nn.Linear(hidden_dim, 1, bias=False)
        self.sm = torch.nn.Softmax(dim=1)
        self.gamma         = nn.Parameter(torch.tensor([0.]))

    def forward(self, x):

        # 输入是 batch  sensor_channel feature_dim
        #   B C F

        out = self.weighs_activation(self.fc_1(x))

        out = self.fc_2(out).squeeze(2)

        weights_att = self.sm(out).unsqueeze(2)

        context = torch.sum(weights_att * x, 1)
        context = x[:, -1, :] + self.gamma * context
        return context

temmporal_aggregation = {"filter": FilterWeighted_Aggregation,
                         "naive" : NaiveWeighted_Aggregation,
                         "tnaive" : Temporal_Weighted_Aggregation,
                         "FC" : FC,
                         "identiry":Identity}






class TinyHAR_Model(nn.Module):
    def __init__(
        self,
        input_shape ,
        number_class , 

        filter_num,
        nb_conv_layers                 = 4,        
        filter_size                    = 5,
        
        cross_channel_interaction_type = "attn",    # attn  transformer  identity
        cross_channel_aggregation_type = "filter",  # filter  naive  FC
        temporal_info_interaction_type = "gru",     # gru  lstm  attn  transformer  identity
        temporal_info_aggregation_type = "FC",      # naive  filter  FC 

        dropout = 0.1,

        activation = "ReLU",

    ):
        super(TinyHAR_Model, self).__init__()
        
        
        self.cross_channel_interaction_type = cross_channel_interaction_type
        self.cross_channel_aggregation_type = cross_channel_aggregation_type
        self.temporal_info_interaction_type = temporal_info_interaction_type
        self.temporal_info_aggregation_type = temporal_info_aggregation_type
        
        
        """
        PART 1 , ============= Channel wise Feature Extraction =============================        
        输入的格式为  Batch, filter_num, length, Sensor_channel        
        输出格式为为  Batch, filter_num, downsampling_length, Sensor_channel
        """
        filter_num_list=[1]
        filter_num_step=int(filter_num/nb_conv_layers)
        for i in range(nb_conv_layers-1):
            #filter_num_list.append((1+i)*filter_num_step)
            filter_num_list.append(filter_num)
        filter_num_list.append(filter_num)

        layers_conv = []
        for i in range(nb_conv_layers):
            in_channel  = filter_num_list[i]
            out_channel = filter_num_list[i+1]
            if i%2 == 1:
                layers_conv.append(nn.Sequential(
                    nn.Conv2d(in_channel, out_channel, (filter_size, 1),(2,1)),
                    nn.ReLU(inplace=True),#))#,
                    nn.BatchNorm2d(out_channel)))
            else:
                layers_conv.append(nn.Sequential(
                    nn.Conv2d(in_channel, out_channel, (filter_size, 1),(1,1)),
                    nn.ReLU(inplace=True),#))#,
                    nn.BatchNorm2d(out_channel)))
        self.layers_conv = nn.ModuleList(layers_conv)
        # 这是给最后时间维度 vectorize的时候用的
        downsampling_length = self.get_the_shape(input_shape)        
        

        """
        PART2 , ================ Cross Channel interaction  =================================
        这里可供选择的  attn   transformer  itentity
        输出格式为  Batch, filter_num, downsampling_length, Sensor_channel
        
        """

        self.channel_interaction = crosschannel_interaction[cross_channel_interaction_type](input_shape[3], filter_num)
        # 这里还是 B F C L  需要permute++++++++++++++

        

        """
        PART3 , =============== Cross Channel Fusion  ====================================
        这里可供选择的  filter   naive  FC

        输出格式为  Batch, downsampling_length, filter_num
        """
        if cross_channel_aggregation_type == "FC":
            # 这里需要reshape为 B L C*F++++++++++++++
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3]*filter_num,2*filter_num)
        elif cross_channel_aggregation_type in ["SFCC", "SFCF"]:
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3],           2*filter_num)
        else:
            # 这里需要沿着时间轴走
            self.channel_fusion = crosschannel_aggregation[cross_channel_aggregation_type](input_shape[3],           2*filter_num)
            # --> B F L
            # 需要reshape++++++++++++++++++++++++++++++

            
        # BLF
        self.activation = nn.ReLU() 


        """
        PART4  , ============= Temporal information Extraction =========================
        这里可供选择的  gru lstm attn transformer   identity

        输出格式为  Batch, downsampling_length, filter_num
        """
        
        # ++++++++++++ 这里需要讨论
        self.temporal_interaction = temporal_interaction[temporal_info_interaction_type](input_shape[3],           2*filter_num)
        
        
        """
        PART 5 , =================== Temporal information Aggregation ================


        输出格式为  Batch, downsampling_length, filter_num
        """        

        self.dropout = nn.Dropout(dropout)
        
        if temporal_info_aggregation_type == "FC":
            self.flatten = nn.Flatten()
            self.temporal_fusion = temmporal_aggregation[temporal_info_aggregation_type](downsampling_length*2*filter_num,2*filter_num)
        else:
            self.temporal_fusion = temmporal_aggregation[temporal_info_aggregation_type](input_shape[3],           2*filter_num)
            
        #--> B F

        # PART 6 , ==================== Prediction ==============================
        self.prediction = nn.Linear(2*filter_num ,number_class)

    def get_the_shape(self, input_shape):
        x = torch.rand(input_shape)

        for layer in self.layers_conv:
            x = layer(x)    

        return x.shape[2]
        


    def forward(self, x):
        x = torch.transpose(x,2,3)
        # B F L C   
        for layer in self.layers_conv:
            x = layer(x)

        x = x.permute(0,3,2,1) 
        # ------->  B x C x L* x F*       



        """ =============== cross channel interaction ==============="""
        x = torch.cat(
            [self.channel_interaction(x[:, :, t, :]).unsqueeze(3) for t in range(x.shape[2])],
            dim=-1,
        )
        # ------->  B x C x F* x L* 
        
        x = self.dropout(x)

        """=============== cross channel fusion ==============="""
        
        if self.cross_channel_aggregation_type == "FC":

            x = x.permute(0, 3, 1, 2)
            x = x.reshape(x.shape[0], x.shape[1], -1)
            x = self.activation(self.channel_fusion(x))
        elif self.cross_channel_aggregation_type in ["SFCC","SFCF","SFCF2"]:
            x = x.permute(0,3,1,2)
            x = self.activation(self.channel_fusion(x)) 
        else:
            x = torch.cat(
                [self.channel_fusion(x[:, :, :, t]).unsqueeze(2) for t in range(x.shape[3])],
                dim=-1,
            )
            x = x.permute(0,2,1)
            x = self.activation(x)
        # ------->  B x L* x F*
            
            
        """cross temporal interaction """
        x = self.temporal_interaction(x)


        
        """cross temporal fusion """
        if self.temporal_info_aggregation_type == "FC":
            x = self.flatten(x)
            x = self.activation(self.temporal_fusion(x)) # B L C
        else:
            x = self.temporal_fusion(x)
        
        

        y = self.prediction(x)
        return y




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
from utils.functions import get_dataloader, get_dataset_h5
from utils.functions import EarlyStopping1 as EarlyStopping

CUDA_LAUNCH_BLOCKING=1

torch.autograd.set_detect_anomaly(True)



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
            self.EARLYSTOPPERS[key] = EarlyStopping(patience = 15, delta= 0.001, path = DATA_PATH)

        self.FrozenBranches = {a:False for a in range(self.nsensor)}
        
        self.SensorIndex = _get_sensors_indices(self.dataset)
        self.args = args
        if self.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterpersonVariabilityContrastive",
                            experiment_name=f"{datetime_stamp}_TinyHARBaselineSingleSensor_Dataset_{self.dataset}_Experiment_{self.experiment}_Model_{self.model_name}_Seed_{self.seed}_ID_{self.id}_sensorposition_{self.sensorPosition}",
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
        encoder = self.MODELS[f"Encoder"]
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
            encoder = self.MODELS[f"Encoder"]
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
                if(sensor_samples.shape[0] == 1):
                    class_out = torch.unsqueeze(class_out,0)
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
            print(classification_metrics)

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
                    PATH = f'models/{args.dataset}/InterpersonContrastive/TinyHARBaseline/SingleSensor/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
                    scheduler.step(val_loss[f'Encoder'])
                    self.EARLYSTOPPERS[key](val_classification_metrics[f"Encoder"]['F1_Score_Weighted'], self.MODELS[key],key,PATH,self.args)
                    
                    if self.EARLYSTOPPERS[key].counter == self.EARLYSTOPPERS[key].patience:
                        # model_tmp = self.EARLYSTOPPERS[key].save_checkpoint( val_classification_metrics[f"Encoder"]['F1_Score_Weighted'],key,PATH,self.args)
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

        path_models = self.root + f'models/{args.dataset}/InterpersonContrastive/TinyHARBaseline/SingleSensor/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/'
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

    cross_channel_interaction_type = "attn"
    cross_channel_aggregation_type = "FC"
    temporal_info_interaction_type = "lstm"
    temporal_info_aggregation_type = "tnaive"
    
    MODELS.update({f"Encoder":TinyHAR_Model((1,1, args.window, args.nsignal ),
                                         args.nclass,
                                         filter_num = 20,
                                         cross_channel_interaction_type = cross_channel_interaction_type,    # attn  transformer  identity
                                         cross_channel_aggregation_type = cross_channel_aggregation_type,  # filter  naive  FC
                                         temporal_info_interaction_type = temporal_info_interaction_type,     # gru  lstm  attn  transformer  identity
                                         temporal_info_aggregation_type = temporal_info_aggregation_type)  })
 


    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
    }

    OPTIMIZER = {name: Adam(model.parameters(), lr = args.lr,weight_decay=1e-5) for name, model in MODELS.items()}

    DATALOADERS = get_dataset_h5(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    # classification_performance= Trainer.Tester()


    # print(classification_performance)

    # print_results(classification_performance, args)








