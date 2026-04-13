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
from torch.optim.lr_scheduler import CosineAnnealingLR
from jinja2.optimizer import Optimizer
from torch.utils.data import DataLoader, TensorDataset
import h5py
import wandb
import torch

import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
import wandb
import json
from datetime import datetime
import argparse
from utils.functions import get_dataset
from utils.functions import EarlyStopping1 as EarlyStopping
from tqdm import tqdm
from models.ClassifierHead import ClassifierHead as Classifier
from models.CommonEncoderV1 import CommonEnocderCNN
from models.SpecializedEnocderV9 import SpecializedEncoderCNN
torch.autograd.set_detect_anomaly(True)
import warnings
import torch.nn.functional as F
from utils.logger import Logger

import matplotlib.pyplot as plt
import torch
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.init as init
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedResidualBlock(nn.Module):
    def __init__(self, feature_dim):
        super(GatedResidualBlock, self).__init__()
        # This linear layer will compute the gating values based on the concatenated features.
        self.fc_gate = nn.Linear(feature_dim * 2, feature_dim)
    
    def forward(self, h_individual, h_common):
        # Concatenate the branch-specific and common features
        concat_features = torch.cat([h_individual, h_common], dim=-1)
        # Compute the gate (values between 0 and 1)
        gate = torch.sigmoid(self.fc_gate(concat_features))
        # Apply the gated residual connection: add a modulated common representation to the branch-specific one
        z = h_individual + gate * h_common
        return z
class OriginalEncoder(nn.Module):
    def __init__(self, d,args):
        super(OriginalEncoder, self).__init__()
        """
        Create the base model for activity recognition.

        Parameters:
            input_shape: tuple
                The input shape for the model, should be (window_size, num_channels).
        """

       
        self.args = args
        self._set_seed()

        # Conv Layer 1
        self.conv1 = nn.Conv2d(1, 50, kernel_size=(1, 5), stride=1, padding=0)
        self.relu1 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.norm1 = nn.LocalResponseNorm(5, alpha=0.0001 / 5, beta=0.75)

        # Conv Layer 2
        self.conv2 = nn.Conv2d(50, 40, kernel_size=(1, 5), stride=1, padding=0)
        self.relu2 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.norm2 = nn.LocalResponseNorm(5, alpha=0.0001 / 5, beta=0.75)
        self.adpavgpool1 = nn.AdaptiveAvgPool2d((1, 1))
        self.linear1 = nn.Linear(40, 128)


        # Conv Layer 3
        self.conv3 = nn.Conv2d(40, 64, kernel_size=(1, 3), stride=1, padding=0)
        self.relu3 = nn.ReLU(inplace=False)
        self.norm3 = nn.BatchNorm2d(64)
        # Conv Layer 4
        self.conv4 = nn.Conv2d(64, 128, kernel_size=(1, 3), stride=1, padding=0)
        self.relu4 = nn.ReLU(inplace=False)
        self.norm4 = nn.BatchNorm2d(128)

        # Conv Layer 4
        self.conv5 = nn.Conv2d(128, 256, kernel_size=(d, 1), stride=1, padding=0)
        self.relu5 = nn.ReLU(inplace=False)
        self.norm5 = nn.BatchNorm2d(256)
        self.adpavgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Final Fully Connected Layer
        self.linear = nn.Linear(256, 128)


        self.apply(self._initialize_weights)

    def _set_seed(self):
        """Set seed for reproducibility."""
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)  # If using CUDA

    def _initialize_weights(self, module):
        """Custom weight initialization."""
        if isinstance(module, nn.Conv2d):
            init.kaiming_uniform_(module.weight, nonlinearity='relu')  # Kaiming for CNNs
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            init.xavier_uniform_(module.weight)  # Xavier for stability in FC layers
            if module.bias is not None:
                init.zeros_(module.bias)

    def forward(self, input):
        x = self.norm1(self.pool1(self.relu1(self.conv1(input))))

        # print(x.shape)

        x = self.norm2(self.pool2(self.relu2(self.conv2(x))))
        x = self.relu3(self.norm3(self.conv3(x)))
        # print(x.shape)
        x = self.relu4(self.norm4(self.conv4(x)))
        x = self.relu5(self.norm5(self.conv5(x)))

        # print(x.shape)

        x = self.adpavgpool(x)
        x = torch.squeeze(x)
        x = self.linear(x)
        return x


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


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr',     type=float, default=0.1)
    parser.add_argument('--epochs', type=int,   default=20)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='REALDISP')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model', type=str,   default='Original')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=2)
    parser.add_argument('--wandb', action='store_true', help="Enable Weights & Biases integration")
    parser.add_argument('--FreezeEncoder', action='store_true', help="This will determine whether we freeze or not th encoder")
    parser.add_argument('--DataAugmentation', action='store_true', help="This will determine whether we freeze or not th encoder")
    parser.add_argument('--bs',     type=int,   default=4)
    parser.add_argument('--nsensor' ,type=int,   default=0 )
    parser.add_argument('--nclass', type=int,   default=0 )
    parser.add_argument('--window', type=int,   default=0)
    parser.add_argument('--trainsize' ,type=float,   default=1.0)
    parser.add_argument('--TypeTrain', type=str, default='ideal')
    parser.add_argument('--TypeTest', type=str, default='self')
    parser.add_argument('--Temperature', type=float, default=1.0)
    parser.add_argument('--Multisensor', action='store_true')
    parser.add_argument('--sensorPosition', type = int, default=0)

    args = parser.parse_args()

    ##Manual initialization that dependson the type of dataset

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'HARTH': 256, 'UCIHAR': 256,'DSADS': 256}
    nsensor = {'PAMAP2' :6, 'MHEALTH' :6, 'REALDISP' :6,  'HARTH' :6, 'UCIHAR' :6,'DSADS': 6}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33, 'HARTH' :12, 'UCIHAR': 6, 'DSADS': 19}

    args.window = window[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]
    args.root = os.getenv('SIMCLR_DATA_ROOT')



    # print_environ()
    return args




def seed_everything(seed: int):
    import random, os
    import numpy as np
    import torch

    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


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


class TrainerClassifier():
    def __init__(self, Models, Dataloaders, Optimizer, Criterion , args):
        super(TrainerClassifier, self).__init__()
        '''
        Models: Dictionary with all the models needed for training. In this case, the encoder and the projection head
        Dataloaders: Training and Validation Dataloaders
        Optimazer: Optimizer for the encoder and projection head
        Criterion: Criterion for the encoder and projection head
        '''




        self.train_dataloader = Dataloaders['Train']
        self.validation_dataloader = Dataloaders['Validation']
        self.test_dataloader_dataloader = Dataloaders['Test']

        self.common_encoder = Models['CommonEncoder'].to(args.device)
        self.ClassifierHead = Models['ClassifierHead'].to(args.device)

        self.criterion_classifierhead,self.optimizer_classifierhead = self._get_criterion_optimizer(Criterion, Optimizer,Name = 'ClassifierHead')
        for key, value in vars(args).items():
            setattr(self, key, value)

        self.args = args
        self.keys = [key for key in Models.keys()]
        self.last_a = 0



        if self.args.wandb:
            datetime_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.logger = Logger(project_name="InterPersonVar",
                            experiment_name=f"{datetime_stamp}_Finetuning_Dataset_{self.args.dataset}_Experiment_{self.args.experiment}_Model_{self.args.model}_Seed_{self.args.seed}_ID_{self.args.id}",
                            log_dir=DATA_PATH+'TensorboardLogs/')
        

    def _get_criterion_optimizer(self, Criterion, Optimizer, Name = 'None'):
        '''
        This is just a method to make the code a bit more readable (at least for me)
        :param Name: This is the key for the dictionaries (criterion and optimizer)
        :return: Criterion and optimizer
        '''
        assert Name != 'None'
        return Criterion[Name],Optimizer[Name]
      

    def save_model(self, model, name, paths, args):
        if not os.path.exists(paths):
            # Create the directory
            os.makedirs(paths)
            print(f'Directory {paths} created')
        else:
            print(f'Directory {paths} already exists')

        print(f"Saving the model in {name}")
        torch.save(model, name)

        args_dict = vars(self.args)
        # Serialize dictionary to JSON
        json_str = json.dumps(args_dict, indent=4)

        # Save JSON to a file
        with open(name[0:-3] + '_hyperparameters.json', 'w') as f:
            f.write(json_str)
        print('Hyperparameters saved to hyperparameters.json')


    def _freeze_model(self, model):
        for parameter in model.parameters():
            parameter.requires_grad = False
        return model

    def _unfreeze_model(self, model):
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model

    def _check_input_dimensions(self, samples):
        assert (samples[0].shape[0] == self.args.bs)
        assert (samples[0].shape[1] == self.args.nsensor)
        assert (samples[0].shape[2] == self.args.window)

    def train_classification_head(self):
        average_loss = {key: 0.0 for key in self.keys}
        running_loss = {key: 0.0 for key in self.keys}
        total_samples = {key: 0 for key in self.keys}
        average_loss.update({'Classifier':0.0})
        running_loss.update({'ClassificationHead': 0.0})
        total_samples.update({'ClassificationHead': 0})

        classification_performance = {'Classifier': {
            'Accuracy': 0.0,
            'F1_Score_Macro': 0.0,
            'F1_Score_Weighted': 0.0
        }}

        target_list = {'Classifier': []}
        predictions_list = {'Classifier': []}

        softmax = nn.Softmax(dim=1)
        CriterionClassifier = self.criterion_classifierhead
        OptimizerClassifier = self.optimizer_classifierhead


        if self.args.FreezeEncoder:
            ##In this case, we have to freeze the encoder
            self.common_encoder.eval()
            self.specialized_encoder.eval()
            self.common_encoder = self._freeze_model(self.common_encoder)
            self.specialized_encoder = self._freeze_model(self.specialized_encoder)
            self.ClassifierHead.train()
        else:
            print("I am here")
            ##In this case, we have to freeze the encoder
            
            self.common_encoder = self._unfreeze_model(self.common_encoder)
            # self.specialized_encoder = self._unfreeze_model(self.specialized_encoder)
            # self.specialized_encoder.train()
            self.common_encoder.train()
            self.ClassifierHead.train()


        ## We randomly check one the batches in the dataset

        # random_batch = next(iter(self.train_dataloader))
        # self._check_input_dimensions(random_batch)

        for samples, labels, person in self.train_dataloader:
            ##We shift data to the device

            sensor_samples = torch.unsqueeze(torch.unsqueeze(samples, 1),1).float()
            sensor_labels = labels.long()

            if self.args.DataAugmentation:
                seed1 = random.randrange(2**32 - 1)
                rot_transform = TriaxialRotationBatch(seed=seed1, verbose=False)
                rotated_samples_1 = torch.Tensor(rot_transform(sensor_samples))
                # print(rotated_samples_1.shape)
                sensor_samples = torch.cat((sensor_samples, rotated_samples_1),dim = 0)
                sensor_labels = torch.cat((sensor_labels, sensor_labels), dim = 0)
            sensor_samples = torch.unsqueeze(torch.squeeze(sensor_samples),1).float().to(self.args.device)
            sensor_labels = sensor_labels.long().to(self.args.device)
                

            embeddings = self.common_encoder(sensor_samples)
            classification = self.ClassifierHead(embeddings)
            if len(classification.shape) == 1:
                classification = torch.unsqueeze(classification,0)


            self.optimizer_classifierhead.zero_grad()
            loss = self.criterion_classifierhead(classification, sensor_labels)
            loss.backward()
            self.optimizer_classifierhead.step()


            ##We get the running loss
            running_loss['ClassificationHead'] += loss.item() * sensor_labels.shape[0]

            ##We get the target and the predeictions
            target_list['Classifier'].append(sensor_labels.detach().cpu().numpy().reshape(-1, 1))
            predictions_list['Classifier'].append(
                torch.argmax(softmax(classification), dim=1).detach().cpu().numpy().reshape(-1, 1))

            # ##We get the running_accuracy
            # running_accuracy['Classifier'] += len(torch.argmax(softmax(classification), dim=1) == labels)

            ##We get the total number of samples per epoch
            total_samples['ClassificationHead'] += sensor_labels.shape[0]

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                              labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                                 labels=labels_unique,
                                                                                 average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['ClassificationHead'] / total_samples['ClassificationHead']
        # print(running_loss['ClassificationHead'])
        # print(total_samples['ClassificationHead'])
        # print(average_loss['Classifier'] )
        return classification_performance, average_loss


    def validation_classifcation_head(self):
        average_loss = {key: 0.0 for key in self.keys}
        running_loss = {key: 0.0 for key in self.keys}
        total_samples = {key: 0 for key in self.keys}
        average_loss.update({'Classifier': 0.0})
        running_loss.update({'ClassificationHead': 0.0})
        total_samples.update({'ClassificationHead': 0})
        classification_performance = {'Classifier': {
            'Accuracy': 0.0,
            'F1_Score_Macro': 0.0,
            'F1_Score_Weighted': 0.0
        }}

        target_list = {'Classifier': []}
        predictions_list = {'Classifier': []}
        # random_batch = next(iter(self.validation_dataloader))
        # self._check_input_dimensions(random_batch)

        softmax = nn.Softmax(dim=1)
        self.ClassifierHead.eval()
        self.common_encoder.eval()
        # self.specialized_encoder.eval()

        with torch.no_grad():
            for samples, labels, person in self.validation_dataloader:
                ##We shift data to the device
                samples = torch.unsqueeze(samples,1).float().to(self.args.device)
                labels = labels.long().to(self.args.device)

                # print(samples.shape)

                ##We get the model results
                embeddings= self.common_encoder(samples)
                classification = self.ClassifierHead(embeddings)

                if len(classification.shape) == 1:
                    classification = torch.unsqueeze(classification,0)

                loss = self.criterion_classifierhead(classification, labels)

                ##We get the running loss
                running_loss['ClassificationHead'] += loss.item()

                ##We get the target and the predeictions
                target_list['Classifier'].append(labels.detach().cpu().numpy())
                predictions_list['Classifier'].append(
                    torch.argmax(softmax(classification), dim=1).detach().cpu().numpy().reshape(-1, 1))

                # ##We get the running_accuracy
                # running_accuracy['Classifier'] += len(torch.argmax(softmax(classification), dim=1) == labels)

                ##We get the total number of samples per epoch
                total_samples['ClassificationHead'] += labels.shape[0]

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                              labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                                 labels=labels_unique,
                                                                                 average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['ClassificationHead'] / total_samples['ClassificationHead']
        # average_accuracy['Classifier'] = running_accuracy['Classifier']/total_samples['Classifier']
        return classification_performance, average_loss


    def test_classifier_head(self):
        average_loss = {key: 0.0 for key in self.keys}
        running_loss = {key: 0.0 for key in self.keys}
        total_samples = {key: 0 for key in self.keys}
        average_loss.update({'Classifier': 0.0})
        running_loss.update({'ClassificationHead': 0.0})
        total_samples.update({'ClassificationHead': 0})
        classification_performance = {'Classifier': {
            'Accuracy': 0.0,
            'F1_Score_Macro': 0.0,
            'F1_Score_Weighted': 0.0
        }}

        target_list = {'Classifier': []}
        predictions_list = {'Classifier': []}
        # random_batch = next(iter(self.validation_dataloader))
        # self._check_input_dimensions(random_batch)

        softmax = nn.Softmax(dim=1)
        self.ClassifierHead.eval()
        self.common_encoder.eval()

        with torch.no_grad():
            for samples, labels, person in self.test_dataloader_dataloader:
                ##We shift data to the device
                samples = torch.unsqueeze(samples,1).float().to(self.args.device)
                labels = labels.long().to(self.args.device)

                # print(samples.shape)

                ##We get the model results
                embeddings= self.common_encoder(samples)
                classification = self.ClassifierHead(embeddings)

                if len(classification.shape) == 1:
                    classification = torch.unsqueeze(classification,0)

                loss = self.criterion_classifierhead(classification, labels)

                ##We get the running loss
                running_loss['ClassificationHead'] += loss.item()

                ##We get the target and the predeictions
                target_list['Classifier'].append(labels.detach().cpu().numpy())
                predictions_list['Classifier'].append(
                    torch.argmax(softmax(classification), dim=1).detach().cpu().numpy().reshape(-1, 1))

                # ##We get the running_accuracy
                # running_accuracy['Classifier'] += len(torch.argmax(softmax(classification), dim=1) == labels)

                ##We get the total number of samples per epoch
                total_samples['ClassificationHead'] += labels.shape[0]

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                              labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                                 labels=labels_unique,
                                                                                 average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['ClassificationHead'] / total_samples['ClassificationHead']
        # average_accuracy['Classifier'] = running_accuracy['Classifier']/total_samples['Classifier']
        return classification_performance, average_loss

    def print_results_table(self, train_results, val_results, test_results):
        """
        Prints Accuracy, F1_Score_Macro, and F1_Score_Weighted in a fancy table
        for each data split (Train, Validation, Test).

        :param train_results: Dict containing metrics for training data
        :param val_results: Dict containing metrics for validation data
        :param test_results: Dict containing metrics for test data
        """
        from tabulate import tabulate
        
        # Extract metrics for a single classifier (assuming keys are the same)
        train_metrics = train_results['Classifier']
        val_metrics = val_results['Classifier']
        test_metrics = test_results['Classifier']
        
        # Prepare data for tabulate
        table_data = [
            ["Train", 
            train_metrics["Accuracy"], 
            train_metrics["F1_Score_Macro"], 
            train_metrics["F1_Score_Weighted"]],
            ["Validation", 
            val_metrics["Accuracy"], 
            val_metrics["F1_Score_Macro"], 
            val_metrics["F1_Score_Weighted"]],
            ["Test", 
            test_metrics["Accuracy"], 
            test_metrics["F1_Score_Macro"], 
            test_metrics["F1_Score_Weighted"]]
        ]
        
        # Print table with headers
        print(tabulate(
            table_data, 
            headers=["Split", "Accuracy", "F1 Score (Macro)", "F1 Score (Weighted)"], 
            tablefmt="fancy_grid",
            floatfmt=".4f"  # Optionally format floats
        ))



    def train(self):

        log("Training starts", "Training")

        ##----------------------------------------------------------------------------------------------------------------------##
        ##----------------------------------------------------------------------------------------------------------------------##
        #                                                   Define the early stopping and Schedulers
        ##----------------------------------------------------------------------------------------------------------------------##
        ##----------------------------------------------------------------------------------------------------------------------##


        if self.args.FreezeEncoder:
            EarlyStoppingClassifierHead = EarlyStopping(patience=25, delta=0.001, path=DATA_PATH)
        else:
            EarlyStoppingClassifierHead = EarlyStopping(patience=25, delta=0.001, path=DATA_PATH)
            EarlyStoppingCommonEncoder = EarlyStopping(patience=25, delta=0.001, path=DATA_PATH)
            EarlyStoppingSpecializedEncoder = EarlyStopping(patience=25, delta=0.001, path=DATA_PATH)
        
        classifierscheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer_classifierhead,mode='min', factor=0.5,patience=10)


        pbar = tqdm(range(self.args.epochs))

        for e in range(self.args.epochs):



            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            #                                                   Training
            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            TrainClassifierPerformance, TrainLoss = self.train_classification_head()

           
            if self.args.wandb:
                self.logger.log_scalar(f'Loss/Train/Classifier', TrainLoss['Classifier'],e)
                self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/Accuracy',TrainClassifierPerformance['Classifier']['Accuracy'],e)
                self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/F1_Score_Weighted',TrainClassifierPerformance['Classifier']['F1_Score_Weighted'],e)
                self.logger.log_scalar(f'Metrics/Train/MultiSensorHead0/F1_Score_Macro',TrainClassifierPerformance['Classifier']['F1_Score_Macro'],e)



            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            #                                                   Validation
            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            ValClassifierPerformance, ValLoss = self.validation_classifcation_head()
            if self.args.wandb:
                self.logger.log_scalar(f'Loss/Val/Classifier', ValLoss['Classifier'],e)
                self.logger.log_scalar(f'Loss/Val/Classifier', ValLoss['Classifier'],e)
                self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/Accuracy',ValClassifierPerformance['Classifier']['Accuracy'],e)
                self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Weighted',ValClassifierPerformance['Classifier']['F1_Score_Weighted'],e)
                self.logger.log_scalar(f'Metrics/Val/MultiSensorHead0/F1_Score_Macro',ValClassifierPerformance['Classifier']['F1_Score_Macro'],e)


            testclass, testLoss = self.test_classifier_head()


            self.print_results_table(TrainClassifierPerformance, ValClassifierPerformance,testclass)


            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            #                                              Check the early Sopping for Classifier
            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##

            if self.args.FreezeEncoder:
                EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['F1_Score_Macro'], self.ClassifierHead, 'ClassifierHeadFrozenEncoder',   f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/', self.args)
            else:
                EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['F1_Score_Macro'], self.ClassifierHead, 'ClassifierHeadFinetunedEncoder',   f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/', self.args)
                EarlyStoppingCommonEncoder(ValClassifierPerformance['Classifier']['F1_Score_Macro'], self.common_encoder, 'CommonEncoderFinetuned',   f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/', self.args)
                # EarlyStoppingSpecializedEncoder(ValClassifierPerformance['Classifier']['F1_Score_Macro'], self.specialized_encoder, 'SpecializedEncoderFinetuned',   f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/', self.args)
            pbar.set_description(f'Epoch {e+1}/{self.args.epochs} - Loss Train: {TrainLoss["Classifier"]:.4f} - Train Class: {TrainClassifierPerformance["Classifier"]["F1_Score_Macro"]:.4f} \n'+ F'Epoch {e+1}/{self.args.epochs} - Loss Val: {ValLoss["Classifier"]:.4f} - Val Class: {ValClassifierPerformance["Classifier"]["F1_Score_Macro"]:.4f}')
            if EarlyStoppingClassifierHead.early_stop:
                if self.args.FreezeEncoder:
                    self.ClassifierHead = EarlyStoppingClassifierHead.best_model
                else:
                    self.common_encoder = EarlyStoppingCommonEncoder.best_model
                    # self.specialized_encoder = EarlyStoppingSpecializedEncoder.best_model
                    self.ClassifierHead = EarlyStoppingClassifierHead.best_model
                print("Early stopping SSL triggered.")
                break  # Break out of the training loop

            classifierscheduler.step(ValLoss['Classifier'])


        ##------------------------------------------------------
        ## This is case we did not fullfill the condition for the early stopping
        ##------------------------------------------------------

        if self.args.FreezeEncoder:
            self.ClassifierHead = EarlyStoppingClassifierHead.best_model
        else:
            self.common_encoder = EarlyStoppingCommonEncoder.best_model
            # self.specialized_encoder = EarlyStoppingSpecializedEncoder.best_model
            self.ClassifierHead = EarlyStoppingClassifierHead.best_model

        




        ##-----------------------------------------------------------------------------------------------------------------------##
        ##-----------------------------------------------------------------------------------------------------------------------##
        #                                              Saving models
        ##-----------------------------------------------------------------------------------------------------------------------##
        ##-----------------------------------------------------------------------------------------------------------------------##
        if self.args.wandb:
            self.logger.close()

        log("Training finished")

        if self.args.FreezeEncoder:
            path_models = self.args.root +  f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/Final/'
            name_encoder = path_models  + 'ClassifierHead_EncoderFrozen.pt'
            log(f"Saving models in {name_encoder}")
            self.save_model(self.ClassifierHead, name_encoder, path_models, self.args)
        else:
            path_models = self.args.root +  f'models/{args.dataset}/InterpersonContrastive/OurEncoderBaseline/{self.experiment}/{self.seed}/{self.id}/{self.sensorPosition}/Final/'
            name_classifier = path_models  + 'ClassifierHead_EncoderTrained.pt'
            name_common_encoder = path_models  + 'CommonEncoderFinetuned.pt'
            name_specialized_encoder = path_models  + 'SpecializedEncoderFinetuned.pt'

            log(f"Saving Encoder in {name_common_encoder}")
            log(f"Saving Encoder in {name_specialized_encoder}")
            log(f"Saving Classifier in {name_classifier}")
            self.save_model(self.ClassifierHead, name_classifier, path_models, self.args)
            self.save_model(self.common_encoder, name_common_encoder, path_models, self.args)
            # self.save_model(self.specialized_encoder, name_specialized_encoder, path_models, self.args)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def set_random_seed(SEED):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    args = args_parse()
    set_random_seed(args.seed)

    Mapper = {
        'PAMAP2':{0:0,1:1,2:2},
        'MHEALTH':{0:0,1:1},
        'REALDISP':{0:0,1:0,2:1,3:1,4:2},
        'DSADS':{0:0,1:1,2:1,3:2,4:2}
    }

    Models = {'CommonEncoder': OriginalEncoder(6, args),
            #   'SpecializedEncoder': SpecializedEncoderCNN(6, args.nclass,args),
              'ClassifierHead': Classifier(128,args=args)}
    args.bs = 32

    
    if args.FreezeEncoder:
        OPTIM = {'ClassifierHead': torch.optim.Adam(Models['ClassifierHead'].parameters(), lr = args.lr,weight_decay=1e-5)}
    else:
        print("I do not freeze the encoder")
        OPTIM = {'ClassifierHead': torch.optim.Adam(list(Models['CommonEncoder'].parameters())+ list(Models['ClassifierHead'].parameters()), lr = args.lr,weight_decay=1e-5 )}

    

    Criterion = {'Encoder': None,
                 'ClassifierHead': torch.nn.CrossEntropyLoss()}
    DataLoaders = get_dataset(args)


    Trainer = TrainerClassifier( Models, DataLoaders, OPTIM, Criterion , args)
    Trainer.train()



