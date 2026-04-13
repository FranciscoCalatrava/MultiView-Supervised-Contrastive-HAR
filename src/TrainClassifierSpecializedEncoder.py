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

torch.autograd.set_detect_anomaly(True)
import warnings
import torch.nn.functional as F
from utils.logger import Logger

import matplotlib.pyplot as plt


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

        self.MODELS = Models
        self.OPTIMIZERS = Optimizer

        self.Mapper = {
        'PAMAP2':{0:0,1:1,2:2},
        'MHEALTH':{0:0,1:1},
        'REALDISP':{0:0,1:0,2:1,3:1,4:2},
        'DSADS':{0:0,1:1,2:1,3:2,4:2}
        }

        


        self.args = args

        self.train_dataloader = Dataloaders['Train']
        self.validation_dataloader = Dataloaders['Validation']
        self.test_dataloader_dataloader = Dataloaders['Test']

        self.common_encoder = Models[f'CommonEncoder0'].to(args.device)
        self.specialized_encoder = Models[f'Encoder{self.Mapper[args.dataset][args.sensorPosition]}'].to(args.device)
        self.ClassifierHead = Models[f'ClassifierHead{self.Mapper[args.dataset][args.sensorPosition]}'].to(args.device)

        self.criterion_classifierhead,self.optimizer_classifierhead = self._get_criterion_optimizer(Criterion, Optimizer,Name = f'ClassifierHead{self.Mapper[args.dataset][args.sensorPosition]}')


        self.optimizer_specialized_encoder = Optimizer[f'Encoder{self.Mapper[args.dataset][args.sensorPosition]}']
        for key, value in vars(args).items():
            setattr(self, key, value)

        self.args = args
        self.keys = [key for key in Models.keys()]
        self.last_a = 0
        self.SAVE_PATH  = f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/Finetuning/{self.sensorPosition}/'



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
            
            self.common_encoder = self._freeze_model(self.common_encoder)
            self.specialized_encoder = self._unfreeze_model(self.specialized_encoder)
            self.specialized_encoder.train()
            self.common_encoder.eval()
            self.ClassifierHead.train()


        ## We randomly check one the batches in the dataset

        # random_batch = next(iter(self.train_dataloader))
        # self._check_input_dimensions(random_batch)

        for samples, labels, person in self.train_dataloader:
            ##We shift data to the device

            samples = torch.unsqueeze(samples,1).float().to(self.args.device)
            labels = labels.long().to(self.args.device)

            embeddings, latent = self.common_encoder(samples)
            embeddings = self.specialized_encoder(embeddings)
            classification = self.ClassifierHead(embeddings)
            if len(classification.shape) == 1:
                classification = torch.unsqueeze(classification,0)


            self.optimizer_classifierhead.zero_grad()
            self.optimizer_specialized_encoder.zero_grad()
            loss = self.criterion_classifierhead(classification, labels)
            loss.backward()
            self.optimizer_classifierhead.step()
            self.optimizer_specialized_encoder.step()


            ##We get the running loss
            running_loss['ClassificationHead'] += loss.item() * labels.shape[0]

            ##We get the target and the predeictions
            target_list['Classifier'].append(labels.detach().cpu().numpy().reshape(-1, 1))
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
        self.specialized_encoder.eval()

        with torch.no_grad():
            for samples, labels, person in self.validation_dataloader:
                ##We shift data to the device
                samples = torch.unsqueeze(samples,1).float().to(self.args.device)
                labels = labels.long().to(self.args.device)

                # print(samples.shape)

                ##We get the model results
                embeddings, latent = self.common_encoder(samples)
                embeddings = self.specialized_encoder(embeddings)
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
        self.specialized_encoder.eval()

        with torch.no_grad():
            for samples, labels, person in self.test_dataloader_dataloader:
                ##We shift data to the device
                samples = torch.unsqueeze(samples,1).float().to(self.args.device)
                labels = labels.long().to(self.args.device)

                # print(samples.shape)

                ##We get the model results
                embeddings, latent = self.common_encoder(samples)
                embeddings = self.specialized_encoder(embeddings)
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



        ValClassifierPerformance, ValLoss = self.validation_classifcation_head()




        ##-------------------------------------------------------------------------------------------------------------------##
        ##-------------------------------------------------------------------------------------------------------------------##
        #                                              Check the early Sopping for Classifier
        ##-------------------------------------------------------------------------------------------------------------------##
        ##-------------------------------------------------------------------------------------------------------------------##

        if self.args.FreezeEncoder:
            EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['Accuracy'], self.MODELS, self.OPTIMIZERS,  self.SAVE_PATH, 0, self.args)
        else:
            EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['Accuracy'], self.MODELS,self.OPTIMIZERS,  self.SAVE_PATH, 0 , self.args)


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


            self.MODELS[f'CommonEncoder0']  = self.common_encoder
            self.MODELS[f'Encoder{self.Mapper[args.dataset][args.sensorPosition]}']        = self.specialized_encoder
            self.MODELS[f'ClassifierHead{self.Mapper[args.dataset][args.sensorPosition]}'] = self.ClassifierHead


            self.OPTIMIZERS[f'CommonEncoder0'] = self.OPTIMIZERS[f'CommonEncoder0'] 
            self.OPTIMIZERS[f'Encoder{self.Mapper[args.dataset][args.sensorPosition]}'] = self.optimizer_specialized_encoder
            self.OPTIMIZERS[f'ClassifierHead{self.Mapper[args.dataset][args.sensorPosition]}'] =  self.optimizer_classifierhead


            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##
            #                                              Check the early Sopping for Classifier
            ##-------------------------------------------------------------------------------------------------------------------##
            ##-------------------------------------------------------------------------------------------------------------------##

            if self.args.FreezeEncoder:
                EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['Accuracy'], self.MODELS, self.OPTIMIZERS,self.SAVE_PATH,e, self.args)
            else:
                EarlyStoppingClassifierHead(ValClassifierPerformance['Classifier']['Accuracy'], self.MODELS, self.OPTIMIZERS, self.SAVE_PATH,e, self.args)
            pbar.set_description(f'Epoch {e+1}/{self.args.epochs} - Loss Train: {TrainLoss["Classifier"]:.4f} - Train Class: {TrainClassifierPerformance["Classifier"]["F1_Score_Macro"]:.4f} \n'+ F'Epoch {e+1}/{self.args.epochs} - Loss Val: {ValLoss["Classifier"]:.4f} - Val Class: {ValClassifierPerformance["Classifier"]["F1_Score_Macro"]:.4f}')
            if EarlyStoppingClassifierHead.early_stop:
                print("Early stopping SSL triggered.")
                break  # Break out of the training loop

            classifierscheduler.step(ValLoss['Classifier'])

        ##-------------------------------------------------------------------------------------------------------------------##
        ##-------------------------------------------------------------------------------------------------------------------##
        #                                              In case we do not trigger the early
        ##-------------------------------------------------------------------------------------------------------------------##
        ##-------------------------------------------------------------------------------------------------------------------##


        for keys in EarlyStoppingClassifierHead.best_model_state.keys():
            print(f"We are saving the model")
            print(keys)
            self.MODELS[keys].load_state_dict(EarlyStoppingClassifierHead.best_model_state[keys])
            self.OPTIMIZERS[keys].load_state_dict(EarlyStoppingClassifierHead.best_optimizer_state[keys])

        testclass, testLoss = self.test_classifier_head()


        self.print_results_table(TrainClassifierPerformance, ValClassifierPerformance,testclass)

            


        ##-----------------------------------------------------------------------------------------------------------------------##
        ##-----------------------------------------------------------------------------------------------------------------------##
        #                                              Saving models
        ##-----------------------------------------------------------------------------------------------------------------------##
        ##-----------------------------------------------------------------------------------------------------------------------##
        if self.args.wandb:
            self.logger.close()

        log("Training finished")

        if self.args.FreezeEncoder:
            path_models = self.args.root + f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{self.experiment}/{self.seed}/{self.id}/Finetuning/{self.sensorPosition}/Final/'
            name_encoder = path_models  + 'ClassifierHead_EncoderFrozen.pt'
            log(f"Saving models in {name_encoder}")
            self.save_model(self.ClassifierHead, name_encoder, path_models, self.args)
        else:
            path_models = self.args.root + self.SAVE_PATH
            name_classifier = path_models  + 'ClassifierHead_EncoderTrained.pt'
            name_common_encoder = path_models  + 'CommonEncoder.pt'
            name_specialized_encoder = path_models  + 'SpecializedEncoderFinetuned.pt'

            log(f"Saving Encoder in {name_common_encoder}")
            log(f"Saving Encoder in {name_specialized_encoder}")
            log(f"Saving Classifier in {name_classifier}")
            self.save_model(self.ClassifierHead, name_classifier, path_models, self.args)
            self.save_model(self.common_encoder, name_common_encoder, path_models, self.args)
            self.save_model(self.specialized_encoder, name_specialized_encoder, path_models, self.args)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

from torch.optim import Adam

if __name__ == '__main__':
    args = args_parse()
    seed_everything(args.seed)

    Mapper = {
        'PAMAP2':{0:0,1:1,2:2},
        'MHEALTH':{0:0,1:1},
        'REALDISP':{0:0,1:0,2:1,3:1,4:2},
        'DSADS':{0:0,1:1,2:1,3:2,4:2}
    }

    PATH_MODEL = DATA_PATH + f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{args.experiment}/{args.seed}/{args.id}/'

    print(f"The mapper is {Mapper[args.dataset][args.sensorPosition]}")

    Models = {'CommonEncoder0': torch.load(PATH_MODEL + 'CommonEncoder0.pt',weights_only=False),
              f'Encoder{Mapper[args.dataset][args.sensorPosition]}':torch.load(PATH_MODEL + f'Encoder{Mapper[args.dataset][args.sensorPosition]}.pt',weights_only=False),
              f'ClassifierHead{Mapper[args.dataset][args.sensorPosition]}': torch.load(PATH_MODEL + f'ClassifierHead{Mapper[args.dataset][args.sensorPosition]}.pt',weights_only=False)}
    

    checkpoint = torch.load(PATH_MODEL+'checkpoint/our_checkpoint.tar')

    OPTIM = {}
    for name, model in Models.items():
        if ('ClassifierHead' in name or 'ProjectionHead' in name or 'Encoder' in name) and 'CommonEncoder0' not in name:
            OPTIM[name] = Adam(model.parameters(), lr = args.lr*0.1, weight_decay=1e-5)
        
        else:
            OPTIM[name] = Adam(model.parameters(), lr = args.lr, weight_decay=1e-5)

    

    for key in Models.keys():
        OPTIM[key].load_state_dict(checkpoint[f'optimizer_{key}'])
    


    Criterion = {'Encoder': None,
                 f'ClassifierHead{Mapper[args.dataset][args.sensorPosition]}': torch.nn.CrossEntropyLoss()}
    DataLoaders = get_dataset(args)


    Trainer = TrainerClassifier( Models, DataLoaders, OPTIM, Criterion , args)
    Trainer.train()



