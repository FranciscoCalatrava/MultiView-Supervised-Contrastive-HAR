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
from models.cnn_1 import HAR_CNN_BN
from models.ProjectionHead import ProjectionHead
from utils.functions import get_dataloader
import itertools
from pytorch_metric_learning.losses import NPairsLoss
from pytorch_metric_learning.losses import SupConLoss

from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt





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
    parser.add_argument('--model', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=0)
    parser.add_argument('--wandb',  type=bool,  default=True)
    parser.add_argument('--bs',     type=int,   default=128)
    parser.add_argument('--nsensor' ,type=int,   default=0 )
    parser.add_argument('--nclass', type=int,   default=0 )
    parser.add_argument('--window', type=int,   default=0)
    parser.add_argument('--trainsize' ,type=float,   default=1.0)

    args = parser.parse_args()

    ##Manual initialization that dependson the type of dataset

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256}
    nsensor = {'PAMAP2' :18, 'MHEALTH' :15, 'REALDISP' :54}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33}

    args.window = window[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args

import itertools
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
import wandb  # assuming wandb is used for logging

class Trainer():
    def __init__(self, Dataloaders, Criterion, Models, Optimazer, args):
        super(Trainer, self).__init__()

        self.train_dataloader = Dataloaders['Train']
        self.validation_dataloader = Dataloaders['Validation']

        self.Encoder = Models['Encoder'].to(args.device)
        self.ClassifierHead = Models['ClassifierHead'].to(args.device)
        self.ProjectionHead = Models['ProjectionHead'].to(args.device)
        # --- NEW: Meta Weighting Network ---
        self.WeightNet = Models['WeightNet'].to(args.device)

        self.criterion_classifier = Criterion['CriterionClassifierHead']
        self.optimizer_classifier = Optimazer['ClassifierHead']
        self.optimizer_projection_head = Optimazer['ProjectionHead']
        self.criterion_projection_head = Criterion['CriterionProjectioHead']
        self.optimizer_encoder = Optimazer['Encoder']
        # --- NEW: Optimizer for WeightNet ---
        self.optimizer_weightnet = Optimazer['WeightNet']

        self.epochs = args.epochs
        self.device = args.device
        self.path = args.root
        self.wanbd = args.wandb
        self.seed = args.seed
        self.id = args.id
        self.model_name = args.model
        self.experiment = args.experiment
        self.trainsize = args.trainsize

    # ========================================================
    # Methods for sampling pairs and visualizations (unchanged)
    # ========================================================
    def _get_pair(self, activity_labels, person_labels):
        pair1 = []  # Same person, same activity
        pair2 = []  # Different person, same activity
        pair3 = []  # Same person, different activity
        pair4 = []  # Different person, different activity

        # Loop over all unique unordered pairs (i, j) with i < j.
        for i, j in itertools.combinations(range(len(person_labels)), 2):
            same_person = person_labels[i] == person_labels[j]
            same_activity = activity_labels[i] == activity_labels[j]

            if same_person and same_activity:
                pair1.append((i, j))
            elif (not same_person) and same_activity:
                pair2.append((i, j))
            elif same_person and (not same_activity):
                pair3.append((i, j))
            elif (not same_person) and (not same_activity):
                pair4.append((i, j))

        min_length = min(len(pair1), len(pair2), len(pair3), len(pair4)) if all([pair1, pair2, pair3, pair4]) else 0

        if min_length > 0:
            sampled_pair1 = random.sample(pair1, min_length)
            sampled_pair2 = random.sample(pair2, min_length)
            sampled_pair3 = random.sample(pair3, min_length)
            sampled_pair4 = random.sample(pair4, min_length)
        else:
            sampled_pair1, sampled_pair2, sampled_pair3, sampled_pair4 = pair1, pair2, pair3, pair4

        return {
            'pair1': sampled_pair1,
            'pair2': sampled_pair2,
            'pair3': sampled_pair3,
            'pair4': sampled_pair4
        }

    def get_pair_embedding(self, pair, embeddings):
        """
        Given a pair (tuple) of indices (i, j), compute a single representation
        for that pair by averaging the two embeddings.
        """
        i, j = pair
        rep = (embeddings[i] + embeddings[j]) / 2.0
        return rep.unsqueeze(0)  # add a batch dimension

    def get_representations_for_pairs(self, pair_list, embeddings):
        """
        Given a list of pairs, compute a tensor of representations.
        """
        reps = []
        for pair in pair_list:
            rep = self.get_pair_embedding(pair, embeddings)
            reps.append(rep)
        return torch.cat(reps, dim=0) if reps else None

    def cosine_similarity_matrix(self, A, B, eps=1e-8):
        """
        Computes the cosine similarity matrix between two sets of embeddings.
        """
        A_norm = A / (A.norm(dim=1, keepdim=True) + eps)
        B_norm = B / (B.norm(dim=1, keepdim=True) + eps)
        return torch.mm(A_norm, B_norm.t())

    def save_similarity_heatmap(self, matrix, title, xlabel, ylabel, output_path):
        """
        Plots and saves a heatmap of the given similarity matrix.
        """
        plt.figure(figsize=(8, 6))
        im = plt.imshow(matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.colorbar(im)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def save_cosine_similarity_matrices(self, embeddings, pairs_dict, output_dir, iteration):
        """
        Computes and saves cosine similarity heatmaps for different pair combinations.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Example for positive pairs (pair1 x pair2)
        positive_combinations = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair2']))
        pos_list_1 = [pair_a for (pair_a, pair_b) in positive_combinations]
        pos_list_2 = [pair_b for (pair_a, pair_b) in positive_combinations]

        reps_pos_1 = self.get_representations_for_pairs(pos_list_1, embeddings)
        reps_pos_2 = self.get_representations_for_pairs(pos_list_2, embeddings)

        if reps_pos_1 is not None and reps_pos_2 is not None:
            pos_sim_matrix = self.cosine_similarity_matrix(reps_pos_1, reps_pos_2).detach().cpu().numpy()
            self.save_similarity_heatmap(
                pos_sim_matrix,
                title=f"Positive Pairs (pair1 x pair2) - Iter {iteration}",
                xlabel="Pairs from pair2",
                ylabel="Pairs from pair1",
                output_path=os.path.join(output_dir, f"positive_sim_iter_{iteration}.png")
            )

        # Similarly, you can plot other pair combinations...

    # ========================================================
    # NEW: Meta-Weighted Supervised Contrastive Loss
    # ========================================================
    def weighted_supervised_contrastive_loss(self, embeddings, labels, temperature=0.07):
        """
        For each anchor sample i, consider all other samples j with the same label
        (ignoring self-comparisons) as positives. For each positive pair (i,j),
        use WeightNet to compute a weight, then compute a contrastive loss.
        """
        batch_size = embeddings.size(0)
        device = embeddings.device

        # Compute cosine similarity matrix scaled by temperature.
        sim_matrix = torch.matmul(embeddings, embeddings.t()) / temperature

        # Create mask: mask[i,j] == 1 if samples i and j share the same label (excluding self).
        labels = labels.unsqueeze(1)
        mask = torch.eq(labels, labels.t()).float().to(device)
        diag_mask = torch.eye(batch_size, device=device)
        mask = mask - diag_mask  # remove self-comparison

        loss = 0.0
        # Loop over each sample (anchor)
        for i in range(batch_size):
            pos_indices = torch.where(mask[i] == 1)[0]
            if len(pos_indices) == 0:
                continue
            denominator = torch.sum(torch.exp(sim_matrix[i])) - torch.exp(sim_matrix[i, i])
            loss_i = 0.0
            for j in pos_indices:
                # Compute the weight for this positive pair (i, j) using WeightNet.
                # (Optionally, you can also pass additional information such as person identity.)
                w_ij = self.WeightNet(embeddings[i].unsqueeze(0), embeddings[j].unsqueeze(0))
                pos_sim = torch.exp(sim_matrix[i, j])
                loss_i += w_ij * (-torch.log(pos_sim / denominator))
            loss += loss_i / len(pos_indices)
        loss = loss / batch_size
        return loss

    # ========================================================
    # NEW: Meta-Update for WeightNet Using a Validation Batch
    # ========================================================
    def meta_update(self):
        """
        Performs a meta-update on WeightNet using one batch from the validation set.
        The idea is to update WeightNet so that the validation performance (a combination
        of classification and meta–contrastive losses) is improved.
        """
        self.Encoder.eval()
        self.ClassifierHead.eval()
        self.ProjectionHead.eval()
        self.WeightNet.train()  # we want to update WeightNet

        for samples, labels, person in self.validation_dataloader:
            # Shift data to device.
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)

            # Get embeddings (no gradient for main network).
            with torch.no_grad():
                embeddings = self.Encoder(samples)
            classification = self.ClassifierHead(embeddings)
            loss_classification = self.criterion_classifier(classification, labels)

            # Compute meta contrastive loss using WeightNet.
            loss_meta_contrastive = self.weighted_supervised_contrastive_loss(embeddings, labels)

            meta_loss = loss_classification + loss_meta_contrastive

            self.optimizer_weightnet.zero_grad()
            meta_loss.backward()
            self.optimizer_weightnet.step()

            # Use only one batch per meta-update.
            break

    # ========================================================
    # (Optional) Example of an N-pairs Loss (unchanged)
    # ========================================================
    def npairs_loss_explicit(self, anchor_reps, positive_reps, neg_anchor_reps, neg_reps, temperature=1.0):
        pos_sim = F.cosine_similarity(anchor_reps, positive_reps, dim=1)
        neg_sim = F.cosine_similarity(anchor_reps.unsqueeze(1), neg_reps.unsqueeze(0), dim=2)
        diff = (neg_sim - pos_sim.unsqueeze(1)) / temperature
        loss_per_anchor = torch.log1p(torch.sum(torch.exp(diff), dim=1))
        return loss_per_anchor.mean()

    # ========================================================
    # Training for One Epoch (modified to include meta-weighted contrastive loss)
    # ========================================================
    def train_one_epoch(self):
        average_loss = {'Classifier': 0.0}
        running_loss = {'Classifier': 0.0}
        total_samples = {'Classifier': 0}

        classification_performance = {'Classifier': {
            'Accuracy': 0.0,
            'F1_Score_Macro': 0.0,
            'F1_Score_Weighted': 0.0
        }}

        target_list = {'Classifier': []}
        predictions_list = {'Classifier': []}

        softmax = nn.Softmax(dim=1)

        self.ClassifierHead.train()
        self.ProjectionHead.train()
        self.Encoder.train()
        # Note: WeightNet is used within the loss and does not need separate training here.

        for samples, labels, person in self.train_dataloader:
            # Shift data to device.
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            if len(samples.shape) == 2:
                samples = samples.unsqueeze(0)
                labels = labels.unsqueeze(0)

            # Forward pass: Get embeddings.
            embeddings = self.Encoder(samples)
            classification = self.ClassifierHead(embeddings)

            # Zero gradients for all optimizers.
            self.optimizer_classifier.zero_grad()
            self.optimizer_projection_head.zero_grad()
            self.optimizer_encoder.zero_grad()

            # --- Compute Losses ---
            # (1) Contrastive loss computed via meta-learned weighting.
            loss_contrastive = self.weighted_supervised_contrastive_loss(embeddings, labels)
            # (2) Classification loss.
            loss_classification = self.criterion_classifier(classification, labels)
            loss = loss_classification + loss_contrastive

            loss.backward()
            self.optimizer_classifier.step()
            self.optimizer_projection_head.step()
            self.optimizer_encoder.step()

            # Update running loss.
            running_loss['Classifier'] += loss.item()
            total_samples['Classifier'] += labels.shape[0]

            # Record predictions for metrics.
            target_list['Classifier'].append(labels.detach().cpu().numpy())
            predictions_list['Classifier'].append(torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                              labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                                 labels=labels_unique,
                                                                                 average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']
        return classification_performance, average_loss

    # ========================================================
    # Validation (unchanged)
    # ========================================================
    def validation(self, it):
        average_loss = {'Classifier': 0.0}
        running_loss = {'Classifier': 0.0}
        total_samples = {'Classifier': 0}

        classification_performance = {'Classifier': {
            'Accuracy': 0.0,
            'F1_Score_Macro': 0.0,
            'F1_Score_Weighted': 0.0
        }}

        target_list = {'Classifier': []}
        predictions_list = {'Classifier': []}

        softmax = nn.Softmax(dim=1)

        self.ClassifierHead.eval()
        self.ProjectionHead.eval()
        self.Encoder.eval()

        with torch.no_grad():
            for samples, labels, person in self.validation_dataloader:
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                if len(samples.shape) == 2:
                    samples = samples.unsqueeze(0)
                    labels = labels.unsqueeze(0)

                embeddings = self.Encoder(samples)
                classification = self.ClassifierHead(embeddings)
                # Here, we can use the original projection head loss or the meta contrastive loss.
                loss_contrastive = self.weighted_supervised_contrastive_loss(embeddings, labels)
                loss_classification = self.criterion_classifier(classification, labels)
                loss = loss_classification + loss_contrastive

                running_loss['Classifier'] += loss.item()
                target_list['Classifier'].append(labels.detach().cpu().numpy())
                predictions_list['Classifier'].append(torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())
                total_samples['Classifier'] += labels.shape[0]

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                              labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                                 labels=labels_unique,
                                                                                 average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']
        return classification_performance, average_loss

    # ========================================================
    # Saving and Training Methods (with meta-update integrated)
    # ========================================================
    def save_model(self, model, name, paths):
        if not os.path.exists(paths):
            os.makedirs(paths)
            print(f'Directory {paths} created')
        else:
            print(f'Directory {paths} already exists')
        torch.save(model, name)

    def train(self):
        print("Training starts")
        if self.wanbd:
            wandb.init(project='InterpersonContrastive',
                       entity='aiforlife',
                       name=f"{self.model_name}_Experiment_{self.experiment}_Seed_{self.seed}_TRainsize_{self.trainsize}")

        for e in range(self.epochs):
            print(f"Epoch {e}")
            classification_metrics, loss = self.train_one_epoch()
            if self.wanbd:
                wandb.log({"Epoch": int(e),
                           "Loss_Train": loss,
                           "Accuracy_Train": classification_metrics['Classifier']['Accuracy'],
                           "F1_Score_Macro_Train": classification_metrics['Classifier']['F1_Score_Macro'],
                           "F1_Score_Weighted_Train": classification_metrics['Classifier']['F1_Score_Weighted']})
            if e % 5 == 0:
                print("Training Metrics:", classification_metrics)
                classification_metrics_val, loss_val = self.validation(e)
                print("Validation Metrics:", classification_metrics_val)
                if self.wanbd:
                    wandb.log({"Epoch": int(e),
                               "Loss_Validation": loss_val,
                               "Accuracy_Validation": classification_metrics_val['Classifier']['Accuracy'],
                               "F1_Score_Macro_Validation": classification_metrics_val['Classifier']['F1_Score_Macro'],
                               "F1_Score_Weighted_Validation": classification_metrics_val['Classifier']['F1_Score_Weighted']})
            # --- META UPDATE for WeightNet using a validation batch ---
            self.meta_update()

        if self.wanbd:
            wandb.finish()

        print("Training finished")
        path_models = os.path.join(self.path, f'models/{args.dataset}/InterpersonContrastive/{self.experiment}/{self.seed}/{self.id}/')
        name_encoder = os.path.join(path_models, "encoder.pt")
        name_classifier = os.path.join(path_models, "classifier.pt")
        print(f"Saving models in {path_models}")
        self.save_model(self.Encoder, name_encoder, path_models)
        self.save_model(self.ClassifierHead, name_classifier, path_models)


def Tester(MODELS, DATALOADER, args):

    Encoder = MODELS['Encoder']
    ClassifierHead = MODELS['ClassifierHead']
    TestDataloader = DATALOADER['Test']

    average_loss = {'Classifier': 0.0}
    running_loss = {'Classifier': 0.0}
    total_samples = {'Classifier': 0}

    classification_performance = {'Classifier': {
        'Accuracy': 0.0,
        'F1_Score_Macro': 0.0,
        'F1_Score_Weighted': 0.0
    }}

    target_list = {'Classifier': []}
    predictions_list = {'Classifier': []}

    softmax = nn.Softmax(dim=1)

    ClassifierHead.eval()
    Encoder.eval()

    with torch.no_grad():
        for samples, labels, person in TestDataloader:
            ##We shift data to the device
            samples = torch.unsqueeze(samples, 1).float().to(args.device)
            labels = labels.long().to(args.device)
            if len(samples.shape) == 2:
                ##There are some cases in which the last batch is 1 and this creates some problems on the training loop
                torch.unsqueeze(samples, 0)
                torch.unsqueeze(labels, 0)
                ##We get the model results
            ##We get the model results
            embeddings = Encoder(samples)
            classification = ClassifierHead(embeddings)

            ##We get the target and the predeictions
            target_list['Classifier'].append(labels.detach().cpu().numpy())
            predictions_list['Classifier'].append(
                torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())

            # ##We get the running_accuracy
            # running_accuracy['Classifier'] += len(torch.argmax(softmax(classification), dim=1) == labels)

            ##We get the total number of samples per epoch
            total_samples['Classifier'] += labels.shape[0]

    y_true = np.concatenate(target_list['Classifier'])
    y_predictions = np.concatenate(predictions_list['Classifier'])
    labels_unique = np.unique(y_true)

    classification_performance['Classifier']['F1_Score_Macro'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                          labels=labels_unique, average='macro')
    classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(y_true=y_true, y_pred=y_predictions,
                                                                             labels=labels_unique,
                                                                             average='weighted')
    classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
    return classification_performance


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


class WeightNet(nn.Module):
    """
    A small MLP that learns to output a weight for a pair of embeddings.
    The idea is that the WeightNet will learn to assign higher weights
    to pairs that help reduce inter-person variability.
    """
    def __init__(self, embed_dim, hidden_dim=32):
        super(WeightNet, self).__init__()
        self.fc1 = nn.Linear(embed_dim * 2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, z_i, z_j):
        # z_i and z_j are expected to be of shape [batch, embed_dim] (or [1, embed_dim] here)
        x = torch.cat([z_i, z_j], dim=-1)
        x = F.relu(self.fc1(x))
        # Using a sigmoid so the weight is in (0,1)
        w = torch.sigmoid(self.fc2(x))
        return w

if __name__ == '__main__':
    args = args_parse()

    MODELS = {
        'Encoder': HAR_CNN_BN(args.nsensor, args.nclass, args),
        'ProjectionHead': ProjectionHead(256, args),
        'ClassifierHead': ClassifierHead(128, args),
        'WeightNet': WeightNet(128)
    }

    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        'CriterionProjectioHead': NPairsLoss()
    }

    OPTIMIZER = {name: Adam(model.parameters(), lr = args.lr) for name, model in MODELS.items()}
    DATALOADERS = get_dataloader(args)


    Trainer = Trainer(DATALOADERS, CRITERION, MODELS, OPTIMIZER, args)
    Trainer.train()

    EncoderPath = DATA_PATH + f'models/{args.dataset}/InterpersonContrastive/{args.experiment}/{args.seed}/{args.id}/encoder.pt'
    ClassifierHeadPath = DATA_PATH + f'models/{args.dataset}/InterpersonContrastive/{args.experiment}/{args.seed}/{args.id}/classifier.pt'

    TRAINED_MODELS = {
    'Encoder': torch.load(EncoderPath),
    'ClassifierHead': torch.load(ClassifierHeadPath)
    }
    classification_performance= Tester(TRAINED_MODELS,DATALOADERS, args)

    print_results(classification_performance)
