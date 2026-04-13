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


from pytorch_metric_learning.distances import CosineSimilarity
from pytorch_metric_learning.reducers import AvgNonZeroReducer
from pytorch_metric_learning.utils import common_functions as c_f
from pytorch_metric_learning.utils import loss_and_miner_utils as lmu
from pytorch_metric_learning.losses import GenericPairLoss

# Adapted from https://github.com/HobbitLong/SupContrast with additional weighting.
class SupConLossModified(GenericPairLoss):
    def __init__(self, temperature=0.1, same_person_weight=1.0, diff_person_weight=5.0, **kwargs):
        """
        Initializes the SupConLoss.

        Parameters:
          temperature (float): Temperature scaling for the logits.
          same_person_weight (float): Weight to assign to positive pairs from the same person.
          diff_person_weight (float): Weight to assign to positive pairs from different persons.
          **kwargs: Other keyword arguments passed to the GenericPairLoss.
        """
        super().__init__(mat_based_loss=True, **kwargs)
        self.temperature = temperature
        self.same_person_weight = same_person_weight
        self.diff_person_weight = diff_person_weight
        self.add_to_recordable_attributes(list_of_names=["temperature"], is_stat=False)

    def get_labels_mask(self, labels):
        """
        Given a 1D tensor of labels, returns a binary mask of shape (N, N)
        where mask[i, j] = 1 if labels[i] == labels[j] and 0 otherwise.
        """
        device = labels.device
        labels = labels.unsqueeze(1)  # shape: (N, 1)
        mask = torch.eq(labels, labels.t()).float().to(device)
        return mask

    def _compute_weight_matrix(self, person_ids, pos_mask):
        """
        Given a tensor of person IDs (shape: (N,)) and a binary positive mask (shape: (N, N)),
        compute a weight matrix W (shape: (N, N)) such that for a positive pair (i, j):

            W[i, j] = same_person_weight   if person_ids[i] == person_ids[j]
                    = diff_person_weight    otherwise.

        Non-positive pairs (where pos_mask == 0) will remain zero.

        Parameters:
          person_ids (Tensor): shape (N,) with person IDs.
          pos_mask (Tensor): shape (N, N) binary mask indicating positive pairs.

        Returns:
          weight_matrix (Tensor): shape (N, N) with weights for positive pairs.
        """
        device = person_ids.device
        # Reshape person_ids to (N, 1) to compare all pairs.
        person_ids = person_ids.unsqueeze(1)  # shape: (N, 1)
        weight_matrix = torch.where(
            torch.eq(person_ids, person_ids.t()),
            torch.tensor(self.same_person_weight, device=device),
            torch.tensor(self.diff_person_weight, device=device)
        )
        # Zero out non-positive pairs.
        weight_matrix = weight_matrix * pos_mask
        return weight_matrix

    def _compute_loss(self, mat, pos_mask, neg_mask, weight_matrix=None):
        """
        Computes the supervised contrastive loss.

        If a weight_matrix is provided, the log probabilities for positive pairs are reweighted.

        Parameters:
          mat (Tensor): The similarity matrix between embeddings.
          pos_mask (Tensor): Binary mask (shape: (N, N)) for positive pairs.
          neg_mask (Tensor): Binary mask (shape: (N, N)) for negative pairs.
          weight_matrix (Tensor, optional): Weight matrix (shape: (N, N)) for positive pairs.
                                            If None, no reweighting is applied.

        Returns:
          A dict containing the per-sample losses.
        """
        if pos_mask.bool().any() and neg_mask.bool().any():
            # If not inverted, flip the sign.
            if not self.distance.is_inverted:
                mat = -mat
            mat = mat / self.temperature
            mat_max, _ = mat.max(dim=1, keepdim=True)
            mat = mat - mat_max.detach()  # for numerical stability

            denominator = lmu.logsumexp(
                mat, keep_mask=(pos_mask + neg_mask).bool(), add_one=False, dim=1
            )
            log_prob = mat - denominator

            if weight_matrix is not None:
                mean_log_prob_pos = (weight_matrix * log_prob).sum(dim=1) / (
                    weight_matrix.sum(dim=1) + c_f.small_val(mat.dtype)
                )
            else:
                mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / (
                    pos_mask.sum(dim=1) + c_f.small_val(mat.dtype)
                )

            return {
                "loss": {
                    "losses": -mean_log_prob_pos,
                    "indices": c_f.torch_arange_from_size(mat),
                    "reduction_type": "element",
                }
            }
        return self.zero_losses()

    def forward(self, embeddings, labels, ref_labels=None, person_ids=None):
        """
        Forward pass for the loss.

        Parameters:
          embeddings (Tensor): Embeddings for the batch.
          labels (Tensor): Activity labels (used to construct the positive mask).
          ref_labels: Ignored (kept for compatibility with the base class).
          person_ids (Tensor, optional): Person IDs for each sample.
                                         If provided, the loss will weight positive pairs
                                         based on whether the pair comes from the same person
                                         or from different persons.

        Returns:
          A dictionary with the computed loss.
        """
        # Compute the pairwise similarity matrix.
        mat = self.distance(embeddings, embeddings)
        # Construct positive mask from labels.
        pos_mask = self.get_labels_mask(labels)
        neg_mask = 1 - pos_mask

        if person_ids is not None:
            weight_matrix = self._compute_weight_matrix(person_ids, pos_mask)
        else:
            weight_matrix = None

        return self._compute_loss(mat, pos_mask, neg_mask, weight_matrix)

    def get_default_reducer(self):
        return AvgNonZeroReducer()

    def get_default_distance(self):
        return CosineSimilarity()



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

    window = {'PAMAP2' :256, 'MHEALTH' :256, 'REALDISP' :256, 'WHAR': 256}
    nsensor = {'PAMAP2' :18, 'MHEALTH' :15, 'REALDISP' :54}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33}

    args.window = window[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args

import os
import itertools
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
import wandb  # if you are using wandb for logging

class Trainer():
    def __init__(self, Dataloaders, Criterion, Models, Optimazer, args):
        super(Trainer, self).__init__()

        self.train_dataloader = Dataloaders['Train']
        self.validation_dataloader = Dataloaders['Validation']

        self.Encoder = Models['Encoder'].to(args.device)
        self.ClassifierHead = Models['ClassifierHead'].to(args.device)
        self.ProjectionHead = Models['ProjectionHead'].to(args.device)
        # In the naive approach we do not use an extra WeightNet.
        # Instead, we rely on fixed weights for same-person vs. different-person pairs.

        self.criterion_classifier = Criterion['CriterionClassifierHead']
        self.optimizer_classifier = Optimazer['ClassifierHead']
        self.optimizer_projection_head = Optimazer['ProjectionHead']
        self.criterion_projection_head = Criterion['CriterionProjectioHead']  # not used now
        self.optimizer_encoder = Optimazer['Encoder']

        self.epochs = args.epochs
        self.device = args.device
        self.path = args.root
        self.wanbd = args.wandb
        self.seed = args.seed
        self.id = args.id
        self.model_name = args.model
        self.experiment = args.experiment
        self.trainsize = args.trainsize

    # -------------------------------------------------------------------
    # Methods for Pair Sampling, Visualization, etc. (unchanged from before)
    # -------------------------------------------------------------------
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

        if pair1 and pair2 and pair3 and pair4:
            min_length = min(len(pair1), len(pair2), len(pair3), len(pair4))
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

        # Additional visualizations for negative pairs can be added similarly.

    # -------------------------------------------------------------------
    # Naive Weighted Supervised Contrastive Loss
    # -------------------------------------------------------------------
    def naive_weighted_supervised_contrastive_loss(self, embeddings, activity_labels, person_labels, temperature=0.5,
                                                     same_person_weight=1.0, diff_person_weight=2.0):
        """
        Computes a supervised contrastive loss in which positive pairs (same activity) are weighted differently
        based on whether they come from the same person or from different persons.

        This vectorized version uses numerical stabilization by subtracting the rowwise maximum.

        Parameters:
          embeddings (Tensor): shape (N, D)
          activity_labels (Tensor): shape (N,) with activity class labels.
          person_labels (Tensor): shape (N,) with person IDs.
          temperature (float): Temperature scaling for similarities.
          same_person_weight (float): Weight for positive pairs from the same person.
          diff_person_weight (float): Weight for positive pairs from different persons.

        Returns:
          loss (Tensor): The computed weighted contrastive loss.
        """
        batch_size = embeddings.size(0)
        device = embeddings.device

        # Compute cosine similarity matrix and scale by temperature.
        sim_matrix = torch.matmul(embeddings, embeddings.t()) / temperature

        # For numerical stability, subtract the maximum value in each row.
        sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - sim_max.detach()

        # Build the positive mask based on activity labels.
        # pos_mask[i, j] = 1 if i and j share the same activity; 0 otherwise.
        activity_labels = activity_labels.unsqueeze(1)  # (N, 1)
        pos_mask = torch.eq(activity_labels, activity_labels.t()).float().to(device)
        diag_mask = torch.eye(batch_size, device=device)
        pos_mask = pos_mask - diag_mask  # remove self-comparisons

        # Build the weight matrix based on person labels.
        # If samples come from the same person, assign same_person_weight, else diff_person_weight.
        person_labels = person_labels.unsqueeze(1)  # (N, 1)
        weight_matrix = torch.where(torch.eq(person_labels, person_labels.t()),
                                    torch.tensor(same_person_weight, device=device),
                                    torch.tensor(diff_person_weight, device=device))
        # We only need weights for positive pairs.
        weight_matrix = weight_matrix * pos_mask

        # Compute the denominator for each anchor.
        exp_sim = torch.exp(sim_matrix)
        # Zero out self-similarity to exclude it.
        exp_sim = exp_sim * (1 - diag_mask)
        denom = torch.sum(exp_sim, dim=1, keepdim=True)  # shape: (N, 1)

        # Compute log-probabilities for each pair: log(exp(sim)/denom)
        log_prob = sim_matrix - torch.log(denom + 1e-8)

        # Multiply log probabilities by the corresponding weight (only for positive pairs).
        weighted_log_prob = weight_matrix * log_prob

        # For each anchor, average the (negative) log-probability over positive pairs.
        pos_count = torch.sum(pos_mask, dim=1)  # Number of positives per anchor.
        loss_per_anchor = -torch.sum(weighted_log_prob, dim=1) / (pos_count + 1e-8)

        # Final loss is the average over all anchors.
        loss = torch.mean(loss_per_anchor)
        return loss

    # -------------------------------------------------------------------
    # Example N-pairs Loss (unchanged)
    # -------------------------------------------------------------------
    def npairs_loss_explicit(self, anchor_reps, positive_reps, neg_anchor_reps, neg_reps, temperature=1.0):
        pos_sim = F.cosine_similarity(anchor_reps, positive_reps, dim=1)
        neg_sim = F.cosine_similarity(anchor_reps.unsqueeze(1), neg_reps.unsqueeze(0), dim=2)
        diff = (neg_sim - pos_sim.unsqueeze(1)) / temperature
        loss_per_anchor = torch.log1p(torch.sum(torch.exp(diff), dim=1))
        return loss_per_anchor.mean()

    # -------------------------------------------------------------------
    # Training for One Epoch (using the naive weighted contrastive loss)
    # -------------------------------------------------------------------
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

        for samples, labels, person in self.train_dataloader:
            # Shift data to device.
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            person = person.long().to(self.device)

            # Handle potential shape issues (e.g., if batch size is 1)
            if len(samples.shape) == 2:
                samples = samples.unsqueeze(0)
                labels = labels.unsqueeze(0)
                person = person.unsqueeze(0)

            # Forward pass.
            embeddings = self.Encoder(samples)
            # Use detach() if you do not wish to propagate gradients from classification loss to the encoder.
            classification = self.ClassifierHead(embeddings)

            # Zero gradients.
            self.optimizer_classifier.zero_grad()
            self.optimizer_projection_head.zero_grad()
            self.optimizer_encoder.zero_grad()

            # Compute the naive weighted contrastive loss.
            loss_contrastive = self.criterion_projection_head(embeddings, labels, person)
            # Compute the classification loss.
            loss_classification = self.criterion_classifier(classification, labels)
            loss_contrastive = loss_contrastive["loss"]["losses"].mean()
            loss = loss_classification + loss_contrastive

            loss.backward()
            self.optimizer_classifier.step()
            self.optimizer_projection_head.step()
            self.optimizer_encoder.step()

            running_loss['Classifier'] += loss.item()
            total_samples['Classifier'] += labels.shape[0]

            target_list['Classifier'].append(labels.detach().cpu().numpy())
            predictions_list['Classifier'].append(torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_predictions, labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_predictions, labels=labels_unique, average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']

        return classification_performance, average_loss

    # -------------------------------------------------------------------
    # Validation (using the naive weighted contrastive loss)
    # -------------------------------------------------------------------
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
                person = person.long().to(self.device)

                if len(samples.shape) == 2:
                    samples = samples.unsqueeze(0)
                    labels = labels.unsqueeze(0)
                    person = person.unsqueeze(0)

                embeddings = self.Encoder(samples)
                classification = self.ClassifierHead(embeddings)
                loss_contrastive = self.criterion_projection_head(embeddings, labels, person)
                loss_classification = self.criterion_classifier(classification, labels)
                loss_contrastive = loss_contrastive["loss"]["losses"].mean()
                loss = loss_classification + loss_contrastive

                running_loss['Classifier'] += loss.item()
                target_list['Classifier'].append(labels.detach().cpu().numpy())
                predictions_list['Classifier'].append(torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())
                total_samples['Classifier'] += labels.shape[0]

        y_true = np.concatenate(target_list['Classifier'])
        y_predictions = np.concatenate(predictions_list['Classifier'])
        labels_unique = np.unique(y_true)

        classification_performance['Classifier']['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_predictions, labels=labels_unique, average='macro')
        classification_performance['Classifier']['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_predictions, labels=labels_unique, average='weighted')
        classification_performance['Classifier']['Accuracy'] = accuracy_score(y_true=y_true, y_pred=y_predictions)
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']

        return classification_performance, average_loss

    # -------------------------------------------------------------------
    # Saving and Training Methods
    # -------------------------------------------------------------------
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
        'CriterionProjectioHead': SupConLossModified(temperature = 0.5)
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
