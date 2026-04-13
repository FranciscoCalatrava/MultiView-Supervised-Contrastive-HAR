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
from models.ProjectionHead import ProjectionHead
from utils.functions import get_dataloader
import itertools
from pytorch_metric_learning.losses import NPairsLoss,SupConLoss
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


class Trainer():
    def __init__(self, Dataloaders, Criterion, Models, Optimazer, args):
        super(Trainer, self).__init__()

        self.train_dataloader = Dataloaders['Train']
        self.validation_dataloader = Dataloaders['Validation']

        self.Encoder = Models['Encoder'].to(args.device)
        self.ClassifierHead = Models['ClassifierHead'].to(args.device)
        self.ProjectionHead = Models['ProjectionHead'].to(args.device)

        self.criterion_classifier = Criterion['CriterionClassifierHead']
        self.optimizer_classifier = Optimazer['ClassifierHead']
        self.optimizer_projection_head = Optimazer['ProjectionHead']
        self.criterion_projection_head = Criterion['CriterionProjectioHead']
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


    def _get_pair(self, activity_labels, person_labels):
        pair1 = []  # Same person, same activity
        pair2 = []  # Different person, same activity
        pair3 = []  # Same person, different activity
        pair4 = []  # Different person, different activity

        # Loop over all unique unordered pairs (i, j) with i < j.
        for i, j in itertools.combinations(range(len(person_labels)), 2):
            same_person = person_labels[i] == person_labels[j]
            same_activity = activity_labels[i] == activity_labels[j]
            # print(same_person, same_activity)
            # sleep(1)

            if same_person and same_activity:
                pair1.append((i, j))
            elif (not same_person) and same_activity:
                pair2.append((i, j))
            elif same_person and (not same_activity):
                pair3.append((i, j))
            elif (not same_person) and (not same_activity):
                pair4.append((i, j))

        min_length = min(len(pair1), len(pair2), len(pair3), len(pair4))

        # Uniformly sample each pair to the minimum length
        sampled_pair1 = random.sample(pair1, min_length)
        sampled_pair2 = random.sample(pair2, min_length)
        sampled_pair3 = random.sample(pair3, min_length)
        sampled_pair4 = random.sample(pair4, min_length)

        return {
            'pair1': sampled_pair1,
            'pair2': sampled_pair2,
            'pair3': sampled_pair3,
            'pair4': sampled_pair4
        }

    def get_pair_embedding(self,pair, embeddings):
        """
        Given a pair (tuple) of indices (i, j), compute a single representation
        for that pair by averaging the two embeddings.

        Parameters:
          pair: Tuple (i, j) where i and j are indices into the embeddings tensor.
          embeddings: Tensor of shape (N, D).

        Returns:
          A tensor of shape (1, D) representing the averaged embedding.
        """
        i, j = pair
        # Compute the average of the two embeddings
        rep = (embeddings[i] + embeddings[j]) / 2.0
        return rep.unsqueeze(0)  # add a batch dimension

    def get_representations_for_pairs(self,pair_list, embeddings):
        """
        Given a list of pairs (each a tuple of indices), compute a tensor of representations.

        Parameters:
          pair_list: List of pairs, where each pair is a tuple (i, j).
          embeddings: Tensor of shape (N, D).

        Returns:
          A tensor of shape (n, D), where n is the number of pairs.
        """
        reps = []
        for pair in pair_list:
            rep = self.get_pair_embedding(pair, embeddings)
            reps.append(rep)
        return torch.cat(reps, dim=0) if reps else None

    def cosine_similarity_matrix(self,A, B, eps=1e-8):
        """
        Computes the cosine similarity matrix between two sets of embeddings.

        Parameters:
          A: Tensor of shape (n, D)
          B: Tensor of shape (m, D)
          eps: Small value to avoid division by zero.

        Returns:
          A tensor of shape (n, m) with cosine similarity scores.
        """
        A_norm = A / (A.norm(dim=1, keepdim=True) + eps)
        B_norm = B / (B.norm(dim=1, keepdim=True) + eps)
        return torch.mm(A_norm, B_norm.t())

    def save_similarity_heatmap(self,matrix, title, xlabel, ylabel, output_path):
        """
        Plots and saves a heatmap of the given similarity matrix.

        Parameters:
          matrix: The similarity matrix as a NumPy array.
          title: Title of the plot.
          xlabel: Label for the x-axis.
          ylabel: Label for the y-axis.
          output_path: File path where the plot will be saved.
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

    def save_cosine_similarity_matrices(self,embeddings, pairs_dict, output_dir, iteration):
        """
        Computes and saves cosine similarity heatmaps (using raw embeddings) for:
          - Positive pairs: Cartesian product between pairs in pairs_dict['pair1'] and pairs_dict['pair2'].
          - Negative pairs Group 1: Cartesian product between pairs in pairs_dict['pair1'] and pairs_dict['pair3'].
          - Negative pairs Group 2: Cartesian product between pairs in pairs_dict['pair2'] and pairs_dict['pair4'].

        Parameters:
          embeddings: Tensor of shape (N, D) containing raw embeddings.
          pairs_dict: Dictionary with keys 'pair1', 'pair2', 'pair3', and 'pair4'.
                      Each value is a list of pairs (tuples of indices).
          output_dir: Directory where heatmap images will be saved.
          iteration: Current iteration/epoch number (for file naming).
        """
        os.makedirs(output_dir, exist_ok=True)

        # --- Positive Pairs: Cartesian product between pairs_dict['pair1'] and pairs_dict['pair2'] ---
        positive_combinations = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair2']))
        # Optionally, sample a subset if the product is too large:
        # import random
        # positive_combinations = random.sample(positive_combinations, k=min(100, len(positive_combinations)))

        # Separate the combinations into two lists: one from pair1 and one from pair2.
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

        # --- Negative Pairs Group 1: Cartesian product between pairs_dict['pair1'] and pairs_dict['pair3'] ---
        neg_combinations_1 = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair3']))
        # Optionally, sample a subset:
        # neg_combinations_1 = random.sample(neg_combinations_1, k=min(100, len(neg_combinations_1)))

        neg_list1_a = [pair_a for (pair_a, pair_b) in neg_combinations_1]
        neg_list1_b = [pair_b for (pair_a, pair_b) in neg_combinations_1]

        reps_neg1_a = self.get_representations_for_pairs(neg_list1_a, embeddings)
        reps_neg1_b = self.get_representations_for_pairs(neg_list1_b, embeddings)

        if reps_neg1_a is not None and reps_neg1_b is not None:
            neg_sim_matrix_1 = self.cosine_similarity_matrix(reps_neg1_a, reps_neg1_b).detach().cpu().numpy()
            self.save_similarity_heatmap(
                neg_sim_matrix_1,
                title=f"Negative Pairs Group 1 (pair1 x pair3) - Iter {iteration}",
                xlabel="Pairs from pair3",
                ylabel="Pairs from pair1",
                output_path=os.path.join(output_dir, f"negative_sim_group1_iter_{iteration}.png")
            )

        # --- Negative Pairs Group 2: Cartesian product between pairs_dict['pair2'] and pairs_dict['pair4'] ---
        neg_combinations_2 = list(itertools.product(pairs_dict['pair2'], pairs_dict['pair4']))
        # Optionally, sample a subset:
        # neg_combinations_2 = random.sample(neg_combinations_2, k=min(100, len(neg_combinations_2)))

        neg_list2_a = [pair_a for (pair_a, pair_b) in neg_combinations_2]
        neg_list2_b = [pair_b for (pair_a, pair_b) in neg_combinations_2]

        reps_neg2_a = self.get_representations_for_pairs(neg_list2_a, embeddings)
        reps_neg2_b = self.get_representations_for_pairs(neg_list2_b, embeddings)

        if reps_neg2_a is not None and reps_neg2_b is not None:
            neg_sim_matrix_2 = self.cosine_similarity_matrix(reps_neg2_a, reps_neg2_b).detach().cpu().numpy()
            self.save_similarity_heatmap(
                neg_sim_matrix_2,
                title=f"Negative Pairs Group 2 (pair2 x pair4) - Iter {iteration}",
                xlabel="Pairs from pair4",
                ylabel="Pairs from pair2",
                output_path=os.path.join(output_dir, f"negative_sim_group2_iter_{iteration}.png")
            )
    def npairs_loss_explicit(self,anchor_reps, positive_reps, neg_anchor_reps, neg_reps, temperature=1.0):
        """
        Computes an N-pair loss with explicit negatives.

        For each positive pair (anchor, positive), the loss is:

            L_i = log( 1 + sum(exp((sim(a_i, n) - sim(a_i, p_i))/temperature)) )

        where the sum is taken over all negative pairs (n) that are associated with the anchor.

        Parameters:
          anchor_reps (Tensor): Shape (N, D) for N positive anchors.
          positive_reps (Tensor): Shape (N, D) for N corresponding positives.
          neg_anchor_reps (Tensor): Shape (M, D) for M negative anchors.
          neg_reps (Tensor): Shape (M, D) for M corresponding negative samples.
          temperature (float): Temperature parameter to scale the differences.

        Returns:
          loss (Tensor): Scalar loss.
        """
        # Compute cosine similarity for positive pairs (element-wise)
        pos_sim = F.cosine_similarity(anchor_reps, positive_reps, dim=1)  # shape: (N,)

        # For negatives, we compute similarity between each anchor from the positive pair and each negative sample.
        # We assume here that negatives come in pairs already, and that for each negative pair,
        # we treat the first element as the "anchor" (from pair1 or pair2) and the second as the negative.
        # If the negatives are computed separately, you can also compute the similarity for each negative pair.

        # For each positive anchor, compute similarities with all negatives.
        # Expand anchor_reps: (N, 1, D), neg_reps: (1, M, D) to get (N, M) similarities.
        neg_sim = F.cosine_similarity(anchor_reps.unsqueeze(1), neg_reps.unsqueeze(0), dim=2)  # shape: (N, M)

        # For each positive pair, subtract its similarity from each negative similarity.
        # pos_sim: (N, 1)
        diff = (neg_sim - pos_sim.unsqueeze(1)) / temperature  # shape: (N, M)

        # Compute loss for each positive pair.
        loss_per_anchor = torch.log1p(torch.sum(torch.exp(diff), dim=1))  # shape: (N,)

        return loss_per_anchor.mean()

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
            ##We shift data to the device
            samples = torch.unsqueeze(samples, 1).float().to(self.device)
            labels = labels.long().to(self.device)
            if len(samples.shape) == 2:
                ##There are some cases in which the last batch is 1 and this creates some problems on the training loop
                torch.unsqueeze(samples, 0)
                torch.unsqueeze(labels, 0)



            ##We get the model results
            embeddings = self.Encoder(samples)
            classification = self.ClassifierHead(embeddings.detach())

            pairs_dict = self._get_pair(activity_labels=labels, person_labels=person)
            i1, j1 = pairs_dict['pair1'][0]  # Take the first pair from pair1
            i2, j2 = pairs_dict['pair2'][0]  # First pair from pair2
            i3, j3 = pairs_dict['pair3'][0]  # First pair from pair3
            i4, j4 = pairs_dict['pair4'][0]  # First pair from pair4
            # ========= Positive Pairs =========
            # Create positive combinations from pairs_dict['pair1'] and pairs_dict['pair2']
            positive_combinations = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair2']))

            positive_embeds = []  # To hold embeddings from positive pairs
            positive_labels = []  # These will be assigned class 0

            for (pair_a, pair_b) in positive_combinations:
                # pair_a comes from pair1 and pair_b from pair2.
                (i_a, j_a) = pair_a
                (i_b, j_b) = pair_b

                # Compute two embeddings using the ProjectionHead.
                # Here, each embedding is computed from a concatenation of two feature vectors.
                rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),embeddings[j_a].unsqueeze(0)], dim=1))
                rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),embeddings[j_b].unsqueeze(0)], dim=1))
                positive_embeds.append(rep_a)
                positive_embeds.append(rep_b)

                # Both embeddings come from the positive group → label 0.
                positive_labels.append(torch.tensor([0], device=embeddings.device))
                positive_labels.append(torch.tensor([0], device=embeddings.device))

            # Stack positive embeddings and labels.
            positive_embeds = torch.cat(positive_embeds, dim=0)  # Shape: (N_pos, D)
            positive_labels = torch.cat(positive_labels, dim=0)  # Shape: (N_pos,)

            # ========= Negative Pairs Group 1 =========
            # Create negative combinations: Cartesian product between pairs_dict['pair1'] and pairs_dict['pair3']
            negative_combinations_1 = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair3']))

            neg1_embeds = []  # Embeddings from negative group 1
            neg1_labels = []  # These will be assigned class 1

            for (pair_a, pair_b) in negative_combinations_1:
                (i_a, j_a) = pair_a  # From pair1 (used as anchor)
                (i_b, j_b) = pair_b  # From pair3 (used as negative)

                rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),
                                                         embeddings[j_a].unsqueeze(0)], dim=1))
                rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),
                                                         embeddings[j_b].unsqueeze(0)], dim=1))
                neg1_embeds.append(rep_a)
                neg1_embeds.append(rep_b)

                # Assign class 1 to these embeddings.
                neg1_labels.append(torch.tensor([1], device=embeddings.device))
                neg1_labels.append(torch.tensor([1], device=embeddings.device))

            if neg1_embeds:
                neg1_embeds = torch.cat(neg1_embeds, dim=0)
                neg1_labels = torch.cat(neg1_labels, dim=0)
            else:
                raise ValueError("No negative pairs were found in group 1.")

            # ========= Negative Pairs Group 2 =========
            # Create negative combinations: Cartesian product between pairs_dict['pair2'] and pairs_dict['pair4']
            negative_combinations_2 = list(itertools.product(pairs_dict['pair2'], pairs_dict['pair4']))

            neg2_embeds = []  # Embeddings from negative group 2
            neg2_labels = []  # These will be assigned class 3 (if you prefer contiguous labels, remap 3→2)

            for (pair_a, pair_b) in negative_combinations_2:
                (i_a, j_a) = pair_a  # From pair2 (used as anchor)
                (i_b, j_b) = pair_b  # From pair4 (used as negative)

                rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),
                                                         embeddings[j_a].unsqueeze(0)], dim=1))
                rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),
                                                         embeddings[j_b].unsqueeze(0)], dim=1))
                neg2_embeds.append(rep_a)
                neg2_embeds.append(rep_b)

                # Assign class 3 to these embeddings.
                neg2_labels.append(torch.tensor([3], device=embeddings.device))
                neg2_labels.append(torch.tensor([3], device=embeddings.device))

            if neg2_embeds:
                neg2_embeds = torch.cat(neg2_embeds, dim=0)
                neg2_labels = torch.cat(neg2_labels, dim=0)
            else:
                raise ValueError("No negative pairs were found in group 2.")

            # ========= Combine All Embeddings and Labels =========
            # Concatenate positive and negative embeddings together.
            all_embeddings = torch.cat([positive_embeds, neg1_embeds, neg2_embeds], dim=0)
            all_labels = torch.cat([positive_labels, neg1_labels, neg2_labels], dim=0)


            # Now, use the combined_embeddings and labels_contrastive to compute your contrastive loss:
            self.optimizer_classifier.zero_grad()
            self.optimizer_projection_head.zero_grad()
            self.optimizer_encoder.zero_grad()

            loss_classification = self.criterion_classifier(classification, labels)
            loss_contrastive = self.criterion_projection_head(all_embeddings, all_labels)
            loss = loss_classification + loss_contrastive

            loss.backward()
            self.optimizer_classifier.step()
            self.optimizer_projection_head.step()
            self.optimizer_encoder.step()

            ##We get the running loss
            running_loss['Classifier'] += loss.item()

            ##We get the target and the predeictions
            target_list['Classifier'].append(labels.detach().cpu().numpy())
            predictions_list['Classifier'].append(torch.argmax(softmax(classification), dim=1).detach().cpu().numpy())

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
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']
        # average_accuracy['Classifier'] = running_accuracy['Classifier']/total_samples['Classifier']
        return classification_performance, average_loss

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
                ##We shift data to the device
                samples = torch.unsqueeze(samples, 1).float().to(self.device)
                labels = labels.long().to(self.device)
                if len(samples.shape) == 2:
                    ##There are some cases in which the last batch is 1 and this creates some problems on the training loop
                    torch.unsqueeze(samples, 0)
                    torch.unsqueeze(labels, 0)
                    ##We get the model results
                ##We get the model results
                embeddings = self.Encoder(samples)
                classification = self.ClassifierHead(embeddings.detach())

                pairs_dict = self._get_pair(activity_labels=labels, person_labels=person)
                i1, j1 = pairs_dict['pair1'][0]  # Take the first pair from pair1
                i2, j2 = pairs_dict['pair2'][0]  # First pair from pair2
                i3, j3 = pairs_dict['pair3'][0]  # First pair from pair3
                i4, j4 = pairs_dict['pair4'][0]  # First pair from pair4


                self.save_cosine_similarity_matrices(embeddings, pairs_dict, output_dir='./checkpoints/', iteration = it)

                combined_reps = []  # List to collect the projection head outputs
                contrastive_labels = []  # List to collect corresponding labels

                # ========= Positive Pairs =========
                # Create positive combinations from pairs_dict['pair1'] and pairs_dict['pair2']
                positive_combinations = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair2']))

                positive_embeds = []  # To hold embeddings from positive pairs
                positive_labels = []  # These will be assigned class 0

                for (pair_a, pair_b) in positive_combinations:
                    # pair_a comes from pair1 and pair_b from pair2.
                    (i_a, j_a) = pair_a
                    (i_b, j_b) = pair_b

                    # Compute two embeddings using the ProjectionHead.
                    # Here, each embedding is computed from a concatenation of two feature vectors.
                    rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),
                                                             embeddings[j_a].unsqueeze(0)], dim=1))
                    rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),
                                                             embeddings[j_b].unsqueeze(0)], dim=1))
                    positive_embeds.append(rep_a)
                    positive_embeds.append(rep_b)

                    # Both embeddings come from the positive group → label 0.
                    positive_labels.append(torch.tensor([0], device=embeddings.device))
                    positive_labels.append(torch.tensor([0], device=embeddings.device))

                # Stack positive embeddings and labels.
                positive_embeds = torch.cat(positive_embeds, dim=0)  # Shape: (N_pos, D)
                positive_labels = torch.cat(positive_labels, dim=0)  # Shape: (N_pos,)

                # ========= Negative Pairs Group 1 =========
                # Create negative combinations: Cartesian product between pairs_dict['pair1'] and pairs_dict['pair3']
                negative_combinations_1 = list(itertools.product(pairs_dict['pair1'], pairs_dict['pair3']))

                neg1_embeds = []  # Embeddings from negative group 1
                neg1_labels = []  # These will be assigned class 1

                for (pair_a, pair_b) in negative_combinations_1:
                    (i_a, j_a) = pair_a  # From pair1 (used as anchor)
                    (i_b, j_b) = pair_b  # From pair3 (used as negative)

                    rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),
                                                             embeddings[j_a].unsqueeze(0)], dim=1))
                    rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),
                                                             embeddings[j_b].unsqueeze(0)], dim=1))
                    neg1_embeds.append(rep_a)
                    neg1_embeds.append(rep_b)

                    # Assign class 1 to these embeddings.
                    neg1_labels.append(torch.tensor([1], device=embeddings.device))
                    neg1_labels.append(torch.tensor([1], device=embeddings.device))

                if neg1_embeds:
                    neg1_embeds = torch.cat(neg1_embeds, dim=0)
                    neg1_labels = torch.cat(neg1_labels, dim=0)
                else:
                    raise ValueError("No negative pairs were found in group 1.")

                # ========= Negative Pairs Group 2 =========
                # Create negative combinations: Cartesian product between pairs_dict['pair2'] and pairs_dict['pair4']
                negative_combinations_2 = list(itertools.product(pairs_dict['pair2'], pairs_dict['pair4']))

                neg2_embeds = []  # Embeddings from negative group 2
                neg2_labels = []  # These will be assigned class 3 (if you prefer contiguous labels, remap 3→2)

                for (pair_a, pair_b) in negative_combinations_2:
                    (i_a, j_a) = pair_a  # From pair2 (used as anchor)
                    (i_b, j_b) = pair_b  # From pair4 (used as negative)

                    rep_a = self.ProjectionHead(torch.cat([embeddings[i_a].unsqueeze(0),
                                                             embeddings[j_a].unsqueeze(0)], dim=1))
                    rep_b = self.ProjectionHead(torch.cat([embeddings[i_b].unsqueeze(0),
                                                             embeddings[j_b].unsqueeze(0)], dim=1))
                    neg2_embeds.append(rep_a)
                    neg2_embeds.append(rep_b)

                    # Assign class 3 to these embeddings.
                    neg2_labels.append(torch.tensor([3], device=embeddings.device))
                    neg2_labels.append(torch.tensor([3], device=embeddings.device))

                if neg2_embeds:
                    neg2_embeds = torch.cat(neg2_embeds, dim=0)
                    neg2_labels = torch.cat(neg2_labels, dim=0)
                else:
                    raise ValueError("No negative pairs were found in group 2.")

                # ========= Combine All Embeddings and Labels =========
                # Concatenate positive and negative embeddings together.
                all_embeddings = torch.cat([positive_embeds, neg1_embeds, neg2_embeds], dim=0)
                all_labels = torch.cat([positive_labels, neg1_labels, neg2_labels], dim=0)



                loss_classification = self.criterion_classifier(classification, labels)
                loss_contrastive =  self.criterion_projection_head(all_embeddings, all_labels)
                loss = loss_classification + loss_contrastive


                ##We get the running loss
                running_loss['Classifier'] += loss.item()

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
        average_loss['Classifier'] = running_loss['Classifier'] / total_samples['Classifier']
        # average_accuracy['Classifier'] = running_accuracy['Classifier']/total_samples['Classifier']
        return classification_performance, average_loss

    def save_model(self, model, name, paths):
        if not os.path.exists(paths):
            # Create the directory
            os.makedirs(paths)
            print(f'Directory {paths} created')
        else:
            print(f'Directory {paths} already exists')
        torch.save(model, name)

    def train(self):

        log("Training starts", "Training")
        if self.wanbd == True:
            wandb.init(project='InterPersonContrastive',
                       entity='aiforlife',
                       name=f"{self.model_name}_Experiment_{self.experiment}_Seed_{self.seed}_TRainsize_{self.trainsize}",

                       )
        for e in range(self.epochs):
            print(e)
            classification_metrics, loss = self.train_one_epoch()
            if self.wanbd == True:
                wandb.log({"Epoch": int(e),
                           "Loss_Train": loss,
                           "Accuracy_Train": classification_metrics['Classifier']['Accuracy'],
                           "F1 Score_Macro_Train": classification_metrics['Classifier']['F1_Score_Macro'],
                           "F1_Score_Weighted_Train": classification_metrics['Classifier']['F1_Score_Weighted']})
            if e % 5 == 0:
                log("Training Metrics", metric=classification_metrics)
                classification_metrics, loss = self.validation(e)
                log("Validation Metrics", metric=classification_metrics)
                if self.wanbd == True:
                    wandb.log({"Epoch": int(e),
                               "Loss_Validation": loss,
                               "Accuracy_Validation": classification_metrics['Classifier']['Accuracy'],
                               "F1 Score_Macro_Validation": classification_metrics['Classifier']['F1_Score_Macro'],
                               "F1_Score_Weighted_Validation": classification_metrics['Classifier'][
                                   'F1_Score_Weighted']})

        if self.wanbd == True:
            wandb.finish()

        log("Training finished")

        path_models = self.path + f'models/{args.dataset}/InterpersonContrastive/{self.experiment}/{self.seed}/{self.id}/'
        name_encoder = path_models + "encoder"+ '.pt'
        name_classifier = path_models + "classifier" + '.pt'

        log(f"Saving models in {path_models}")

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




if __name__ == '__main__':
    args = args_parse()

    MODELS = {
        'Encoder': HAR_CNN(args.nsensor, args.nclass, args),
        'ProjectionHead': ProjectionHead(256, args),
        'ClassifierHead': ClassifierHead(128, args)
    }

    CRITERION = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        'CriterionProjectioHead': SupConLoss(temperature =1.0)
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
