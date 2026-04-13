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
from models.ClassifierHead import ClassifierHead
from models.cnn import HAR_CNN
from models.ProjectionHead import ProjectionHead
from models.AttentionBlock import SensorAttention
from utils.logger import Logger
from utils.functions import get_dataloader, EarlyStopping
import itertools
import torch.nn.utils.prune as prune
from pytorch_metric_learning.losses import NPairsLoss, SupConLoss, NTXentLoss, IntraPairVarianceLoss
from torch.nn.functional import cosine_similarity
import matplotlib.pyplot as plt
from utils.functions import get_dataloader_LOSO_Evaluations, get_dataloader,load_dataloaders_from_hdf5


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
        }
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
    window = {'PAMAP2': 256, 'MHEALTH': 256, 'REALDISP': 256, 'DSADS': 256}
    nsensor = {'PAMAP2': 3, 'MHEALTH': 2, 'REALDISP': 9, 'DSADS': 5}
    nsignal = {'PAMAP2': 6, 'MHEALTH': 6, 'REALDISP': 6, 'DSADS': 6}
    nclass = {'PAMAP2': 12, 'MHEALTH': 12, 'REALDISP': 33, 'DSADS': 19}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args


def soft_vote(y_pred_list_prob):
    """
    Given a list of prediction probability tensors from different sensor branches,
    compute the ensemble prediction by averaging the probabilities and taking argmax.
    """
    avg_prob = torch.mean(torch.stack(y_pred_list_prob), dim=0)
    ensemble_pred = torch.argmax(avg_prob, dim=1)
    return ensemble_pred


def load_models_from_path(path, nsensors, args):
    """
    Loads the models (the sensor-specific encoders, plus the multisensor head and attention block)
    from the checkpoint path.
    Assumes each model is stored in a file named "<model_key>.pth" in the directory.
    """
    models = {}
    # Load sensor-specific encoders
    for i in range(nsensors):
        encoder_key = f"Encoder{i}"
        checkpoint_file = os.path.join(path, encoder_key + ".pt")
        if os.path.exists(checkpoint_file):
            encoder = torch.load(checkpoint_file, map_location=args.device)
            log(f"Loaded {encoder_key} from {checkpoint_file}")
        else:
            log(f"Checkpoint {checkpoint_file} not found.", level="WARNING")
        models[encoder_key] = encoder.to(args.device)

        classifier_key = f'ClassifierHead{i}'
        checkpoint_file = os.path.join(path, classifier_key + ".pt")
        if os.path.exists(checkpoint_file):
            encoder = torch.load(checkpoint_file, map_location=args.device)
            log(f"Loaded {classifier_key} from {checkpoint_file}")
        else:
            log(f"Checkpoint {checkpoint_file} not found.", level="WARNING")
        models[classifier_key] = encoder.to(args.device)
    CommonEncoderKey = f'CommonEncoder0'
    checkpoint_file = os.path.join(path, CommonEncoderKey + ".pt")
    if os.path.exists(checkpoint_file):
        encoder = torch.load(checkpoint_file, map_location=args.device)
        log(f"Loaded {CommonEncoderKey} from {checkpoint_file}")
    else:
        log(f"Checkpoint {checkpoint_file} not found.", level="WARNING")
    models[CommonEncoderKey] = encoder.to(args.device)

    return models


def tester(models, dataloader, device, sensor_index, criterions, participant_filter=None):
    """
    Evaluation function that loops over the dataloader and computes
    performance metrics for each sensor branch as well as the fused
    MultiSensorHead0 predictions.
    
    Args:
      models (dict): Dictionary of loaded models. Must contain sensor–specific encoders,
                     per–sensor classifier heads, MultiSensorHead0, and SensorAttention0.
      dataloader (dict): Dictionary with a 'Test' dataloader.
      device (str): Device string (e.g., 'cuda:0').
      sensor_index (dict): Dictionary mapping sensor names to indices.
      criterions (dict): Dictionary of loss functions.
      participant_filter (int, optional): If specified, only evaluate samples for this participant.
      
    Returns:
      classification_performance (dict): Dictionary of per-branch and fused (MultiSensorHead0) metrics.
    """
    # Initialize containers for per-branch metrics.
    classification_performance = {
        key: {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
        for key in models if "ClassifierHead" in key
    }
    # Containers for fused predictions (MultiSensorHead0).
    classification_performance["MultiSensorHead0"] = {'Accuracy': 0.0, 'F1_Score_Macro': 0.0, 'F1_Score_Weighted': 0.0}
    
    target_list = {key: [] for key in models if "ClassifierHead" in key}
    predictions_list = {key: [] for key in models if "ClassifierHead" in key}
    predictions_prob_list = {key: [] for key in models if "ClassifierHead" in key}
    
    # Containers for fused (multi–sensor) predictions.
    fused_targets = []
    fused_predictions = []
    fused_predictions_prob = []
    
    softmax = nn.Softmax(dim=1)
    
    # Set all models to evaluation mode.
    for m in models.values():
        m.eval()
    
    with torch.no_grad():
        for samples, labels in dataloader['Test']:
            # # Filter by participant if needed.
            # if participant_filter is not None:
            #     if not (person == participant_filter or (hasattr(person, '__iter__') and participant_filter in person)):
            #         continue
            
            # Move data to device.
            samples = torch.unsqueeze(samples, 1).float().to(device)
            labels = labels.long().to(device)
            if len(samples.shape) == 2:
                samples = torch.unsqueeze(samples, 0)
                labels = torch.unsqueeze(labels, 0)
            
            batch_sensor_embeddings = []  # For fused model.
            
            # Process each sensor branch.
            for id, (sensor, sensor_idx) in enumerate(sensor_index.items()):
                if sensor == "NSensors":
                    continue

                
                # Extract sensor-specific samples.
                sensor_samples = samples[:, :, sensor_idx, :].clone()
                sensor_labels = labels.clone()
                
                # Retrieve corresponding encoder and classifier head.
                GeneralEnocderKey = f"CommonEncoder0"
                encoder_key = f"Encoder{id}"
                classifier_key = f"ClassifierHead{id}"
                if encoder_key not in models.keys() or classifier_key not in models.keys() or GeneralEnocderKey not in models.keys():
                    continue
            
                encoder = models[encoder_key]
                classifier_head = models[classifier_key]
                GeneralEncoderHead = models[GeneralEnocderKey]
                
                # Compute embeddings.
                GeneralEmbeddings,FEATURES = GeneralEncoderHead(sensor_samples)
                embeddings = encoder(GeneralEmbeddings,FEATURES)
                # Save embeddings for fusion.
                batch_sensor_embeddings.append(embeddings)  # Add sensor dimension.
                
                # Compute per–branch classifier outputs.
                class_out = classifier_head(embeddings)
                
                # Collect predictions.
                branch_key = classifier_key
                target_list[branch_key].append(sensor_labels.detach().cpu().numpy())
                predictions = torch.argmax(softmax(class_out), dim=1)
                predictions_list[branch_key].append(predictions.detach().cpu().numpy())
                predictions_prob_list[branch_key].append(class_out.detach().cpu().numpy())
            
            # # --- Fused (MultiSensorHead0) Evaluation ---
            # if "MultiSensorHead0" in models.keys():
            #     # Stack the sensor embeddings along a new dimension.
            #     # Each element in batch_sensor_embeddings should be of shape (batch_size, embedding_dim)
            #     # After stacking: sensor_emb_tensor shape = (batch_size, num_sensors, embedding_dim)
            #     sensor_emb_tensor = torch.stack(batch_sensor_embeddings, dim=1)
            #     print("Hello")
            #     print(sensor_emb_tensor.shape)
                
            #     # # Fuse embeddings using the attention block.
            #     # attention_block = models["SensorAttention0"]
            #     # fused_embedding,_ = attention_block(torch.squeeze(sensor_emb_tensor))
                
            #     # Pass the fused embedding through the multi-sensor head.
            #     multi_sensor_head = models["MultiSensorHead0"]
            #     fused_out = multi_sensor_head(sensor_emb_tensor)

                
            #     # Collect fused predictions.
            #     fused_targets.append(labels.detach().cpu().numpy())
            #     fused_pred = torch.argmax(softmax(fused_out), dim=1)
            #     fused_predictions.append(fused_pred.detach().cpu().numpy())
            #     fused_predictions_prob.append(softmax(fused_out).detach().cpu().numpy())
    
    # Compute per-branch metrics.
    for id, (sensor, sensor_idx) in enumerate(sensor_index.items()):
        if sensor == "NSensors":
            continue
        branch_key = f"ClassifierHead{id}"
        if branch_key not in target_list or len(target_list[branch_key]) == 0:
            continue
        y_true = np.concatenate(target_list[branch_key])
        y_pred = np.concatenate(predictions_list[branch_key])
        labels_unique = np.unique(y_true)
        classification_performance[branch_key]['F1_Score_Macro'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='macro'
        )
        classification_performance[branch_key]['F1_Score_Weighted'] = f1_score(
            y_true=y_true, y_pred=y_pred, labels=labels_unique, average='weighted'
        )
        classification_performance[branch_key]['Accuracy'] = accuracy_score(
            y_true=y_true, y_pred=y_pred
        )
    
    # Compute ensemble soft-voting performance across sensor branches.
    y_pred_list_prob = []
    for id, (sensor, sensor_idx) in enumerate(sensor_index.items()):
        if sensor == "NSensors":
            continue
        branch_key = f"ClassifierHead{id}"
        if branch_key in predictions_prob_list and len(predictions_prob_list[branch_key]) > 0:
            y_pred_list_prob.append(torch.tensor(np.concatenate(predictions_prob_list[branch_key])))
    if y_pred_list_prob:
        print(torch.stack(y_pred_list_prob).shape)
        avg_prob = torch.mean(torch.stack(y_pred_list_prob), dim=0)
        ensemble_pred = torch.argmax(softmax(avg_prob), dim=1).cpu().numpy()
        # Using the y_true from the last branch (assuming consistent labels).
        classification_ensemble = {
            'Accuracy': accuracy_score(y_true=y_true, y_pred=ensemble_pred),
            'F1_Score_Macro': f1_score(y_true=y_true, y_pred=ensemble_pred, labels=labels_unique, average='macro'),
            'F1_Score_Weighted': f1_score(y_true=y_true, y_pred=ensemble_pred, labels=labels_unique, average='weighted')
        }
        classification_performance['Ensemble'] = classification_ensemble
        print("Ensemble (soft vote) performance:", classification_ensemble)
    else:
        print("No predictions available for ensemble voting.")
    
    print("Per-branch performance:")
    print(json.dumps(classification_performance, indent=2))
    
    return classification_performance

def format_metric(value):
    """Helper function to format metric values with three decimals."""
    return f"{value:.3f}" if isinstance(value, (int, float)) else "N/A"



# Function to apply pruning to all Conv2d layers in the model
def apply_pruning(model, amount=0.3):
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            print(f"Applying structured pruning on layer: {name}")
            # Apply structured pruning: remove 30% of filters along the output channel dimension
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
    return model
# -----------------------------------------------------------------------------
# Main Evaluation Loop with LOSO for PAMAP2 and 3 Approaches
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    args = args_parse()
    dataset_sensors = _get_sensors_indices(args.dataset)
    nsensors = dataset_sensors.get('NSensors', None)
    if nsensors is None:
        raise ValueError("NSensors not defined for this dataset.")
    

    print(dataset_sensors)


    # For simplicity, we assume that the criteria (loss functions) are the same for all approaches.
    criterions = {
        'CriterionClassifierHead': nn.CrossEntropyLoss(),
        # 'CriterionProjectioHead': NPairsLoss(),  # Uncomment if you need contrastive loss
    }

    # For PAMAP2, perform LOSO evaluation over 8 participants.
    loso_results = {
        "UNISENSOR": collections.defaultdict(dict),
        "SUPERVISED": collections.defaultdict(dict),
        # "ACTIVITYBASED": {}
    }
    PARTICIPANTS = {'REALDISP': range(1,18),
                    'PAMAP2': range(1,9),
                    'MHEALTH':range(1,11),
                    'DSADS':range(1,9)}

    save_path = DATA_PATH + f'datasets/{args.dataset}/normal/Test/LOSOTest.h5'

    DATALOADERS = load_dataloaders_from_hdf5(save_path)
    print(DATALOADERS)
    
    


    for seed in range(0,3):
        for participant in PARTICIPANTS[args.dataset]:
            log(f"Evaluating for participant {participant}", stage="LOSO Evaluation")
            args.experiment = participant
            args.seed = seed
            dataloader = {'Test': DATALOADERS[f'{participant}']}

            PATH_UNISENSOR = os.path.join(args.root, f'models/{args.dataset}/InterpersonContrastive/CommonEncoder/{args.experiment}/{args.seed}/{args.id}/tmp/')
            models_unisensor = load_models_from_path(PATH_UNISENSOR, nsensors, args)
            pruned_model = apply_pruning(models_unisensor, amount=0.3)
            # Optionally, remove the pruning reparameterizations to finalize the pruned model
            for name, module in pruned_model.named_modules():
                if isinstance(module, nn.Conv2d):
                    prune.remove(module, 'weight')
            # models_activitybased = load_models_from_path(PATH_ACTIVITYBASED, nsensors, args)
            perf_uni = tester(pruned_model, dataloader, args.device, dataset_sensors, criterions, participant_filter=participant)
            # perf_sup = tester(models_supervised, dataloader, args.device, dataset_sensors, criterions, participant_filter=participant)
            # perf_act = tester(models_activitybased, dataloader, args.device, dataset_sensors, criterions, participant_filter=participant)

            loso_results["UNISENSOR"][participant][args.seed] = perf_uni
            # loso_results["SUPERVISED"][participant][args.seed] = perf_sup
            # loso_results["ACTIVITYBASED"][participant] = perf_act

        print("Final LOSO Evaluation Results:")
        # print(json.dumps(loso_results, indent=2))


# Build a list of rows
table_rows = []
for seed in range(0,3):
    for participant in PARTICIPANTS[args.dataset]:
        uni_value = loso_results["UNISENSOR"][participant][seed].get("Ensemble", "N/A")
        # sup_value = loso_results["SUPERVISED"][participant][seed].get("MultiSensorHead0", "N/A")
        # act_value = loso_results["ACTIVITYBASED"][participant].get("MultiSensorHead0", "N/A")
        # Make sure these values are numeric; otherwise, you might need to handle the "N/A" case.
        table_rows.append([
            str(participant) + f'- {seed}', 
            uni_value['F1_Score_Macro'], 
            # sup_value['F1_Score_Macro'],
            # act_value['F1_Score_Weighted']


        ])

# Extract values from the table rows into numpy arrays
uni_values = np.array([row[1] for row in table_rows])
# sup_values = np.array([row[1] for row in table_rows])
# act_values = np.array([row[3] for row in table_rows])

# Compute the means and standard deviations
uni_mean, uni_std = uni_values.mean(), uni_values.std()
# sup_mean, sup_std = sup_values.mean(), sup_values.std()
# act_mean, act_std = act_values.mean(), act_values.std()

# Append the average ± std row to the table
table_rows.append([
    "Average ± std", 
    f"{uni_mean:.3f} ± {uni_std:.3f}", 
    # f"{sup_mean:.3f} ± {sup_std:.3f}",
    # f"{act_mean:.3f} ± {act_std:.3f}"
])

# Create the table headers
table_headers = ["Participant", "Unisaensor_MultisensorHead0"]

# Print the table
print(tabulate(table_rows, headers=table_headers, tablefmt="github"))
# Build a table structure
# Build a table structure
# sensors = ["Sensor_0", "Sensor_1", "Sensor_2"]  # Example sensors, adjust as needed

# table_headers = ["Participant"] + [f"{sensor}\n(UNISENSOR vs SUPERVISED)" for sensor in sensors]
# table_rows = []

# for participant in range(1, 9):
#     row = [participant]
    
#     for sensor_id, sensor in enumerate(sensors):
#         class_key = f"ClassifierHead{sensor_id}"
        
#         uni_class = loso_results["UNISENSOR"][participant].get(class_key, {}).get("F1_Score_Macro", "N/A")
#         sup_class = loso_results["SUPERVISED"][participant].get(class_key, {}).get("F1_Score_Macro", "N/A")
        
#         diff = format_metric(float(uni_class) - float(sup_class)) if uni_class != "N/A" and sup_class != "N/A" else "N/A"
        
#         row.append(f"{format_metric(uni_class)} vs {format_metric(sup_class)} ({diff})")
    
#     table_rows.append(row)

# # Print the table
# print(tabulate(table_rows, headers=table_headers, tablefmt="github"))


# Define the sensor heads and metrics.
classifier_heads = ["ClassifierHead0", "ClassifierHead1", "ClassifierHead2"]
multi_metrics = ["F1_Score_Macro", "F1_Score_Weighted", "Accuracy"]

# Containers for the single sensor (classifier head) results.
f1_macro_values = {head: [] for head in classifier_heads}

# Container for the multisensor results (MultiSensorHead0).
multi_values = {metric: [] for metric in multi_metrics}

# Assume loso_results is a dictionary with structure:
# loso_results["UNISENSOR"][participant][seed] = performance dictionary
for participant in loso_results["UNISENSOR"]:
    for seed in loso_results["UNISENSOR"][participant]:
        perf = loso_results["UNISENSOR"][participant][seed]
        # For single sensor heads:
        for head in classifier_heads:
            f1_macro_values[head].append(perf[head]["F1_Score_Macro"])
        # For multisensor head:
        for metric in multi_metrics:
            multi_values[metric].append(perf["Ensemble"][metric])

# Compute mean and std for classifier heads (Single Sensor)
results_single = {}
for head in classifier_heads:
    arr = np.array(f1_macro_values[head])
    results_single[head] = (np.mean(arr), np.std(arr))

# Compute mean and std for multisensor metrics (All In)
results_multi = {}
for metric in multi_metrics:
    arr = np.array(multi_values[metric])
    results_multi[metric] = (np.mean(arr), np.std(arr))

# Create LaTeX representation for the Single Sensor table.
latex_single = (
    "\\textbf{Method} & \\textbf{F1 (S0)} & \\textbf{F1 (S1)} & \\textbf{F1 (S2)} \\\\\n"
    "\\hline\n"
    "Single Sensor"
)
for head in classifier_heads:
    mean_val, std_val = results_single[head]
    latex_single += f" & {mean_val:.4f} $\\pm$ {std_val:.4f}"
latex_single += " \\\\\n"

# Create LaTeX representation for the All In table.
latex_allin = (
    "\\textbf{Method} & \\textbf{F1 Macro} & \\textbf{F1 Weighted} & \\textbf{Accuracy} \\\\\n"
    "\\hline\n"
    "All In"
)
for metric in multi_metrics:
    mean_val, std_val = results_multi[metric]
    latex_allin += f" & {mean_val:.4f} $\\pm$ {std_val:.4f}"
latex_allin += " \\\\\n\\hline\\hline"

# Print out the LaTeX tables:
print("LaTeX representation for Single Sensor table:")
print(latex_single)
print("\nLaTeX representation for All In table:")
print(latex_allin)


metrics = ["Accuracy", "F1_Score_Macro", "F1_Score_Weighted"]

sensor_values = {head: {m: [] for m in metrics} for head in classifier_heads}

for participant in loso_results["UNISENSOR"]:
    for seed in loso_results["UNISENSOR"][participant]:
        perf = loso_results["UNISENSOR"][participant][seed]
        for head in classifier_heads:
            # Collect each metric
            sensor_values[head]["Accuracy"].append(perf[head]["Accuracy"])
            sensor_values[head]["F1_Score_Macro"].append(perf[head]["F1_Score_Macro"])
            sensor_values[head]["F1_Score_Weighted"].append(perf[head]["F1_Score_Weighted"])

# ------------------------------------------------------------------------
# 2. Compute mean and std for each sensor (head) and each metric
# ------------------------------------------------------------------------
sensor_stats = {head: {} for head in classifier_heads}

for head in classifier_heads:
    for m in metrics:
        arr = np.array(sensor_values[head][m])
        mean_val = np.mean(arr)
        std_val = np.std(arr)
        sensor_stats[head][m] = (mean_val, std_val)

# ------------------------------------------------------------------------
# 3. Generate LaTeX table code
# ------------------------------------------------------------------------
def generate_single_sensor_latex_table(sensor_stats, heads, metrics, metric_labels):
    """
    Returns a string containing the LaTeX code for a table.
    Rows = metrics (Accuracy, F1 Weighted, F1 Macro)
    Columns = sensors/heads
    """
    
    # Build the header: "l" for the first column (row names), then "c" for each sensor
    table_header = "\\begin{table}[ht]\n\\centering\n\\begin{tabular}{l" + "c" * len(heads) + "}\n\\hline\n"
    
    # Column names
    # e.g.,  & Sensor S0 & Sensor S1 & Sensor S2
    sensor_header = " & " + " & ".join([f"Sensor {h}" for h in heads]) + " \\\\ \\hline\n"
    
    # Build rows
    rows = ""
    for m in metrics:
        row_label = metric_labels.get(m, m)  # e.g., "Accuracy" or "F1 Macro"
        rows += f"{row_label}"
        for head in heads:
            mean_val, std_val = sensor_stats[head][m]
            rows += f" & {mean_val:.4f} $\\pm$ {std_val:.4f}"
        rows += " \\\\\n"
    
    # Close table
    table_footer = "\\hline\n\\end{tabular}\n\\caption{Your caption here}\n\\label{tab:your_label}\n\\end{table}"
    
    # Combine all parts
    latex_table = table_header + sensor_header + rows + table_footer
    return latex_table
metric_labels = {
    "Accuracy": "Acc",
    "F1_Score_Macro": "F1M",
    "F1_Score_Weighted": "F1W"
}
latex_code = generate_single_sensor_latex_table(sensor_stats, classifier_heads, metrics, metric_labels)

print("LaTeX Table:")
print(latex_code)