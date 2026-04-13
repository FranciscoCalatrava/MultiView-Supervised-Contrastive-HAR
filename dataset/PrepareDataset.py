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
import os
import numpy as np
import pandas as pd
import torch
import yaml
import h5py
import random
import argparse
from dataset.PAMAP2 import PAMAP2
from dataset.MHEALTH import MHEALTH
from dataset.REALDISP import REALDISP
from dataset.DSADS import DSADS
from dataset.OPPORTUNITY import OPPORTUNITY

def set_random_seed(seed):
    """
    Initialize all the random seeds to a specific number.

    Args:
    seed (int): The seed number to initialize the random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f'Random seed set to {seed}')


def split_list_by_indices(original_list, size_of_part1):
    # Generate a list of indices from 0 to the length of the original list
    indices = list(range(len(original_list)))

    # Shuffle the indices to randomize them
    random.shuffle(indices)

    # Get indices for part1 and part2
    part1_indices = indices[:size_of_part1]
    part2_indices = indices[size_of_part1:]

    # Map these indices back to the original list
    part1 = [original_list[index] for index in part1_indices]
    part2 = [original_list[index] for index in part2_indices]

    return part1, part2


def get_dataset(dataset_name, experiment, current_dir, args):
    dataset_classes = {

        'PAMAP2':      PAMAP2(train=experiment['train'], validation=experiment['validation'], test=experiment['test'],current_directory=current_dir),
        'MHEALTH':     MHEALTH(train=experiment['train'], validation=experiment['validation'], test=experiment['test'],current_directory=current_dir),
        'REALDISP':    REALDISP(train=experiment['train'], validation=experiment['validation'], test=experiment['test'], current_directory=current_dir),
        'DSADS':       DSADS(train=experiment['train'], validation=experiment['validation'], test=experiment['test'],current_directory=current_dir),
        'OPPORTUNITY': OPPORTUNITY(train=experiment['train'], validation=experiment['validation'], test=experiment['test'],current_directory=current_dir)
        
        }

    dataset_class = dataset_classes.get(dataset_name)

    if dataset_class:
        return dataset_class
    else:
        raise ValueError(f"No class defined for {dataset_name}")


def get_data(dataset_class):
    if dataset_class == None:
        raise ValueError(f"Empty dataset class")
    else:
        dataset_class.get_datasets()
        dataset_class.preprocessing()
        dataset_class.normalize()
        dataset_class.data_segmentation()
        dataset_class.prepare_dataset()

        train = [(a[0], a[1], a[2]) for a in dataset_class.training_final]
        validation = [(a[0], a[1], a[2]) for a in dataset_class.validation_final]
        test = [(a[0], a[1], a[2]) for a in dataset_class.testing_final]

        print(f"The length of the data is {len(train)}")
        return {"train": train, "validation": validation, "test": test}


def save_data(paths, dataset, type, args):
    if not os.path.exists(paths):
        # Create the directory
        os.makedirs(paths)
        print(f'Directory {paths} created')
    else:
        print(f'Directory {paths} already exists')
    for a in dataset.keys():
        if args.dataset == 'REALDISP':
            if a == 'test':
                new = a + '_' + args.TypeTest
            elif a == 'train':
                new = a + '_' + args.TypeTrain
            elif a == 'validation':
                new = a + '_' + args.TypeTrain
            new_path = os.path.join(paths, new)
        elif args.dataset == 'OPPORTUNITY':
            if a == 'test':
                new = a + '_' + args.TypeTest
            elif a == 'train':
                new = a + '_' + args.TypeTrain
            elif a == 'validation':
                new = a + '_' + args.TypeTrain
            new_path = os.path.join(paths, new)
        
        else:
            new_path = os.path.join(paths, a)
        print(f"Saving {new_path}")
        # np.save(new_path, dataset[a], allow_pickle=True)
        # Save the list using h5py

        # print(dataset['train'][0][0])
        if type == 0:
            with h5py.File(new_path + '.h5', 'w') as hf:
                for i, (data, activity_label, person_label) in enumerate(dataset[a]):
                    grp = hf.create_group(f'item_{i}')
                    grp.create_dataset('data', data=data,dtype='float64')
                    grp.create_dataset('activity_label', data=activity_label)
                    grp.create_dataset('person_label', data=person_label)
        elif type == 1:
            aux = []
            with h5py.File(new_path + '.h5', 'w') as hf:
                for i, (data, disc_label) in enumerate(dataset[a]):
                    aux.append(disc_label)
                    grp = hf.create_group(f'item_{i}')
                    grp.create_dataset('data_0', data=data[0])
                    grp.create_dataset('data_1', data=data[1])
                    grp.create_dataset('disc_label', data=disc_label)

            print(np.unique(aux))

def test_h5py_data(reloaded_items, original_dataset):
    """
    original_dataset is the same list/tuple structure used to create the HDF5 file.
    We'll compare each item to ensure no changes occurred.
    """
    # We'll assume original_dataset is also in the form of a list of (data, activity_label, person_label).
    # For example: dataset[a]
    

    
    # They should have the same length
    if len(original_dataset) != len(reloaded_items):
        print(f"Mismatch in number of items: original={len(original_dataset)}, reloaded={len(reloaded_items)}")
    
    # Compare element by element
    for i, ((orig_data, orig_activity, orig_person),
            (loaded_data, loaded_activity, loaded_person)) in enumerate(zip(original_dataset, reloaded_items)):
        
        # Compare shapes and numeric values for data
        if not np.array_equal(orig_data.shape, loaded_data.shape):
            print(f"Shape mismatch at index {i}: {orig_data.shape} vs {loaded_data.shape}")
        if not np.allclose(orig_data, loaded_data):
            print(f"Data mismatch at index {i} (numeric differences).")
        
        # Compare labels
        if orig_activity != loaded_activity:
            print(f"Activity label mismatch at index {i}: {orig_activity} vs {loaded_activity}")
        if orig_person != loaded_person:
            print(f"Person label mismatch at index {i}: {orig_person} vs {loaded_person}")
    
    print("Test complete. If there were no messages, the data matches perfectly.")
def compare_h5py_data(paths, original_data_tuples):
    import numpy as np
    import h5py
    new_path = os.path.join(paths, "validation.h5")

    with h5py.File(new_path, 'r') as hf:
        # We'll assume each 'item_i' in hf maps to original_data_tuples[i]
        for i, (orig_data, orig_activity, orig_person) in enumerate(original_data_tuples):
            grp = hf[f'item_{i}']
            loaded_data = grp['data'][:]
            loaded_activity = grp['activity_label'][()]
            loaded_person = grp['person_label'][()]

            # Compare shape
            if orig_data.shape != loaded_data.shape:
                print(f"[Mismatch] item_{i}: shape {orig_data.shape} vs {loaded_data.shape}")
                break
            
            # Compare numeric content
            if not np.allclose(orig_data, loaded_data, atol=1e-12, rtol=1e-12):
                # Print stats to see how different they are
                diff = np.abs(orig_data - loaded_data)
                print(f"[Mismatch] item_{i}: max diff={diff.max()}, mean diff={diff.mean()}")
                # Optionally inspect small slice
                print("Original first 5:", orig_data.ravel()[:100])
                print("Loaded   first 5:", loaded_data.ravel()[:100])
                break
            
            # Compare labels
            if orig_activity != loaded_activity:
                print(f"[Mismatch] item_{i}: activity_label {orig_activity} vs {loaded_activity}")
                break
            if orig_person != loaded_person:
                print(f"[Mismatch] item_{i}: person_label {orig_person} vs {loaded_person}")
                break
    print("Comparison done.")


def read_dataset_h5py(paths, dataset, type, args):
    new_path = os.path.join(paths, "validation.h5")
    items = []
    with h5py.File(new_path, 'r') as hf:
        for item_key in hf.keys():
            grp = hf[item_key]
            # Read data
            data = grp['data'][:]  # as np.array
            activity_label = grp['activity_label'][()]  # scalar or array
            person_label = grp['person_label'][()]      # scalar or array
            items.append((data, activity_label, person_label))
    return items
def read_distribution(dataset, experiment_number):
    # Read the YAML file
    with open('LOSO_DISTRIBUTIONS.yaml', 'r') as file:
        data = yaml.safe_load(file)

    try:
        # Load LOSO distributions (if needed for future use)
        with open('LOSO_DISTRIBUTIONS.yaml', "r") as f:
            LOSO_DISTRIBUTION = yaml.safe_load(f)
    except Exception as e:
        print(f"[ERROR] We failed loading the distribution file. Check if it exists")

    distribution = LOSO_DISTRIBUTION.get(dataset)[f'{experiment_number}']

    # Get the distribution for the given experiment numbe    # print(distribution)

    if distribution is None:
        print(f"No distribution found for experiment number {experiment_number}")
    else:
        print(f"Distribution for experiment {experiment_number}: {distribution}")

    return {'train': distribution.get('train'), 'validation': distribution.get('validation'), 'test': distribution.get('test')}


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--dataset', type=str, default='PAMAP2')
    parser.add_argument('--TypeTrain', type=str, default=None)
    parser.add_argument('--TypeTest', type=str, default=None)
    parser.add_argument('--root', type=str, default=DATA_PATH)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--experiment', type=int, default=0)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = args_parse()

    print(args)

    print("\n\n")
    print("------------------------------------------")
    print("We initialize the seed")
    print("------------------------------------------")

    set_random_seed(args.seed)

    current_dir = args.root
    data_prepared_dir = os.path.join(current_dir, f'datasets/{args.dataset}/prepared/{args.experiment}')

    paths = {'classification': os.path.join(data_prepared_dir, 'classification/')}

    distribution = read_distribution(args.dataset, args.experiment)

    print("\n\n")
    print("------------------------------------------")
    print("We construct the classification dataset")
    print("------------------------------------------")

    dataset_object = get_dataset(args.dataset, distribution, current_dir, args)
    classification_dataset = get_data(dataset_object)

    print("\n\n")
    print("------------------------------------------")
    print("We save the datasets\n")
    print(f'The path for the classification data is  ̣{paths["classification"]}')
    print("------------------------------------------")

    save_data(paths["classification"], classification_dataset, 0, args)
