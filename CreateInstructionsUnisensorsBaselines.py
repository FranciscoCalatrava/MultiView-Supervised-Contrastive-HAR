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


def args_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr',     type=float, default=1e-4)
    parser.add_argument('--epochs', type=int,   default=60)
    parser.add_argument('--device', type=str,   default='cuda:0')
    parser.add_argument('--dataset', type=str,   default='PAMAP2')
    parser.add_argument('--file', type=str,   default='CNNIJCAI2016')
    parser.add_argument('--experiment', type=int,   default=1)
    parser.add_argument('--model_name', type=str,   default='cnn')
    parser.add_argument('--root', type=str,   default=DATA_PATH)
    parser.add_argument('--seed',   type=int,   default=0)
    parser.add_argument('--id',     type=int,   default=0)
    parser.add_argument('--wandb',  type=bool,  default=True)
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

    window = {'PAMAP2' :256, 'MHEALTH' :128, 'REALDISP' :256, 'DSADS':256}
    nsensor = {'PAMAP2' :3, 'MHEALTH' :2, 'REALDISP' :9, 'DSADS':5}
    nsignal = {'PAMAP2' :6, 'MHEALTH' :6, 'REALDISP' :6, 'DSADS': 6}
    nclass = {'PAMAP2' :12, 'MHEALTH' :12, 'REALDISP' :33, 'DSADS': 19}

    args.window = window[args.dataset]
    args.nsignal = nsignal[args.dataset]
    args.nsensor = nsensor[args.dataset]
    args.nclass = nclass[args.dataset]

    return args



if __name__ == "__main__":
    args = args_parse()

    DATASET = {'REALDISP': range(1,18),
                    'PAMAP2': range(1,9),
                    'MHEALTH':range(1,11),
                    'DSADS':range(1,9)}


    SENSORS = {'REALDISP': range(0,9),
                    'PAMAP2': range(0,3),
                    'MHEALTH':range(0,2),
                    'DSADS':range(3,5)}
    THRESHOLDS = {'REALDISP': 7,
                    'PAMAP2': 8,
                    'MHEALTH':7,
                    'DSADS':8}

    counter = 0
    for seed in range(0,3):
        for experiment in DATASET[args.dataset]:
            for sensor in SENSORS[args.dataset]:
                if counter % THRESHOLDS[args.dataset] == 0 and counter!=0:
                    if args.file != "TinyHAR":
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/{args.file}.py --bs 32 --epoch 100 --dataset {args.dataset} --DataAugmentation --experiment {experiment} --seed {seed} --id 2 --sensorPosition {sensor};")
                        print("wait")
                    else:
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/{args.file}.py --bs 256 --epoch 150 --DataAugmentation --dataset {args.dataset} --experiment {experiment} --seed {seed} --id 2 --sensorPosition {sensor};")
                        print("wait")
                else:
                    if args.file != "TinyHAR":
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/{args.file}.py --bs 32 --epoch 100 --dataset {args.dataset} --DataAugmentation --experiment {experiment} --seed {seed} --id 2 --sensorPosition {sensor}&")
                    else:
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/{args.file}.py --bs 256 --epoch 150 --DataAugmentation --dataset {args.dataset} --experiment {experiment} --seed {seed} --id 2 --sensorPosition {sensor}&")
                counter +=1
    print("wait")

