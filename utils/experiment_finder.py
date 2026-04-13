import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect broken experiments by checking for missing Encoder.pt files."
    )
    parser.add_argument(
        "--datasets", nargs='+', required=True,
        help="List of dataset names to check"
    )
    parser.add_argument(
        "--methods", nargs='+', required=True,
        help="List of method names to check"
    )
    parser.add_argument(
        "--participants", nargs='+', required=True,
        help="List of participant identifiers to check"
    )
    parser.add_argument(
        "--seeds", nargs='+', required=True,
        help="List of seed values to check"
    )
    parser.add_argument(
        "--ids", nargs='+', required=True,
        help="List of experiment IDs to check"
    )
    parser.add_argument(
        "--position", nargs='+', required=True,
        help="List of experiment IDs to check"
    )
    parser.add_argument(
        "--base-path", default="/mimer/NOBACKUP/groups/focs/models",
        help="Base directory for models"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    missing = []

    for dataset in args.datasets:
        for method in args.methods:
            for seed in args.seeds:
                for participant in args.participants:
                    for exp_id in args.ids:
                        for position in args.position:
                            exp_dir = os.path.join(
                                args.base_path,
                                dataset,
                                "InterpersonContrastive",
                                method,
                                "Multisensor",
                                participant,
                                str(seed),
                                str(exp_id),
                                str(position)
                            )
                            file_path = os.path.join(exp_dir, "Encoder.pt")
                            if not os.path.isfile(file_path):
                                missing.append({
                                    "dataset": dataset,
                                    "method": method,
                                    "participant": participant,
                                    "seed": seed,
                                    "id": exp_id,
                                    "path": file_path,
                                    "position": position
                                })

    if missing:
        train_size = {
            '171':10,
            '172':40,
            '173':160
        }
        print(f"Found {len(missing)} missing Encoder.pt files:")
        counter = 0
        for m in missing:
            if m['method'] == 'TinyHARBaseline':
                if counter != 0 and counter % 17 == 0:
                    print("wait")
                    print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/TinyHAR.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                else:
                    print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/TinyHAR.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                counter +=1
            elif m['method'] == 'CNNIJCAIBaseline':
                    if counter != 0 and counter % 17 == 0:
                        print("wait")
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/CNNIJCAI2016.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    else:
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/CNNIJCAI2016.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    counter +=1
            elif m['method'] == 'ATTENTIONECAI2020':
                    if counter != 0 and counter % 17 == 0:
                        print("wait")
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/ATTENTIONBASEDECAI2020.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    else:
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/ATTENTIONBASEDECAI2020.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    counter +=1
            elif m['method'] == 'CNNLSTMOrdonezBaseline':
                    if counter != 0 and counter % 17 == 0:
                        print("wait")
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/CNNLSTM2018.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    else:
                        print(f"python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/baselines/BasicSupervisedLearning/SingleSensor/CNNLSTM2018.py --experiment {m['participant']} --epoch 150 --dataset {m['dataset']} --id {m['id']} --bs 32 --sensorPosition {m['position']} --lr 0.0001 --seed {m['seed']} --trainsize {train_size[m['id']]} &")
                    counter +=1
        print("wait")
        exit(1)
    else:
        print("All experiments are intact. No missing Encoder.pt files found.")
        exit(0)

if __name__ == "__main__":
    main()