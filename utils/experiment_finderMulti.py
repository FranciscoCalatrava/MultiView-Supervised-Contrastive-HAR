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
                        exp_dir = os.path.join(
                            args.base_path,
                            dataset,
                            "InterpersonContrastive",
                            method,
                            "Multisensor",
                            participant,
                            str(seed),
                            str(exp_id),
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
            print(m)

        exit(1)
    else:
        print("All experiments are intact. No missing Encoder.pt files found.")
        exit(0)

if __name__ == "__main__":
    main()