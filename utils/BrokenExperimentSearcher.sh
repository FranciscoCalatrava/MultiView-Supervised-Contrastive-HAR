#!/usr/bin/env bash
set -euo pipefail

########################################################################
# Flags:                                                               #
#   -d DATASET          (required)                                     #
#   -e EXP ...          one or more experiments                        #
#   -i ID  ...          one or more ids                                #
#   -s SEED ...         one or more seeds                              #
#   -r                  run the commands instead of just printing      #
########################################################################

dataset=""
run_flag=false
declare -a experiments ids seeds

while (( $# )); do
  case "$1" in
    -d)  dataset="$2"; shift 2 ;;
    -e)  shift
         while (( $# )) && [[ $1 != -* ]]; do
            IFS=',' read -ra tmp <<<"$1"; experiments+=("${tmp[@]}"); shift
         done ;;
    -i)  shift
         while (( $# )) && [[ $1 != -* ]]; do
            IFS=',' read -ra tmp <<<"$1"; ids+=("${tmp[@]}"); shift
         done ;;
    -s)  shift
         while (( $# )) && [[ $1 != -* ]]; do
            IFS=',' read -ra tmp <<<"$1"; seeds+=("${tmp[@]}"); shift
         done ;;
    -r)  run_flag=true; shift ;;
    *)   echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

# Sanity checks
if [[ -z $dataset || ${#experiments[@]} -eq 0 || ${#ids[@]} -eq 0 || ${#seeds[@]} -eq 0 ]]; then
  echo "Usage: $0 -d DATASET -e EXP… -i ID… -s SEED… [-r]" >&2
  exit 1
fi

########################################################################
# Main loop                                                            #
########################################################################
total=$(( ${#experiments[@]} * ${#ids[@]} * ${#seeds[@]} ))
missing=0

echo ${experiments[@]}

for exp in "${experiments[@]}"; do
for id in "${ids[@]}"; do
for seed in "${seeds[@]}"; do

      model_dir="/mimer/NOBACKUP/groups/focs/models/${dataset}/InterpersonContrastive/CommonEncoder/${exp}/${seed}/${id}/Encoder0.pt"
      if [[ ! -e "$model_dir" ]]; then
      missing=$((missing + 1))
      
       case "$id" in
            71) w_pos=1.0  w_shared=1.0 ;;
            72) w_pos=0.0  w_shared=0.0 ;;
            73) w_pos=1.0  w_shared=0.0 ;;
            74) w_pos=0.0  w_shared=1.0 ;;
            *)  w_pos=1.0  w_shared=1.0 ;;   # ← default for any other id
        esac

        cmd=(
        python3 /cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/TrainContrastiveSensorBasedLevelV50.py
        --experiment "$exp"
        --dataset    "$dataset"
        --id         "$id"
        --bs 32
        --lr 0.001
        --WContrastivePosition "$w_pos"
        --WContrastiveShared   "$w_shared"
        --seed "$seed"
        "&"
        )
        printf '%s ' "${cmd[@]}"; echo   
      
      fi
done
done
done

echo
echo "Checked $total combos → $missing missing, $(( total - missing )) already present."
