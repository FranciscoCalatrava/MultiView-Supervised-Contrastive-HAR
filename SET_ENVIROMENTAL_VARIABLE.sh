#!/bin/sh
# Detect the server and set the PYTHONPATH accordingly

if [[ $(hostname) == "server" ]]; then
    export CONTRASTIVE_ROOT="/home/calatrava/Documents/PhD/Thesis/Interperson_Variability_Contrastive/"
    export CONTRASTIVE_DATA_ROOT="/home/focs/experiments/data/FranciscoCalatrava/"
elif [[ $(hostname) == "alvis*" ]]; then
    export CONTRASTIVE_ROOT="/cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/"
    export CONTRASTIVE_DATA_ROOT="/mimer/NOBACKUP/groups/focs/"
elif [[ $(hostname) == "calatrava-Stealth-GS66-12UH" ]]; then
    export CONTRASTIVE_ROOT="/home/calatrava/Documents/PhD/Thesis/Experiments/Interperson_Variability_Contrastive/"
    export CONTRASTIVE_DATA_ROOT="/home/calatrava/Documents/PhD/Thesis/"
elif [[ $(hostname) == "focs" ]]; then
    export CONTRASTIVE_ROOT="/home/focs/Documents/Experiments/Interperson_Variability_Contrastive/"
    export CONTRASTIVE_DATA_ROOT="/home/focs/Documents/Experiments/data/"
else
    export CONTRASTIVE_ROOT="/cephyr/users/fracal/Alvis/Interperson_Variability_Contrastive/"
    export CONTRASTIVE_DATA_ROOT="/mimer/NOBACKUP/groups/focs/"
fi