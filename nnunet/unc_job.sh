#!/bin/bash
#SBATCH --account=<allocation>
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-08:00:00
#SBATCH --job-name=nnunet_unc
#SBATCH --output=logs/unc_%j.out
source ~/scratch/nnunet/env.sh
cd ~/scratch/nnunet
python -u analyze_folds.py
