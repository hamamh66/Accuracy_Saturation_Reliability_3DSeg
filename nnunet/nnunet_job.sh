#!/bin/bash
#SBATCH --job-name=nnunet_pancreas
#SBATCH --account=<allocation>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/job_%j.out
# nnU-Net v2, 3d_fullres, trained on the 239 training cases (fold "all"), 1000 epochs (default trainer);
# inference and evaluation on the 42 fixed test cases of the study. Resumable: re-submit to continue.
set -euo pipefail
cd ~/scratch/nnunet
source env.sh
export nnUNet_n_proc_DA=14
echo "[job] start $(date) on $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv
if [ ! -f nnUNet_preprocessed/Dataset007_Pancreas/nnUNetPlans.json ] || [ ! -d nnUNet_preprocessed/Dataset007_Pancreas/nnUNetPlans_3d_fullres ]; then
  echo "[job] planning and preprocessing ..."
  nnUNetv2_plan_and_preprocess -d 7 -c 3d_fullres -np 8 --verify_dataset_integrity
fi
OUT=nnUNet_results/Dataset007_Pancreas/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_all
if [ ! -f $OUT/checkpoint_final.pth ]; then
  if [ -f $OUT/checkpoint_latest.pth ]; then CONT=--c; else CONT=; fi
  echo "[job] training (fold all) $CONT ..."
  nnUNetv2_train 7 3d_fullres all $CONT
fi
echo "[job] predicting the 42 test cases ..."
nnUNetv2_predict -i nnUNet_raw/Dataset007_Pancreas/imagesTs -o predictions_test -d 7 -c 3d_fullres -f all
echo "[job] evaluating ..."
python evaluate.py
echo "[job] end $(date)"
