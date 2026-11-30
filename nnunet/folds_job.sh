#!/bin/bash
#SBATCH --account=<allocation>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-12:00:00
#SBATCH --array=0-4
#SBATCH --job-name=nnunet_fold
#SBATCH --output=logs/fold_%a_%A.out
set -e
source ~/scratch/nnunet/env.sh
export nnUNet_n_proc_DA=14
F=$SLURM_ARRAY_TASK_ID
cd ~/scratch/nnunet
echo "[fold $F] start $(date)"
R=nnUNet_results/Dataset007_Pancreas/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_$F
if [ -f $R/checkpoint_final.pth ]; then echo "[fold $F] already trained"; elif [ -f $R/checkpoint_latest.pth ]; then nnUNetv2_train 7 3d_fullres $F --c; else nnUNetv2_train 7 3d_fullres $F; fi
[ -f $R/validation/summary.json ] && [ -n "$(ls $R/validation/*.npz 2>/dev/null)" ] || nnUNetv2_train 7 3d_fullres $F --val --npz
for MODE in tta notta; do
  OUT=preds_folds/fold_$F/$MODE; mkdir -p $OUT
  X=""; [ $MODE = notta ] && X="--disable_tta"
  nnUNetv2_predict -i nnUNet_raw/Dataset007_Pancreas/imagesTs -o $OUT -d 7 -c 3d_fullres -f $F --save_probabilities $X
done
echo "[fold $F] end $(date)"
