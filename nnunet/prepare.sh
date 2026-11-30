#!/bin/bash
# Convert MSD Task07 to nnU-Net v2 format and hold out the 42 fixed test cases of the study.
set -euo pipefail
cd ~/scratch/nnunet
source env.sh
echo "[prepare] extracting archive ..."
[ -d raw/Task07_Pancreas ] || tar -xf raw/Task07_Pancreas.tar -C raw
echo "[prepare] converting to nnU-Net format ..."
[ -d nnUNet_raw/Dataset007_Pancreas ] || nnUNetv2_convert_MSD_dataset -i raw/Task07_Pancreas -overwrite_id 7 -np 3
python hold_out_test.py
echo "[prepare] done"
