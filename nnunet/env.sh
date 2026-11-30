module load StdEnv/2023 python/3.11 >/dev/null 2>&1
unset PIP_PREFIX PYTHONPATH
source ~/scratch/nnunet/venv/bin/activate
export nnUNet_raw=~/scratch/nnunet/nnUNet_raw
export nnUNet_preprocessed=~/scratch/nnunet/nnUNet_preprocessed
export nnUNet_results=~/scratch/nnunet/nnUNet_results
export nnUNet_compile=f
