# nnU-Net reference (pancreas)

Scripts for the full-resolution nnU-Net reference of paper, written for a Slurm cluster with one NVIDIA H100 per training job. All paths are relative to `~/scratch/nnunet`; replace `<allocation>` with your Slurm account.

| File | Purpose |
|---|---|
| `env.sh` | Python environment and nnU-Net v2 paths (`nnUNet_compile=f` disables `torch.compile`) |
| `prepare.sh`, `hold_out_test.py` | Convert MSD Task07 to nnU-Net format and move the study's 42 test cases to `imagesTs`/`labelsTs` |
| `nnunet_job.sh` | Plan, preprocess and train `3d_fullres` on all training volumes (fold `all`), predict the test set |
| `evaluate.py` | Dice and HD95 at native resolution and on the 112³ grid; paired comparison with the baseline |
| `folds_job.sh` | Train one cross-validation fold, export validation probabilities, predict the test set with and without mirroring TTA |
| `analyze_folds.py` | Uncertainty estimators and statistics (temperature scaling, TTA, ensemble entropy decomposition, TOST, Wilcoxon/Holm, case-level Spearman); run without arguments for the reported five-model analysis |
| `unc_job.sh` | Slurm wrapper for `analyze_folds.py` |
