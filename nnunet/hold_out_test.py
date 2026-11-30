"""Move the 42 fixed test cases of the study to imagesTs/labelsTs; the remaining 239 cases are used for training."""
import json, shutil
from pathlib import Path
root = Path.home()/"scratch/nnunet/nnUNet_raw/Dataset007_Pancreas"
test = [l.strip() for l in open(Path.home()/"scratch/nnunet/repo/data/pancreas_test_cases.txt") if l.strip()]
(root/"imagesTs").mkdir(exist_ok=True); (root/"labelsTs").mkdir(exist_ok=True)
moved = 0
for cid in test:
    for src, dst in ((root/"imagesTr"/f"{cid}_0000.nii.gz", root/"imagesTs"/f"{cid}_0000.nii.gz"),
                     (root/"labelsTr"/f"{cid}.nii.gz", root/"labelsTs"/f"{cid}.nii.gz")):
        if src.exists(): shutil.move(src, dst); moved += 1
ntr = len(list((root/"labelsTr").glob("*.nii.gz"))); nts = len(list((root/"labelsTs").glob("*.nii.gz")))
dj = json.load(open(root/"dataset.json")); dj["numTraining"] = ntr; json.dump(dj, open(root/"dataset.json","w"), indent=1)
print(f"[hold-out] moved {moved} files | training cases: {ntr} | test cases: {nts}")
assert nts == len(test) == 42, "test set incomplete"
