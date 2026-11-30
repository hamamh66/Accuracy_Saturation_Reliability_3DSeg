"""Per-case Dice and HD95 of nnU-Net on the 42 test cases, at native resolution and on the study's 112^3 grid,
and paired comparison with the study's baseline (five-seed mean per case)."""
import json, numpy as np, pandas as pd, nibabel as nib, torch, torch.nn.functional as F
from pathlib import Path
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy import stats
R = Path.home()/"scratch/nnunet"; D = R/"nnUNet_raw/Dataset007_Pancreas"
def dice_bin(p,t,eps=1e-6): p=p.astype(bool);t=t.astype(bool); return float((2*(p&t).sum()+eps)/(p.sum()+t.sum()+eps))
def hd95_bin(p,t):
    p=p.astype(bool);t=t.astype(bool)
    if p.sum()==0 or t.sum()==0: return float("nan")
    dt_t=distance_transform_edt(~t);dt_p=distance_transform_edt(~p)
    sp=p&~binary_erosion(p,border_value=0); st=t&~binary_erosion(t,border_value=0)
    d=np.concatenate([dt_t[sp],dt_p[st]]); return float(np.percentile(d,95)) if d.size else float("nan")
def to112(a):
    t=torch.from_numpy(a.astype(np.float32))[None,None]
    return F.interpolate(t,size=(112,112,112),mode="nearest")[0,0].numpy().astype(np.int64)
names={1:"pancreas",2:"mass"}; rows=[]
cases=sorted(p.name[:-7] for p in (D/"labelsTs").glob("*.nii.gz"))
for i,cid in enumerate(cases):
    gt=np.round(nib.load(str(D/"labelsTs"/f"{cid}.nii.gz")).get_fdata()).astype(np.int64)
    pr=np.round(nib.load(str(R/"predictions_test"/f"{cid}.nii.gz")).get_fdata()).astype(np.int64)
    g1,p1=to112(gt),to112(pr)
    for c,n in names.items():
        rows.append(dict(case_id=cid,klass_name=n,dice_native=dice_bin(pr==c,gt==c),hd95_native_vox=hd95_bin(pr==c,gt==c),
                         dice_112=dice_bin(p1==c,g1==c),hd95_112=hd95_bin(p1==c,g1==c)))
    print(f"[eval] {i+1}/{len(cases)} {cid}", flush=True)
df=pd.DataFrame(rows); df.to_csv(R/"nnunet_test_per_case.csv",index=False)
base=pd.concat([pd.read_csv(f) for f in sorted((R/"repo/results/Tables").glob("pancreas_per_case_baseline_seed*.csv"))])
base=base.groupby(["case_id","klass_name"]).agg(dice_base=("dice","mean"),hd95_base=("hd95","mean")).reset_index()
m=df.merge(base,on=["case_id","klass_name"]); out={}
for n,g in m.groupby("klass_name"):
    d=g.dice_112-g.dice_base; h=g.dropna(subset=["hd95_112","hd95_base"])
    out[n]=dict(n=len(g),nnunet_dice_native=g.dice_native.mean(),nnunet_dice_112=g.dice_112.mean(),baseline_dice_112=g.dice_base.mean(),
                delta_dice=d.mean(),p_wilcoxon_dice=float(stats.wilcoxon(g.dice_112,g.dice_base).pvalue),
                nnunet_hd95_112=h.hd95_112.mean(),baseline_hd95_112=h.hd95_base.mean(),p_wilcoxon_hd95=float(stats.wilcoxon(h.hd95_112,h.hd95_base).pvalue))
json.dump(out,open(R/"nnunet_summary.json","w"),indent=1); print(json.dumps(out,indent=1))
