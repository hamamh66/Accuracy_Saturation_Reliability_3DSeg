"""Uncertainty analysis of the nnU-Net 3d_fullres 5-fold model on the 42 held-out pancreas test cases.
Evaluated on the study's 112^3 grid with the same metrics as the main experiments
(band = 3-voxel dilation of predicted or reference foreground, 10-bin ECE, voxel AUROC, risk-coverage AUC).
Estimators: single-fold softmax entropy, mirroring TTA, temperature scaling (T fitted on each fold's
own validation cases), 5-fold deep ensemble (total entropy, expected entropy, mutual information)."""
import json, sys, numpy as np, pandas as pd, nibabel as nib, torch, torch.nn.functional as F
from pathlib import Path
from scipy import stats, optimize
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

R = Path.home() / "scratch/nnunet"; D = R / "nnUNet_raw/Dataset007_Pancreas"
RES = R / "nnUNet_results/Dataset007_Pancreas/nnUNetTrainer__nnUNetPlans__3d_fullres"
OUT = R / "uncertainty_folds"; OUT.mkdir(exist_ok=True)
import sys
FOLDS = [int(x) for x in sys.argv[1:]] or list(range(5)); G = (112, 112, 112); EPS = 1e-8; BINS = 10; DIL = 3
MARGIN = {"pancreas": 0.03, "mass": 0.05}; NAMES = {1: "pancreas", 2: "mass"}
def log(*a): print(*a, flush=True)

def seg_nib(p): return np.round(nib.load(str(p)).get_fdata()).astype(np.int64)
def to112_lab(a):
    return F.interpolate(torch.from_numpy(a.astype(np.float32))[None, None], size=G, mode="nearest")[0, 0].numpy().astype(np.int64)
def to112_prob(p):
    q = F.interpolate(torch.from_numpy(p.astype(np.float32))[None], size=G, mode="trilinear", align_corners=False)[0].numpy()
    q = np.clip(q, 0, None); return q / q.sum(0, keepdims=True).clip(EPS)
def load_prob(npz, ref):
    """nnU-Net stores probabilities in SimpleITK (z,y,x) order; nibabel gives (x,y,z). Pick the order matching ref."""
    p = np.load(npz)["probabilities"].astype(np.float32)
    for cand in (p, p.transpose(0, 3, 2, 1)):
        if cand.shape[1:] == ref.shape: return cand
    raise ValueError(f"shape mismatch {p.shape} vs {ref.shape} for {npz}")
def ent(p): return -(p * np.log(p.clip(EPS))).sum(0)
def temper(p, T):
    l = np.log(p.clip(EPS)) / T; l -= l.max(0, keepdims=True); e = np.exp(l); return e / e.sum(0, keepdims=True)
def dice(p, t):
    p, t = p.astype(bool), t.astype(bool); s = p.sum() + t.sum()
    return float(2 * (p & t).sum() / s) if s else 1.0
def ece(conf, corr):
    e = 0.0
    for i in range(BINS):
        m = (conf > i / BINS) & (conf <= (i + 1) / BINS)
        if m.any(): e += abs(corr[m].mean() - conf[m].mean()) * m.sum() / len(conf)
    return float(e)
def rc_auc(conf, corr, steps=20):
    c = corr[np.argsort(-conf, kind="mergesort")]
    return float(np.mean([1 - c[:max(1, int(len(c) * q))].mean() for q in np.linspace(0.05, 1.0, steps)]))
def score(u, prob, gt):
    pred = prob.argmax(0); band = binary_dilation((pred > 0) | (gt > 0), iterations=DIL)
    err = (pred != gt)[band]; conf = prob.max(0)[band]; corr = (~err).astype(float)
    au = float(roc_auc_score(err, u[band])) if 0 < err.sum() < len(err) else np.nan
    return dict(auroc=au, ece=ece(conf, corr), rcauc=rc_auc(conf, corr), err=float(err.mean()), u_band=float(u[band].mean()),
                **{f"dice_{n}": dice(pred == c, gt == c) for c, n in NAMES.items()})

# ---------- 1. temperature per fold, fitted on that fold's own validation cases (never on the test set) ----------
temps = {}
for f in FOLDS:
    vd = RES / f"fold_{f}/validation"; nll_v, rng = [], np.random.default_rng(f)
    cases = sorted(vd.glob("*.npz"))
    if not cases: sys.exit(f"fold {f}: no validation npz — run nnUNetv2_train 7 3d_fullres {f} --val --npz")
    logp, lab = [], []
    for k, npz in enumerate(cases):
        gt = to112_lab(seg_nib(D / "labelsTr" / (npz.stem + ".nii.gz")))
        p = to112_prob(load_prob(npz, seg_nib(D / "labelsTr" / (npz.stem + ".nii.gz"))))
        band = binary_dilation((p.argmax(0) > 0) | (gt > 0), iterations=DIL); idx = np.flatnonzero(band)
        idx = rng.choice(idx, min(20000, idx.size), replace=False)
        logp.append(np.log(p.reshape(3, -1)[:, idx].clip(EPS)).T); lab.append(gt.reshape(-1)[idx])
        log(f"[T] fold {f} validation {k + 1}/{len(cases)}")
    L, y = np.concatenate(logp), np.concatenate(lab)
    def nll(T):
        z = L / T; z = z - z.max(1, keepdims=True); return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())
    temps[f] = float(optimize.minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded").x)
    log(f"[T] fold {f}: T = {temps[f]:.3f} from {len(cases)} validation cases ({len(y)} voxels)")
json.dump(temps, open(OUT / "temperatures.json", "w"), indent=1)

# ---------- 2. per-case evaluation of every estimator on the test set ----------
rows = []; cases = sorted(p.name[:-7] for p in (D / "labelsTs").glob("*.nii.gz"))
for i, cid in enumerate(cases):
    gt_n = seg_nib(D / "labelsTs" / f"{cid}.nii.gz"); gt = to112_lab(gt_n)
    P = {m: {f: to112_prob(load_prob(R / f"preds_folds/fold_{f}/{m}/{cid}.npz", gt_n)) for f in FOLDS} for m in ("notta", "tta")}
    for f in FOLDS:
        p = P["notta"][f]; rows.append(dict(case=cid, est="single_entropy", fold=f, **score(ent(p), p, gt)))
        p = P["tta"][f]; rows.append(dict(case=cid, est="tta_entropy", fold=f, **score(ent(p), p, gt)))
        p = temper(P["notta"][f], temps[f]); rows.append(dict(case=cid, est="ts_entropy", fold=f, **score(ent(p), p, gt)))
    for m, tag in (("notta", "ens"), ("tta", "ens_tta")):
        S = np.stack(list(P[m].values())); pm = S.mean(0); tot = ent(pm); exp_ = np.mean([ent(s) for s in S], 0); mi = np.clip(tot - exp_, 0, None)
        rows.append(dict(case=cid, est=f"{tag}_total", fold=-1, **score(tot, pm, gt)))
        if tag == "ens":
            rows.append(dict(case=cid, est="ens_expected", fold=-1, **score(exp_, pm, gt)))
            rows.append(dict(case=cid, est="ens_mi", fold=-1, **score(mi, pm, gt)))
    log(f"[eval] {i + 1}/{len(cases)} {cid}")
df = pd.DataFrame(rows); df.to_csv(OUT / "per_case_estimators.csv", index=False)

# ---------- 3. summaries ----------
out = {"temperatures": temps, "n_cases": len(cases)}
pc = df.groupby(["est", "case"]).mean(numeric_only=True).reset_index()          # single-fold estimators: mean over folds per case
summ = pc.groupby("est")[["auroc", "ece", "rcauc", "err", "dice_pancreas", "dice_mass"]].mean()
fold_sd = df[df.fold >= 0].groupby(["est", "fold"])[["auroc", "ece"]].mean().groupby("est").std()
out["estimators"] = {e: {**summ.loc[e].to_dict(), **({f"sd_over_folds_{k}": v for k, v in fold_sd.loc[e].to_dict().items()} if e in fold_sd.index else {})} for e in summ.index}

# Dice equivalence between folds (paired TOST on per-case Dice, all 10 fold pairs, Holm over pairs x classes)
def tost(d, M):
    n = len(d); se = d.std(ddof=1) / np.sqrt(n); t1 = (d.mean() + M) / se; t2 = (d.mean() - M) / se
    p = max(1 - stats.t.cdf(t1, n - 1), stats.t.cdf(t2, n - 1)); ci = d.mean() + np.array([-1, 1]) * stats.t.ppf(0.95, n - 1) * se
    return float(p), ci
single = df[df.est == "single_entropy"]; eq = []
for a in FOLDS:
    for b in FOLDS:
        if a >= b: continue
        for n in NAMES.values():
            x = single[single.fold == a].set_index("case")[f"dice_{n}"]; y = single[single.fold == b].set_index("case")[f"dice_{n}"]
            d = (x - y.loc[x.index]).values; p, ci = tost(d, MARGIN[n])
            eq.append(dict(fold_a=a, fold_b=b, klass=n, delta=float(d.mean()), ci90_lo=ci[0], ci90_hi=ci[1], margin=MARGIN[n], p_tost=p))
eqd = pd.DataFrame(eq); o = np.argsort(eqd.p_tost.values); m = len(eqd); adj = np.empty(m); run = 0
for r, k in enumerate(o): run = max(run, min(1, (m - r) * eqd.p_tost.values[k])); adj[k] = run
eqd["p_holm"] = adj; eqd["equivalent"] = eqd.p_holm < 0.05; eqd.to_csv(OUT / "fold_dice_equivalence.csv", index=False)
out["fold_equivalence"] = {n: dict(pairs=int((eqd.klass == n).sum()), equivalent=int(eqd[eqd.klass == n].equivalent.sum()),
                                   max_abs_delta=float(eqd[eqd.klass == n].delta.abs().max())) for n in NAMES.values()}
out["fold_dice_mean"] = single.groupby("fold")[["dice_pancreas", "dice_mass"]].mean().to_dict()

# paired comparisons of uncertainty quality against single-fold entropy (Wilcoxon on per-case values, Holm)
base = pc[pc.est == "single_entropy"].set_index("case"); cmp = []
for e in sorted(set(pc.est) - {"single_entropy"}):
    x = pc[pc.est == e].set_index("case").loc[base.index]
    for k in ("auroc", "ece"):
        ok = x[k].notna() & base[k].notna()
        cmp.append(dict(est=e, metric=k, mean_est=float(x[k][ok].mean()), mean_single=float(base[k][ok].mean()),
                        delta=float((x[k] - base[k])[ok].mean()), p_wilcoxon=float(stats.wilcoxon(x[k][ok], base[k][ok]).pvalue)))
cd = pd.DataFrame(cmp); o = np.argsort(cd.p_wilcoxon.values); m = len(cd); adj = np.empty(m); run = 0
for r, k in enumerate(o): run = max(run, min(1, (m - r) * cd.p_wilcoxon.values[k])); adj[k] = run
cd["p_holm"] = adj; cd.to_csv(OUT / "estimator_vs_single.csv", index=False); out["estimator_vs_single"] = cd.to_dict("records")

# case-level: does mean band uncertainty rank cases by pancreas / mass Dice?
cl = {}
for e in summ.index:
    g = pc[pc.est == e]
    cl[e] = {n: float(stats.spearmanr(g.u_band, g[f"dice_{n}"]).correlation) for n in NAMES.values()}
out["case_level_spearman"] = cl
json.dump(out, open(OUT / "summary.json", "w"), indent=1, default=float)
log(json.dumps(out, indent=1, default=float))
