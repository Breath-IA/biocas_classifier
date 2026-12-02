"""Stage 2 (optional): importance-based frequency-band selection, FBS(IS) of the paper (Algorithm 1).
Patient-wise K-fold CV on the TRAIN patients: train K CNN-TSA with the current bands, Grad-CAM band importance on the held-out folds, score
I_f = mean_c A_c(f) - lambda * max_{c,c'} |A_c(f) - A_c'(f)|, remove the `--remove` (4) least important bands, repeat until the targets are reached.
The official test patients are never used. Writes masks/fbs_<task>_<keep%>.json for every target (e.g. 75 % = 48 bands, 50 % = 32 bands).
usage: python 02_fbs.py --task 4class --keep 0.75 0.5 [--lam 0.5] [--folds 5] [--epochs 30]"""
import argparse, json, time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["4class", "2class"], required=True); ap.add_argument("--keep", type=float, nargs="+", default=[0.75, 0.5])
ap.add_argument("--lam", type=float, default=None, help="lambda of the score; default 0.5 (4 classes) / 1.0 (2 classes), the paper's best values")
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--epochs", type=int, default=30, help="epochs of every CV training (the final training uses 200)")
ap.add_argument("--remove", type=int, default=4, help="bands removed per iteration (paper: 4)"); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--pretrained", default="auto", help="auto | none | path of Cnn6_mAP=0.343.pth"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
lam = a.lam if a.lam is not None else (1.0 if a.task == "2class" else 0.5); MASKS.mkdir(exist_ok=True)
X, meta = load_features(smoke=a.smoke); y = task_labels(meta, a.task); K = 2 if a.task == "2class" else 4; TR_ALL, TR, VA, TE = make_splits(meta)
pre = None if a.pretrained == "none" else ensure_pretrained(None if a.pretrained == "auto" else a.pretrained); device = dev()
Xg = torch.from_numpy(X).to(device); print("device", device, "| pretrained:", pre, "| train cycles", len(TR_ALL), "| lambda", lam)
folds = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.seed).split(TR_ALL, y[TR_ALL], meta.patient.values[TR_ALL]))
targets = sorted({round(N_MELS * k) for k in a.keep}, reverse=True); keep = list(range(N_MELS)); hist = []; t0 = time.time()
while keep and min(targets) < len(keep):
    imps, scores = [], []
    for f, (tr_rel, va_rel) in enumerate(folds):
        tr, va = TR_ALL[tr_rel], TR_ALL[va_rel]
        res = fit(Xg, y, tr, None, K, bands=keep, epochs=a.epochs, bs=a.bs, seed=a.seed + f, pretrained=pre, tag=f"[{len(keep)} bands fold {f}]", log_every=max(1, a.epochs))
        m = res["model"]; pv = predict(m, Xg, va); scores.append(se_sp(y[va], pv.argmax(1), K)[2])
        A = gradcam_band_importance(m, Xg, va, y, K); A = (A - A.min(1, keepdims=True)) / (A.max(1, keepdims=True) - A.min(1, keepdims=True) + 1e-12); imps.append(A)    # per-class min-max
        del m, res
        if device.type == "cuda":
            torch.cuda.empty_cache()
    A = np.mean(imps, 0); mean_c = A.mean(0); maxdiff = (A.max(0) - A.min(0)); I = mean_c - lam * maxdiff
    hist.append(dict(n_bands=len(keep), cv_score=float(np.mean(scores)), cv_sd=float(np.std(scores)), bands=list(map(int, keep))))
    print(f"== {len(keep)} bands: CV score {np.mean(scores):.4f} +- {np.std(scores):.4f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
    nxt = max([t for t in targets if t < len(keep)]); n_drop = min(a.remove, len(keep) - nxt)
    drop = np.argsort(I)[:n_drop]; keep = [b for i, b in enumerate(keep) if i not in set(drop.tolist())]
    for t in targets:
        if len(keep) == t:
            out = MASKS / f"fbs_{a.task}_{round(100 * t / N_MELS)}{'_smoke' if a.smoke else ''}.json"
            json.dump(dict(task=a.task, keep=keep, n_bands=len(keep), lam=lam, folds=a.folds, epochs=a.epochs, remove=a.remove, history=hist), open(out, "w"), indent=1); print("saved", out, "kept bands", keep)
