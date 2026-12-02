"""Stage 3: trains CNN-TSA (optionally with a band mask from 02_fbs.py, optionally age-specific = one model for adults and one for children).
Per seed: the epoch is chosen on the VALIDATION patients (20 % of the train patients), the official test patients are predicted once (best-validation epoch AND last epoch,
the paper's fixed-200-epoch protocol). Writes runs/<tag>/ : seed*.npz, history_*.csv, config.json, probabilities.npz + cycles_meta.csv (usable as gate 1 of the mixture of experts).
usage: python 03_train.py --task 4class --tag base
       python 03_train.py --task 4class --mask masks/fbs_4class_50.json --mode age --tag age_fbs50 --seeds 0 1 2 3 4"""
import argparse, json
import numpy as np
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["4class", "2class"], required=True); ap.add_argument("--mode", choices=["global", "age"], default="global")
ap.add_argument("--mask", default=None, help="json of 02_fbs.py (kept mel bands); default: all 64 bands"); ap.add_argument("--tag", required=True)
ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--bs", type=int, default=None, help="default 128 (64 for age-specific, as in the paper)")
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--pretrained", default="auto", help="auto | none | path of Cnn6_mAP=0.343.pth")
ap.add_argument("--no-amp", action="store_true"); ap.add_argument("--no-save-weights", action="store_true"); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
bs = a.bs or (64 if a.mode == "age" else 128); bands = json.load(open(a.mask))["keep"] if a.mask else None
X, meta = load_features(smoke=a.smoke); y = task_labels(meta, a.task); K = 2 if a.task == "2class" else 4; TR_ALL, TR, VA, TE = make_splits(meta)
pre = None if a.pretrained == "none" else ensure_pretrained(None if a.pretrained == "auto" else a.pretrained); device = dev(); Xg = torch.from_numpy(X).to(device)
out = RUNS / a.tag; out.mkdir(parents=True, exist_ok=True); ag = age_group(meta)
groups = {"all": np.ones(len(meta), bool)} if a.mode == "global" else {"adult": ag == 0, "child": ag == 1}
m0 = build_model(K, bands); print(f"device {device} | task {a.task} | mode {a.mode} | bands {len(m0.bands)} | trainable parameters {count_params(m0):,} | forward G multiply-adds/cycle {gflops(m0):.2f} | pretrained {pre}")
print(f"train {len(TR)} / validation {len(VA)} / test {len(TE)} cycles | batch {bs} | epochs {a.epochs} | seeds {a.seeds}")
json.dump(dict(vars(a), batch_size=bs, n_params=count_params(m0), n_bands=len(m0.bands), gflops=gflops(m0), age_cutoff=AGE_CUTOFF), open(out / "config.json", "w"), indent=1); del m0
meta.to_csv(out / "cycles_meta.csv", index=False); PV, PT = [], []
for seed in a.seeds:
    P = {k: np.zeros((len(VA) if "pv" in k else len(TE), K), np.float32) for k in ("pv_best", "pt_best", "pv_last", "pt_last")}; best_eps = {}
    for gname, mask in groups.items():
        tr_g, va_g = TR[mask[TR]], VA[mask[VA]]; va_pos, te_pos = np.where(mask[VA])[0], np.where(mask[TE])[0]
        if len(tr_g) == 0:
            print(f"WARNING: group {gname} has no train cycles, skipped"); continue
        if len(va_g) == 0:
            print(f"WARNING: group {gname} has no validation cycles: its model is the LAST epoch")
        res = fit(Xg, y, tr_g, va_g if len(va_g) else None, K, bands=bands, epochs=a.epochs, bs=bs, lr=a.lr, wd=a.wd, seed=seed, pretrained=pre, tag=f"[{a.tag} seed {seed} {gname}]", amp=not a.no_amp)
        m = res["model"]; best_eps[gname] = res["best_epoch"]; res["hist"].to_csv(out / f"history_seed{seed}_{gname}.csv", index=False)
        for rule in ("best", "last"):
            m.load_state_dict(res[f"{rule}_state"]); P[f"pv_{rule}"][va_pos] = predict(m, Xg, VA[va_pos], amp=not a.no_amp); P[f"pt_{rule}"][te_pos] = predict(m, Xg, TE[te_pos], amp=not a.no_amp)
        if not a.no_save_weights:
            torch.save(res["best_state"], out / f"model_seed{seed}_{gname}_best.pt")
        del m, res
        if device.type == "cuda":
            torch.cuda.empty_cache()
    np.savez(out / f"seed{seed}.npz", **P, va_idx=VA, te_idx=TE, group_va=ag[VA], group_te=ag[TE], best_epochs=json.dumps(best_eps))
    for rule in ("best", "last"):
        print(f"seed {seed} [{rule}] test: Se/Sp/score = %.3f / %.3f / %.4f" % se_sp(y[TE], P[f"pt_{rule}"].argmax(1), K), "| validation score %.4f" % se_sp(y[VA], P[f"pv_{rule}"].argmax(1), K)[2], "| best epochs", best_eps)
    PV.append(P["pv_best"]); PT.append(P["pt_best"])
def col4(P):                                        # to the 4-column format of moe_gate2_e12.py --gate1-npz (column 0 = P(Normal)); 2 classes -> [P(N), P(abnormal), 0, 0]
    return P if P.shape[1] == 4 else np.c_[P, np.zeros((len(P), 2), np.float32)]
np.savez(out / "probabilities.npz", val=np.stack([col4(p) for p in PV]), test=np.stack([col4(p) for p in PT]), va_idx=VA, te_idx=TE, seeds=a.seeds)
print("saved", out, "| next: python 04_report.py")
