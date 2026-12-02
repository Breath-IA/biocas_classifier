"""Stage 4: tables + figures for every run in runs/ (or the given ones): per-seed mean +- sd and the seed ensemble (95 % patient-bootstrap CI), per-class metrics,
confusion matrices, comparison with the paper's numbers. Writes runs/report.md, runs/summary.csv, runs/confusion_<tag>.png.
usage: python 04_report.py [runs/base runs/age_fbs50 ...]"""
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *

PAPER = {  # arXiv 2507.20052 Table II/III, official 60/40 split: (Se, Sp, score)
    "4class": [("paper: baseline CNN (4.3 M)", 37.89, 73.21, 55.55), ("paper: CNN-TSA (4.6 M)", 37.38, 78.78, 58.08), ("paper: CNN-TSA + FBS(IS) 75 %", 40.00, 80.37, 60.19),
               ("paper: age-specific CNN-TSA", 38.44, 83.87, 61.16), ("paper: age-specific CNN-TSA + FBS(IS) 50 %", 44.93, 79.44, 62.19), ("paper: age-specific CNN-TSA + FBS(BS) 50 % (best)", 40.62, 84.74, 62.68),
               ("reference: Patch-Mix CL + FBS (AST 86 M)", 43.67, 84.35, 64.01), ("reference: ADD-AST (87 M)", 45.94, 85.13, 65.53)],
    "2class": [("paper: baseline CNN (4.3 M)", 66.35, 62.38, 64.37), ("paper: CNN-TSA (4.6 M)", 62.57, 67.87, 65.22), ("paper: CNN-TSA + FBS(IS) 75 %", 62.45, 72.22, 67.34),
               ("paper: age-specific CNN-TSA + FBS(IS) 50 % (best)", 60.43, 76.63, 68.53), ("reference: Patch-Mix CL + FBS (AST 86 M)", 65.00, 75.17, 70.08), ("reference: SoftFiLM (AST + metadata)", 67.60, 77.20, 72.40)]}
md = lambda df: "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] + ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in df.values])
dirs = [Path(p) for p in sys.argv[1:]] or sorted(p for p in RUNS.iterdir() if p.is_dir() and (p / "config.json").exists())
X, meta = None, None; rows, texts = [], []
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for d in dirs:
    cfg = json.load(open(d / "config.json")); task = cfg["task"]; K = 2 if task == "2class" else 4; names = CLASS_NAMES[task]
    if meta is None:
        meta = pd.read_csv(d / "cycles_meta.csv")
    seeds = sorted(d.glob("seed*.npz")); Z = [np.load(f) for f in seeds]; te = Z[0]["te_idx"]; va = Z[0]["va_idx"]; y = task_labels(meta, task); yt, gt = y[te], meta.patient.values[te]
    for rule in ("best", "last"):
        pts = [z[f"pt_{rule}"] for z in Z]; sc = [se_sp(yt, p.argmax(1), K) for p in pts]; ens = np.mean(pts, 0); pe = ens.argmax(1); se, sp, s = se_sp(yt, pe, K)
        ci = boot_ci(lambda ii: se_sp(yt[ii], pe[ii], K)[2], gt, n=500); cm = confusion(yt, pe, K); pc = per_class(cm, names)
        r = dict(run=d.name, task=task, mode=cfg["mode"], bands=cfg["n_bands"], params=cfg["n_params"], epoch_rule="best validation epoch" if rule == "best" else "last epoch", seeds=len(seeds),
                 Se_mean=100 * np.mean([x[0] for x in sc]), Sp_mean=100 * np.mean([x[1] for x in sc]), score_mean=100 * np.mean([x[2] for x in sc]), score_sd=100 * np.std([x[2] for x in sc]),
                 ens_Se=100 * se, ens_Sp=100 * sp, ens_score=100 * s, ens_CI95=f"{100 * ci[0]:.1f}-{100 * ci[1]:.1f}", accuracy=100 * float((pe == yt).mean()), macro_F1=100 * float(pc.f1.mean()),
                 val_score=100 * np.mean([se_sp(y[va], z[f"pv_{rule}"].argmax(1), K)[2] for z in Z]))
        if K == 2:
            r["AUC"] = float(roc_auc_score(yt, ens[:, 1]))
        if cfg["mode"] == "age":                      # the paper's protocol: average of the adult and the child model scores
            gte = Z[0]["group_te"]; r["age_avg_score"] = 100 * float(np.mean([se_sp(yt[gte == g], pe[gte == g], K)[2] for g in (0, 1) if (gte == g).any()]))
        rows.append(r)
        if rule == "best":
            texts.append(f"#### {d.name} ({task}, {cfg['mode']}, {cfg['n_bands']} bands, {cfg['n_params']:,} parameters, seed ensemble, best validation epoch)\n\n{md(pc)}\n\n```\n{cm}\n```\n")
            fig, ax = plt.subplots(figsize=(4.2, 3.8)); cmn = cm / cm.sum(1, keepdims=True).clip(1); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1); ax.set_xticks(range(K), names); ax.set_yticks(range(K), names)
            for i in range(K):
                for j in range(K):
                    ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .5 else "black")
            ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{d.name}: score {100 * s:.2f}"); plt.tight_layout(); plt.savefig(RUNS / f"confusion_{d.name}.png", dpi=120); plt.close()
S = pd.DataFrame(rows); S.to_csv(RUNS / "summary.csv", index=False)
out = ["# CNN-TSA on ICBHI (official 60/40 split)", "", "Scores in %. `*_mean` = mean over seeds of the single-seed test score, `ens_*` = seed ensemble; the epoch is chosen on held-out TRAIN patients ('best validation epoch') or fixed ('last epoch', the paper's protocol). The test patients choose nothing.", ""]
for task in ("4class", "2class"):
    T = S[S.task == task]
    if len(T):
        out += [f"## {task}", "", md(T.drop(columns=["task"])), "", "Paper / reference numbers:", "", md(pd.DataFrame(PAPER[task], columns=["method", "Se", "Sp", "score"])), ""]
out += ["## Per-class tables", ""] + texts; (RUNS / "report.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out[:40])); print("written", RUNS / "report.md")
