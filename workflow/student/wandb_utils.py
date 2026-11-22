"""Registro en WandB de los entrenamientos del estudiante (train_student.py) y de las corridas ya terminadas (log_to_wandb.py).

Una corrida de WandB = un (experimento, semilla); `group` = nombre del experimento, para comparar las 3 semillas.
Si no hay sesion iniciada (`wandb login`) el modo online cae a offline (sincronizar luego con `wandb sync runs/wandb/...`).
Un fallo de WandB nunca debe tumbar un entrenamiento: todo va dentro de try/except.
"""
import numpy as np

CLASSES4 = ["N", "C", "W", "WC"]
CLASSES2 = ["Normal", "Anormal"]


def start_run(name, seed, config, project="biocas-destilacion", mode="online", tags=None, dir="runs"):
    if mode == "disabled":
        return None
    try:
        import wandb
        if mode == "online" and not wandb.api.api_key:
            print("wandb: sin login -> modo offline", flush=True)
            mode = "offline"
        return wandb.init(project=project, name=f"{name}_s{seed}", group=name, config=config, tags=tags or [],
                          mode=mode, reinit=True, dir=dir)
    except Exception as e:                                   # noqa: BLE001
        print("wandb desactivado:", e, flush=True)
        return None


def log_epoch(run, epoch, loss, lr):
    if run is not None:
        try:
            d = {"epoch": epoch, "train/loss": loss}
            if lr is not None:
                d["train/lr"] = lr
            run.log(d, step=epoch)
        except Exception as e:                               # noqa: BLE001
            print("wandb log:", e, flush=True)


def log_final(run, m, binary=False):
    """m = test_metrics.json (score/se/sp/acc/confusion/bin_*...). Resumen + matriz de confusion + tabla por clase."""
    if run is None:
        return
    try:
        import wandb
        for k, v in m.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                run.summary[f"test/{k}"] = v
        cm = np.array(m["confusion"]) if "confusion" in m else None
        if cm is None:
            return
        names = CLASSES2 if cm.shape[0] == 2 else CLASSES4
        yt = np.repeat(np.arange(len(cm)), cm.sum(1))
        yp = np.concatenate([np.repeat(np.arange(len(cm)), cm[i]) for i in range(len(cm))])
        run.log({"test/confusion_matrix": wandb.plot.confusion_matrix(y_true=yt, preds=yp, class_names=names)})
        rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
        prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
        f1 = 2 * rec * prec / np.maximum(rec + prec, 1e-9)
        t = wandb.Table(columns=["clase", "n_test", "recall", "precision", "f1"],
                        data=[[names[i], int(cm[i].sum()), float(rec[i]), float(prec[i]), float(f1[i])] for i in range(len(cm))])
        run.log({"test/por_clase": t})
        run.summary["test/macro_f1"] = float(f1.mean())
        run.summary["test/balanced_acc"] = float(rec.mean())
        for i, n in enumerate(names):
            run.summary[f"test/recall_{n}"] = float(rec[i])
    except Exception as e:                                   # noqa: BLE001
        print("wandb final:", e, flush=True)


def finish(run):
    if run is not None:
        try:
            run.finish()
        except Exception as e:                               # noqa: BLE001
            print("wandb finish:", e, flush=True)
