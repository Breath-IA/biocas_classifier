"""Informe de resultados de la destilacion: metricas, matrices de confusion y figuras.

Lee runs/student/<exp>/s<seed>/test_metrics.json (+ runs/student/quant/*.json) y escribe
  resultados_destilacion.md  y  resultados_destilacion/*.png
Para los estudiantes binarios entrenados antes de guardar la matriz, la recalcula con model.pt (y la anade al json).

Uso (desde workflow/):  python -m student.report_results
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

RUNS = Path("runs/student")
OUT_MD = Path("resultados_destilacion.md")
OUT_FIG = Path("resultados_destilacion")
C4 = ["N", "C", "W", "WC"]

# (grupo, nombre de carpeta, descripcion)
EXPS = [
    ("kd1", "st_ctl", "MobileNetV3-L ImageNet, sin KD"),
    ("kd1", "st_kd", "MobileNetV3-L ImageNet, KD de 1 profesor"),
    ("kd2", "at_ctl", "MobileNetV3-L AudioSet, sin KD"),
    ("kd2", "at_kd", "MobileNetV3-L AudioSet, KD de 1 profesor"),
    ("kd3", "at_ens_mean5", "AudioSet, soft labels: media de 5 profesores"),
    ("kd3", "at_ens_rand15", "AudioSet, soft labels: 1 profesor al azar de 15 (mejor receta)"),
    ("kd4", "at_r15_w05", "rand15 + peso de clase 0.5"),
    ("kd4", "at_r15_w10", "rand15 + peso de clase 1.0"),
    ("kd4", "at_r15_bin", "rand15, estudiante binario N vs anormal"),
    ("kd5", "at_r15_attr1", "rand15 + perdida de atributos (crackle/wheeze)"),
    ("kd5", "at_r15_attr1_w05", "rand15 + perdida de atributos + peso 0.5"),
    ("kd6", "at_r15_scratch", "rand15, MobileNetV3 AudioSet SIN preentrenar"),
    ("kd6", "at_r15_mn04", "rand15, MobileNetV3 AudioSet ancho 0.4 (0.72 M)"),
    ("kd6", "st_r15_mbv3", "rand15, MobileNetV3-L ImageNet"),
    ("kd6", "st_r15_eb0", "rand15, EfficientNet-B0 ImageNet"),
]


# nombre -> (modelo base, preentrenamiento, etiquetas con las que se entrena)
BASE = {
    "st_ctl": ("MobileNetV3-Large (torchvision)", "ImageNet", "etiqueta dura"),
    "st_kd": ("MobileNetV3-Large (torchvision)", "ImageNet", "etiqueta dura + KD de 1 profesor"),
    "at_ctl": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "etiqueta dura"),
    "at_kd": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "etiqueta dura + KD de 1 profesor"),
    "at_ens_mean5": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "soft labels: media de 5 profesores"),
    "at_ens_rand15": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "soft labels: rand15"),
    "at_r15_w05": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "rand15 + peso de clase 0.5"),
    "at_r15_w10": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "rand15 + peso de clase 1.0"),
    "at_r15_bin": ("MobileNetV3-Large (EfficientAT mn10), 2 clases", "AudioSet", "rand15 agrupado en N / anormal"),
    "at_r15_attr1": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "rand15 + pérdida de atributos"),
    "at_r15_attr1_w05": ("MobileNetV3-Large (EfficientAT mn10)", "AudioSet", "rand15 + atributos + peso 0.5"),
    "at_r15_scratch": ("MobileNetV3-Large (EfficientAT mn10)", "ninguno (pesos aleatorios)", "soft labels: rand15"),
    "at_r15_mn04": ("MobileNetV3 ancho 0.4 (EfficientAT mn04)", "AudioSet", "soft labels: rand15"),
    "st_r15_mbv3": ("MobileNetV3-Large (torchvision)", "ImageNet", "soft labels: rand15"),
    "st_r15_eb0": ("EfficientNet-B0 (torchvision)", "ImageNet", "soft labels: rand15"),
}


def load(name):
    return [json.load(open(f)) for f in sorted((RUNS / name).glob("s*/test_metrics.json"))]


def ensure_binary_confusion(name):
    """Anade 'confusion' (2x2) a los json de estudiantes binarios que no la guardaron."""
    fs = sorted((RUNS / name).glob("s*/test_metrics.json"))
    if all("confusion" in json.load(open(f)) for f in fs):
        return
    from student.train_student import build_at, predict
    te = np.load("runs/student_cache/mel32_test.npz"); X = torch.from_numpy(te["X"]); y = (te["y"] > 0).astype(int)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for f in fs:
        m = json.load(open(f))
        if "confusion" in m:
            continue
        net = build_at(m["arch"], "../../ckpt_efficientat", 2).to(dev)
        net.load_state_dict(torch.load(f.parent / "model.pt", map_location=dev)["state"])
        p = predict(net, X, torch.zeros((), device=dev), torch.ones((), device=dev), dev).argmax(1).numpy()
        cm = np.zeros((2, 2), int)
        for t, q in zip(y, p):
            cm[t, q] += 1
        m["confusion"] = cm.tolist()
        json.dump(m, open(f, "w"), indent=1)
        print("confusion recalculada:", f)


def prf(cm):
    cm = np.asarray(cm, float)
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1); prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * rec * prec / np.maximum(rec + prec, 1e-9)
    return rec, prec, f1


def collapse(cm4):
    cm4 = np.asarray(cm4)
    return np.array([[cm4[0, 0], cm4[0, 1:].sum()], [cm4[1:, 0].sum(), cm4[1:, 1:].sum()]])


def se_sp_2(cm2):
    sp = cm2[0, 0] / cm2[0].sum(); se = cm2[1, 1] / cm2[1].sum()
    return se, sp, (se + sp) / 2


def pm(v, d=1):
    v = np.asarray(v) * 100
    return f"{v.mean():.{d}f} ± {v.std():.{d}f}"


def cm_table(cm, names, nseed):
    cm = np.asarray(cm); pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    L = ["| real \\ predicho | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for i, n in enumerate(names):
        L.append(f"| **{n}** (n≈{cm[i].sum() / nseed:.0f}) | " + " | ".join(f"{pct[i, j]:.0f} % ({cm[i, j] / nseed:.0f})" for j in range(len(names))) + " |")
    return "\n".join(L)


def draw(ax, cm, names, title):
    cm = np.asarray(cm, float); pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{pct[i, j]*100:.0f}", ha="center", va="center", fontsize=9, color="white" if pct[i, j] > .55 else "black")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names))); ax.set_xticklabels(names, fontsize=8); ax.set_yticklabels(names, fontsize=8)
    ax.set_title(title, fontsize=8)


def main():
    OUT_FIG.mkdir(exist_ok=True)
    ensure_binary_confusion("at_r15_bin")
    rows, md, figs4, figsb = [], [], [], []
    for g, n, desc in EXPS:
        R = load(n)
        if not R:
            continue
        cm = np.sum([r["confusion"] for r in R], 0); binary = cm.shape[0] == 2
        sc = [r["score"] for r in R]; se = [r["se"] for r in R]; sp = [r["sp"] for r in R]
        if binary:
            b = [se_sp_2(np.array(r["confusion"])) for r in R]
        else:
            b = [se_sp_2(collapse(r["confusion"])) for r in R]
        rec, prec, f1 = prf(cm)
        accs = [np.trace(np.array(r["confusion"])) / np.sum(r["confusion"]) for r in R]
        f1s = [prf(r["confusion"])[2].mean() for r in R]
        rows.append(dict(g=g, n=n, desc=desc, k=len(R), params=R[0]["params"] / 1e6, params_exact=int(R[0]["params"]), sc=sc, se=se, sp=sp, acc=accs, f1=f1s,
                         bs=[x[2] for x in b], bse=[x[0] for x in b], bsp=[x[1] for x in b], binary=binary, cm=cm, rec=rec, prec=prec, f1c=f1))
        (figsb if binary else figs4).append((n, desc, cm))
    # --- tabla resumen
    md += ["# Resultados de la destilación (ICBHI 2017, split oficial)", "",
           "Generado por `python -m student.report_results`. Test oficial (2756 ciclos: 1579 N, 649 C, 385 W, 143 WC), "
           "3 semillas por experimento, última época, test evaluado una sola vez. `Score = (Se + Sp) / 2`; media ± desviación entre semillas.",
           "Los experimentos están descritos en `README_destilacion.md`.", "",
           "## Resumen", "",
           "| Grupo | Experimento | Modelo base | Preentrenamiento | Etiquetas de entrenamiento | Parámetros | Score | Se | Sp | Acc | F1 macro | N vs anormal (score) | Se / Sp (N vs anormal) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mb_, pre_, lab_ = BASE[r["n"]]
        md.append(f"| {r['g']} | `{r['n']}` | {mb_} | {pre_} | {lab_} | {r['params_exact']:,} ({r['params']:.2f} M) | **{pm(r['sc'])}** | {pm(r['se'])} | {pm(r['sp'])} | "
                  f"{pm(r['acc'])} | {pm(r['f1'])} | {pm(r['bs'])} | {pm(r['bse'])} / {pm(r['bsp'])} |")
    md += ["", "*Binario: en `at_r15_bin` el score, Se y Sp ya son los de N vs anormal; la F1 macro y la Acc son de 2 clases, no comparables con las de 4.*", ""]
    # --- detalle por experimento
    md += ["## Detalle por experimento", "",
           "Matrices de confusión: filas = clase real, columnas = predicha; cada celda es `% de la fila (ciclos por semilla, promedio)`. "
           "La tabla por clase usa la suma de las 3 semillas.", ""]
    for r in rows:
        names = ["Normal", "Anormal"] if r["binary"] else C4
        md += [f"### `{r['n']}` — {r['desc']}", "", f"Score {pm(r['sc'])} · Se {pm(r['se'])} · Sp {pm(r['sp'])} · {r['k']} semillas · {r['params']:.2f} M parámetros", "",
               cm_table(r["cm"], names, r["k"]), "",
               "| Clase | Recall | Precisión | F1 |", "|---|---|---|---|"]
        for i, nme in enumerate(names):
            md.append(f"| {nme} | {r['rec'][i]*100:.1f} | {r['prec'][i]*100:.1f} | {r['f1c'][i]*100:.1f} |")
        md.append("")
    # --- cuantizacion
    qd = RUNS / "quant"
    md += ["## Cuantización (modelo `at_ens_rand15`, 3 semillas)", ""]
    sj = qd / "at_ens_rand15_summary.json"
    if sj.exists():
        S = json.load(open(sj))
        md += ["| Versión | Score | Se | Sp | N vs anormal | Predicciones iguales a fp32 | Tamaño (MB) |", "|---|---|---|---|---|---|---|"]
        for k, v in S.items():
            if k.startswith("lat"):
                continue
            md.append(f"| {k} | {pm([x['score'] for x in v], 2)} | {pm([x['se'] for x in v])} | {pm([x['sp'] for x in v])} | "
                      f"{pm([x['bin_score'] for x in v], 2)} | {pm([x['agree'] for x in v])} % | {np.mean([x['mb'] for x in v]):.2f} |")
        md += [""]
    for fn in ["at_ens_rand15_variants.json", "at_ens_rand15_variants2.json"]:
        if (qd / fn).exists():
            S = json.load(open(qd / fn))
            md += ["| Variante int8 | Score | Se | Sp | N vs anormal | Iguales a fp32 | Tamaño (MB) |", "|---|---|---|---|---|---|---|"]
            for k, v in S["res"].items():
                md.append(f"| {k} | {pm([x['score'] for x in v], 2)} | {pm([x['se'] for x in v])} | {pm([x['sp'] for x in v])} | "
                          f"{pm([x['bin_score'] for x in v], 2)} | {pm([x['agree'] for x in v])} % | {np.mean([x['mb'] for x in v]):.2f} |")
            md += [""]
    md += ["*La latencia no se incluye como cifra: se midió con la GPU entrenando en paralelo y la CPU compartida. "
           "Variantes: `minmax`/`percentile`/`entropy` = método de calibración; `_fl` = primera y última conv en fp32; `_f` = solo la primera.",
           "**Ojo:** `entropy` da resultados idénticos a `minmax_base` (mismo score, mismo tamaño); lo más probable es que ONNX Runtime no aplicara esa calibración, "
           "así que no cuenta como variante válida. `minmax_sin_gemm*` dejan en fp32 las capas lineales (atención por canal y clasificador), por eso pesan 13 MB.*", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    # --- figuras
    n4 = len(figs4); cols = 5; rws = int(np.ceil(n4 / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(3 * cols, 3.1 * rws)); axs = np.atleast_2d(axs)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (n, d, cm) in zip(axs.ravel(), figs4):
        ax.axis("on"); draw(ax, cm, C4, n)
    fig.suptitle("Matrices de confusión (4 clases), % por fila real, suma de 3 semillas", fontsize=11); fig.tight_layout()
    fig.savefig(OUT_FIG / "confusion_4clases.png", dpi=130); plt.close(fig)
    ref = [r for r in rows if r["n"] == "at_ens_rand15"][0]
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.4))
    draw(axs[0], collapse(ref["cm"]), ["Normal", "Anormal"], "at_ens_rand15 (4 clases colapsadas)")
    for (n, d, cm) in figsb:
        draw(axs[1], cm, ["Normal", "Anormal"], f"{n} (entrenado binario)")
    fig.tight_layout(); fig.savefig(OUT_FIG / "confusion_binario.png", dpi=130); plt.close(fig)
    print("escrito", OUT_MD, "y", OUT_FIG)


if __name__ == "__main__":
    main()
