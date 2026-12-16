"""Figures (structure, preprocessing) and the English report of e20. Run after evaluate.py.

  ../../../../.venv/Scripts/python -W ignore make_report.py      # -> results/report.md, results/report.pdf (PDF printed with Microsoft Edge)
"""
import html
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                    # noqa: E402
import numpy as np                                                                 # noqa: E402
import soundfile as sf                                                             # noqa: E402
import torch                                                                       # noqa: E402
from matplotlib.patches import FancyBboxPatch                                      # noqa: E402

from evaluate import RAW, RES, features                                            # noqa: E402
from export_onnx import HERE, MODELS, load_model                                   # noqa: E402
from student import mel_cache                                                      # noqa: E402

BG, INK, MUTE = "#fcfcfb", "#0b0b0b", "#5c5b57"
COL = {"conv": "#e4e3df", "3": "#cfe2fa", "5": "#f9d9b8", "head": "#d3ecd6"}
TITLE = {"EfficientNetB0": "EfficientNet-B0, 4 classes", "MobileNetV3": "MobileNetV3-Large (EfficientAT mn10), normal vs abnormal"}


# --------------------------------------------------------------------------------- structure, read from the loaded network
def structure(name):
    m, rows, shp, mac = load_model(name), [], {}, {}

    def hook(mod, i, o):
        if isinstance(o, tuple):
            return
        shp[mod] = (tuple(i[0].shape[1:]), tuple(o.shape[1:]))
        if isinstance(mod, torch.nn.Conv2d):
            mac[mod] = mod.weight.numel() * o.shape[2] * o.shape[3]
        elif isinstance(mod, torch.nn.Linear):
            mac[mod] = mod.weight.numel()
    for q in m.modules():
        q.register_forward_hook(hook)
    with torch.no_grad():
        m(torch.zeros(1, 1, 128, 800))
    blocks = []
    for i, f in enumerate(m.features):
        inner = [c for c in f if hasattr(c, "block")] if isinstance(f, torch.nn.Sequential) and not hasattr(f, "block") else []
        blocks += [(f"features.{i}.{j}", c) for j, c in enumerate(inner)] if inner else [(f"features.{i}", f)]
    for n, b in blocks:
        se = [q for q in b.modules() if type(q).__name__ == "SqueezeExcitation"]
        ins = {id(p) for q in se for p in q.modules()}
        cv = [q for q in b.modules() if isinstance(q, torch.nn.Conv2d) and id(q) not in ins]
        dw = [q for q in cv if q.groups > 1]
        r = dict(name=n, inp=shp[b][0], out=shp[b][1], params=sum(p.numel() for p in b.parameters()), mmac=sum(mac.get(q, 0) for q in b.modules()) / 1e6)
        if dw:
            s = se[0].fc1.weight.shape[:2][::-1] if se else None
            r.update(kind="block", k=dw[0].kernel_size[0], s=dw[0].stride[0], width=dw[0].in_channels, expand=len(cv) == 3, se=tuple(s) if s else None,
                     res=dw[0].stride[0] == 1 and r["inp"] == r["out"])
        else:
            r.update(kind="conv", k=cv[0].kernel_size[0], s=cv[0].stride[0])
        rows.append(r)
    lin = [q for q in m.head.modules() if isinstance(q, torch.nn.Linear)]
    rows.append(dict(kind="head", name="classifier", inp=rows[-1]["out"], out=(lin[-1].out_features,), lin=[(q.in_features, q.out_features) for q in lin],
                     params=sum(p.numel() for p in m.head.parameters()), mmac=sum(mac[q] for q in lin) / 1e6))
    return rows


def draw_structure(name, rows, path):
    n, act = len(rows), "SiLU" if name == "EfficientNetB0" else "ReLU / Hardswish"
    fig = plt.figure(figsize=(10.4, .405 * n + 3.3), facecolor=BG)
    H = n + 7.6; ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(H, 0); ax.axis("off")

    def box(x, y, w, h, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.35", mutation_aspect=H / 100 * 10.4 / fig.get_figheight(), fc=c, ec="none"))
    T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(fontsize=9, va="center", color=INK), **k})                # noqa: E731
    T(3, .6, TITLE[name], fontsize=14, weight="bold")
    T(3, 1.4, f"{sum(r['params'] for r in rows):,} parameters, {sum(r['mmac'] for r in rows):.0f} million multiply-accumulates per cycle", color=MUTE)
    y0 = 3.25
    for x, s, ha in ((3, "Layer", "left"), (17, "Operation", "left"), (75.5, "Output (C×F×T)", "center"), (88.5, "Parameters", "right"), (97, "MMACs", "right")):
        T(x, y0 - .95, s, color=MUTE, ha=ha, fontsize=8.5)
    T(3, y0 - .3, "input"); box(17, y0 - .62, 49, .64, "#ffffff"); T(18, y0 - .3, "log-mel" + (", then (x − mean) / std" if name == "EfficientNetB0" else "")); T(75.5, y0 - .3, "1×128×800", ha="center")
    for i, r in enumerate(rows):
        y = y0 + .2 + i
        if r["kind"] == "block":
            s = ("1×1 expand to " + str(r["width"]) + " → " if r["expand"] else "") + f"{r['k']}×{r['k']} depthwise" + (", stride 2" if r["s"] == 2 else "")
            s += (f" → SE {r['se'][0]}→{r['se'][1]}" if r["se"] else "") + f" → 1×1 to {r['out'][0]}"; c = COL[str(r["k"])]
        elif r["kind"] == "conv":
            s, c = f"{r['k']}×{r['k']} convolution" + (", stride 2" if r["s"] == 2 else "") + f", {r['out'][0]} channels", COL["conv"]
        else:
            s, c = "average pool → " + " → Hardswish → ".join(f"linear {a}→{b}" for a, b in r["lin"]) + " → softmax", COL["head"]
        box(17, y, 49, .8, c); T(3, y + .4, r["name"]); T(18, y + .4, s)
        if r.get("res"):
            T(67, y + .4, "+", fontsize=13, weight="bold", color="#2a78d6", ha="left")
        T(75.5, y + .4, "×".join(map(str, r["out"])) if len(r["out"]) > 1 else f"{r['out'][0]} classes", ha="center")
        T(88.5, y + .4, f"{r['params']:,}", ha="right"); T(97, y + .4, f"{r['mmac']:.2f}", ha="right")
    y = y0 + n + .75
    for x, c, s in ((3, COL["conv"], "standard convolution"), (25, COL["3"], "block, 3×3 depthwise"), (47, COL["5"], "block, 5×5 depthwise"), (69, COL["head"], "classifier")):
        box(x, y, 2.4, .5, c); T(x + 3.2, y + .25, s, fontsize=8.5)
    T(3, y + 1.1, "+", fontsize=13, weight="bold", color="#2a78d6"); T(6.2, y + 1.1, "residual connection: the block's input is added to its output", fontsize=8.5)
    T(3, y + 2.0, f"Inside a block: 1×1 expansion (BN, {act}) → depthwise (BN, {act}) → SE, where shown → 1×1 projection (BN, no activation).", fontsize=8.5, color=MUTE)
    T(3, y + 2.7, "SE = squeeze-and-excitation: global average → reduce → restore → sigmoid, one gain per channel. C×F×T = channels × frequency × time.", fontsize=8.5, color=MUTE)
    fig.savefig(path, dpi=170, facecolor=BG); plt.close(fig)


# --------------------------------------------------------------------------------- preprocessing, with one real test cycle
def draw_preprocessing(path):
    zs = {n: features(n) for n in MODELS}; z = zs["MobileNetV3"]
    for i in np.flatnonzero(z["y"] == 3):                                           # first "both" cycle of about 3 s: the looping is visible
        s, e = next(r[:2] for r in np.loadtxt(RAW / "txt" / f"{z['rec'][i]}.txt", ndmin=2) if np.isclose(r[0], z["t0"][i]))
        if 2.6 <= e - s <= 3.4:
            break
    x, sr = sf.read(RAW / "wav" / f"{z['rec'][i]}.wav", dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    f = mel_cache.Fraction(16000, sr).limit_denominator(1000)
    xr = mel_cache.fade(mel_cache.resample_poly(x, f.numerator, f.denominator).astype(np.float32), 1000, 1000)
    c8 = mel_cache.cut_pad(xr[int(s * 16000):int(e * 16000)])

    fig = plt.figure(figsize=(11, 11.6), facecolor=BG)
    def wave(r, t, v, title):                                                       # noqa: E306
        a = fig.add_axes(r, facecolor=BG); a.plot(t, v, lw=.5, color="#2a78d6"); a.set_xlim(t[0], t[-1]); a.set_yticks([]); a.spines[["top", "right", "left"]].set_visible(False)
        a.set_title(title, loc="left", fontsize=10.5, weight="bold"); a.set_xlabel("seconds", fontsize=8.5, labelpad=1); a.tick_params(labelsize=8.5); return a
    a = wave([.06, .895, .88, .065], np.arange(len(xr)) / 16000, xr, "1. Recording: mono, resampled to 16 or 32 kHz, 1/16 s fade at both ends")
    a.axvspan(s, e, color="#eb6834", alpha=.3, lw=0); a.annotate("one annotated cycle", (e, a.get_ylim()[1] * .8), xytext=(4, 0), textcoords="offset points", fontsize=8.5, va="center")
    a = wave([.06, .765, .88, .065], np.arange(len(c8)) / 16000, c8, f"2. Cycle of {e - s:.1f} s repeated to fill 8 s, 1/16 s fade-out (longer cycles are cut to 8 s)")
    for k in range(1, int(8 / (e - s)) + 1):
        a.axvline(k * (e - s), color=MUTE, lw=1, ls=(0, (3, 2)))
    steps = {"EfficientNetB0": ["16 kHz", "Power STFT\nn_fft 400, hop 160\nHann 400", "128 mel bands\n20–8000 Hz\ntriangular", "ln(mel + 1e-6)", "(x − (−7.967)) / 4.189\nalready inside\nthe .onnx"],
             "MobileNetV3": ["32 kHz", "Pre-emphasis\ny[n] = x[n] − 0.97·x[n−1]", "Power STFT\nn_fft 1024, hop 320\nHann 800", "128 mel bands\n0–15000 Hz\nKaldi", "(ln(mel + 1e-5)\n+ 4.5) / 5"]}
    for (n, st), top, t, lim in zip(steps.items(), (.70, .345), ("3a. Front end of EfficientNet-B0", "3b. Front end of MobileNetV3"), ((20, 8000), (0, 15000))):
        b = fig.add_axes([0, 0, 1, 1]); b.set_xlim(0, 1); b.set_ylim(0, 1); b.axis("off"); b.patch.set_alpha(0)
        b.text(.06, top, t, fontsize=10.5, weight="bold", va="center")
        w, g = .156, .025
        for j, q in enumerate(st):
            x0 = .06 + j * (w + g)
            b.add_patch(FancyBboxPatch((x0, top - .077), w, .058, boxstyle="round,pad=0,rounding_size=.006", fc="#cfe2fa", ec="none"))
            b.text(x0 + w / 2, top - .048, q, ha="center", va="center", fontsize=8.6)
            if j < 4:
                b.annotate("", (x0 + w + g - .003, top - .048), (x0 + w + .003, top - .048), arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=1.2))
        M = zs[n]["X"][i].astype(np.float32); ax = fig.add_axes([.10, top - .29, .78, .185])
        im = ax.imshow(M, origin="lower", aspect="auto", cmap="Blues", extent=[0, 8, 0, 128], vmin=np.percentile(M, 2), vmax=np.percentile(M, 99.8), interpolation="nearest")
        h2m, m2h = ((lambda h: 2595 * np.log10(1 + h / 700)), None) if n == "EfficientNetB0" else ((lambda h: 1127 * np.log(1 + h / 700)), None)
        tk = [100, 500, 1000, 2000, 4000, 8000] if n == "EfficientNetB0" else [100, 500, 1000, 2000, 4000, 8000, 15000]
        ax.set_yticks([(h2m(h) - h2m(lim[0])) / (h2m(lim[1]) - h2m(lim[0])) * 128 for h in tk], [f"{h:,}" for h in tk]); ax.tick_params(labelsize=8.5, length=2)
        ax.set_ylabel("Hz (mel scale)", fontsize=8.5); ax.set_xlabel("seconds   (network input: 128 bands × 800 frames, one frame every 10 ms)", fontsize=8.5, labelpad=1); ax.spines[:].set_visible(False)
        cb = fig.colorbar(im, cax=fig.add_axes([.895, top - .29, .012, .185])); cb.ax.tick_params(labelsize=8, length=2); cb.outline.set_visible(False); cb.set_label("log-mel value", fontsize=8.5)
    fig.savefig(path, dpi=160, facecolor=BG); plt.close(fig)
    return z["rec"][i], float(s), float(e)


# --------------------------------------------------------------------------------- report: the same blocks go to .md and .pdf
def to_md(B):
    o = []
    for k, *v in B:
        if k == "table":
            o += ["| " + " | ".join(v[0]) + " |", "|" + "---|" * len(v[0])] + ["| " + " | ".join(map(str, r)) + " |" for r in v[1]]
        elif k == "img":
            o.append(f"![{v[1]}]({v[0]})")
        elif k == "imgs":
            o.append(" ".join(f"![{Path(f).stem}]({f})" for f in v[0]))
        elif k == "ul":
            o += [f"- {q}" for q in v[0]]
        elif k == "code":
            o += ["```bash", v[0], "```"]
        else:
            o.append({"h1": "# ", "h2": "## ", "h3": "### ", "p": ""}[k] + v[0])
        o.append("")
    return "\n".join(o)


def to_html(B):
    t = lambda s: re.sub(r"`(.+?)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(s), quote=False)))     # noqa: E731
    o = ["""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>e20: model report</title><style>@page{size:A4;margin:15mm 14mm}
body{font:10.2pt/1.45 "Segoe UI",Arial,sans-serif;color:#0b0b0b}h1{font-size:19pt;margin:0 0 6pt}h2{font-size:14pt;margin:16pt 0 5pt}h3{font-size:11.5pt;margin:11pt 0 4pt}
h2,h3{break-after:avoid}table{border-collapse:collapse;width:100%;font-size:9pt;margin:5pt 0 9pt;break-inside:avoid}th,td{border-bottom:1px solid #d5d4cf;padding:3pt 5pt;text-align:left}
th{border-bottom:1.5px solid #5c5b57}figure{margin:6pt 0;break-inside:avoid;text-align:center}img{max-width:100%;max-height:235mm}img[src^=prep]{max-height:156mm}.row{display:flex;align-items:center;justify-content:center;gap:8mm}
.row img{max-width:48%;max-height:80mm}code{font:8.8pt Consolas,monospace}pre{background:#f3f2ee;padding:6pt;font:8.4pt Consolas,monospace;white-space:pre-wrap;break-inside:avoid}li{margin:2pt 0}.pb{break-before:page}</style><body>"""]
    for k, *v in B:
        if k == "table":
            o.append("<table><tr>" + "".join(f"<th>{t(c)}</th>" for c in v[0]) + "</tr>" + "".join("<tr>" + "".join(f"<td>{t(c)}</td>" for c in r) + "</tr>" for r in v[1]) + "</table>")
        elif k == "img":
            o.append(f'<figure><img src="{v[0]}" alt="{html.escape(v[1])}"></figure>')
        elif k == "imgs":
            o.append('<div class="row">' + "".join(f'<img src="{f}" alt="{Path(f).stem}">' for f in v[0]) + "</div>")
        elif k == "ul":
            o.append("<ul>" + "".join(f"<li>{t(q)}</li>" for q in v[0]) + "</ul>")
        elif k == "code":
            o.append(f"<pre>{html.escape(v[0])}</pre>")
        else:
            o.append(f"<{k}{' class=pb' if len(v) > 1 else ''}>{t(v[0])}</{k}>")
    return "\n".join(o)


def main():
    R = json.load(open(RES / "metrics.json")); S = {}
    for n in MODELS:
        S[n] = structure(n); draw_structure(n, S[n], RES / f"structure_{n}.png")
        print(n, sum(r["params"] for r in S[n]), round(sum(r["mmac"] for r in S[n]), 1), "blocks", sum(r["kind"] == "block" for r in S[n]), "residual", sum(bool(r.get("res")) for r in S[n]))
    ex = draw_preprocessing(RES / "preprocessing.png"); print("example cycle", ex)
    E, M = R["EfficientNetB0"], R["MobileNetV3"]
    ci = lambda r, k: f"{r['ci95'][k][0]:.1f}–{r['ci95'][k][1]:.1f}"                                               # noqa: E731
    size = lambda n: f"{(HERE / 'onnx' / MODELS[n]['file']).stat().st_size / 1e6:.1f} MB"                         # noqa: E731
    par = lambda n: f"{sum(r['params'] for r in S[n]):,}"                                                         # noqa: E731
    mm = lambda n: f"{sum(r['mmac'] for r in S[n]):.0f} million"                                                  # noqa: E731

    def cmt(r):
        return ("table", ["True \\ predicted", *[c.capitalize() for c in r["classes"]]],
                [[f"**{c.capitalize()}** (n={sum(q)})", *[f"{v} ({100 * v / sum(q):.1f} %)" for v in q]] for c, q in zip(r["classes"], r["confusion"])])
    (tn, fp), (fn, tp) = M["confusion"]
    B = [("h1", "Respiratory sound classifiers: model report"),
         ("p", "This report describes two small neural networks that classify one respiratory cycle (one breath) from a lung sound recording, and their results on the official ICBHI 2017 test set. "
               "**MobileNetV3** decides whether the cycle is normal or abnormal. **EfficientNet-B0** names the sound: normal, crackle, wheeze, or both."),
         ("h2", "1. Summary"),
         ("table", ["", "MobileNetV3 (normal vs abnormal)", "EfficientNet-B0 (4 classes)"], [
             ["Score on the test set", f"**{M['Score']:.1f}** (95 % interval {ci(M, 'Score')})", f"**{E['Score']:.1f}** (95 % interval {ci(E, 'Score')})"],
             ["Sensitivity (Se)", f"{M['Se']:.1f}", f"{E['Se']:.1f}"], ["Specificity (Sp)", f"{M['Sp']:.1f}", f"{E['Sp']:.1f}"],
             ["Trainable parameters", par("MobileNetV3"), par("EfficientNetB0")], ["Multiply-accumulates per cycle", mm("MobileNetV3"), mm("EfficientNetB0")],
             ["Pre-trained on", "AudioSet", "ImageNet"], ["File", f"`{M['file']}`, {size('MobileNetV3')}", f"`{E['file']}`, {size('EfficientNetB0')}"]]),
         ("p", "Score = (Se + Sp) / 2. Sp is the share of normal cycles recognised as normal. Se is the share of abnormal cycles classified correctly; with 4 classes the exact type must be right. "
               "The two Scores therefore measure different tasks and should not be compared directly (section 4.3 compares them on the same task)."),
         ("ul", [f"MobileNetV3 detects {tp} of {tp + fn} abnormal cycles ({M['Se']:.0f} %) and raises a false alarm on {fp} of {tn + fp} normal cycles ({100 - M['Sp']:.0f} %).",
                 f"EfficientNet-B0 is good at recognising normal cycles but weak on wheezes ({E['per_class'][2]['recall']:.0f} % recognised) and on cycles with both sounds ({E['per_class'][3]['recall']:.0f} %).",
                 "Neither model is accurate enough to be used alone for a medical decision."]),
         ("h2", "2. Preprocessing", 1),
         ("p", "Both networks receive an image of the sound: a log-mel spectrogram of 128 frequency bands × 800 time frames (8 s). **Each network has its own front end and they are not interchangeable.** "
               f"The figure follows one real test cycle that contains both crackles and wheezes (recording `{ex[0]}`, {ex[1]:.2f}–{ex[2]:.2f} s)."),
         ("img", "preprocessing.png", "Preprocessing steps with a real cycle"),
         ("ul", ["The STFT is centred with reflection padding, and its power |X|² is used. The 801st frame is dropped.",
                 "The EfficientNet-B0 normalisation (mean −7.967, standard deviation 4.189, from the training set) is inside its `.onnx` file. Feed the plain log-mel and do not normalise it again.",
                 f"The dark vertical lines at {ex[2] - ex[1]:.1f} s and {2 * (ex[2] - ex[1]):.1f} s are the joins between repetitions of the cycle, not lung sounds.",
                 "The white horizontal lines in 3a are 3 of the 128 bands (numbers 2, 7 and 16, counting from 0) that are always empty: at low frequency those filters are narrower than the spacing of the FFT. The network was trained this way, so keep them.",
                 "Of the 381 test recordings, 58 were made at 4 kHz and 6 at 10 kHz (the rest at 44.1 kHz). At 4 kHz there is no real energy above 2 kHz, whatever the front end.",
                 "Code: `workflow/student/mel_cache.py` (16 kHz), `workflow/student/mel_cache_at.py` and `mel_frontend.py` (32 kHz)."]),
         ("h2", "3. Structure", 1), ("h3", "3.1 MobileNetV3"),
         ("p", "An input convolution, 15 inverted-residual blocks, a 1×1 convolution, global pooling and a two-layer classifier. ReLU is used in `features.1` to `features.6`; Hardswish elsewhere. Eight blocks include squeeze-and-excitation (SE)."),
         ("img", "structure_MobileNetV3.png", "Structure of MobileNetV3"),
         ("h3", "3.2 EfficientNet-B0", 1),
         ("p", "An input convolution, 16 MBConv blocks, all with squeeze-and-excitation, a 1×1 convolution, global pooling and one linear layer."),
         ("img", "structure_EfficientNetB0.png", "Structure of EfficientNet-B0"),
         ("h3", "3.3 Training"),
         ("p", "Both were trained by distillation on the official training set (4142 cycles): they imitate the probabilities given by an ensemble of BTS teacher models, picking one of 15 teachers at random for each sample, without the original labels. "
               "AdamW, 30 epochs, batch 32, learning rate 3e-4 (MobileNetV3) and 5e-4 (EfficientNet-B0), with SpecAugment and mixup inside each class. The last epoch is kept."),
         ("h2", "4. Evaluation", 1),
         ("p", f"The exported `.onnx` files were run on the official ICBHI 2017 test set: {M['n_test']} cycles from {M['n_patients']} patients (1579 normal, 649 crackle, 385 wheeze, 143 both). The predicted class is the one with the highest probability; no threshold was adjusted."),
         ("h3", "4.1 MobileNetV3: normal vs abnormal"), cmt(M),
         ("table", ["Score", "Se", "Sp", "Accuracy", "AUC", "Precision (abnormal)", "F1 (abnormal)"], [[f"**{M['Score']:.1f}**", f"{M['Se']:.1f}", f"{M['Sp']:.1f}", f"{M['Acc']:.1f}", f"{M['AUC_abnormal']:.3f}", f"{M['per_class'][1]['precision']:.1f}", f"{M['per_class'][1]['f1']:.1f}"]]),
         ("p", "Abnormal cycles detected, by type: " + ", ".join(f"{k} {M['detected_by_type'][k]:.0f} %" for k in ("crackle", "wheeze", "both")) + "."),
         ("h3", "4.2 EfficientNet-B0: 4 classes"), cmt(E),
         ("table", ["Class", "Cycles", "Recall", "Precision", "F1"], [[q["cls"].capitalize(), q["n"], f"{q['recall']:.1f}", f"{q['precision']:.1f}", f"{q['f1']:.1f}"] for q in E["per_class"]]),
         ("p", f"The most frequent error is calling an abnormal cycle normal: {E['confusion_binary'][1][0]} of 1177. Cycles with both sounds are seldom recognised as such, partly because there are few of them (363 in training)."),
         ("imgs", ["confusion_MobileNetV3.png", "confusion_EfficientNetB0.png"]),
         ("h3", "4.3 Both models on the same task"),
         ("p", "Counting crackle, wheeze and both as abnormal, EfficientNet-B0 can also answer the normal vs abnormal question:"),
         ("table", ["Model", "Score", "95 % interval", "Se", "Sp", "AUC"], [
             ["MobileNetV3", f"{M['Score']:.1f}", ci(M, "Score"), f"{M['Se']:.1f}", f"{M['Sp']:.1f}", f"{M['AUC_abnormal']:.3f}"],
             ["EfficientNet-B0, grouped", f"{E['binary']['Score']:.1f}", ci(E, "Score_binary"), f"{E['binary']['Se']:.1f}", f"{E['binary']['Sp']:.1f}", f"{E['AUC_abnormal']:.3f}"]]),
         ("p", "The overall performance is practically the same. The balance differs: MobileNetV3 finds more abnormal cycles; EfficientNet-B0 raises fewer false alarms."),
         ("h3", "4.4 Reading these numbers"),
         ("ul", ["Each file is one training run out of three (EfficientNet-B0 seed 1, MobileNetV3 seed 0). The averages over three runs given in the architecture document are 62.1 ± 0.3 and 67.4 ± 0.3; use those to compare with other work.",
                 "The 95 % intervals come from resampling the 49 test patients 2000 times. They are wide because there are few patients.",
                 "Patients 156 and 218 have recordings in both the training and the test set. This is a property of the official split.",
                 "All data come from one dataset. Performance with other patients, stethoscopes or rooms has not been measured."]),
         ("h2", "5. ONNX files"),
         ("table", ["", "Name", "Shape", "Content"], [["Input", "`mel`", "(batch, 1, 128, 800), float32", "log-mel of the cycle, section 2"], ["Output", "`logits`", "(batch, classes)", "values before softmax"], ["Output", "`prob`", "(batch, classes)", "probabilities; the decision is the largest"]]),
         ("p", "Class order: MobileNetV3 = normal, abnormal. EfficientNet-B0 = normal, crackle, wheeze, both. It is also stored in the file's metadata. ONNX opset 17, 32-bit floats, any batch size."),
         ("code", "python export_onnx.py      # model.pt -> onnx/\npython evaluate.py         # test set results -> results/metrics.json\npython make_report.py      # figures and this report"),
         ("p", "Checks made:"),
         ("ul", ["On the whole test set, the `.onnx` files give the same confusion matrices as the PyTorch models in 32-bit precision.",
                 f"The metrics delivered with the models differ by at most {max(E['max_cell_difference'], M['max_cell_difference'])} cycles per cell (Scores 67.8 and 62.4). They had been computed in 16-bit mixed precision, which changes a few borderline cycles.",
                 "ONNX Runtime is not available for the Python version of this PC. The graphs were executed node by node with PyTorch and checked against ONNX's reference implementation on 24 real cycles per model (largest difference "
                 f"{max(E['max_diff_vs_onnx_reference'], M['max_diff_vs_onnx_reference']):.0e}). They have not been run in ONNX Runtime itself."]),
         ("p", "Note on the architecture document (`ARQUITECTURA_MEJORES_MODELOS.pdf`): its parameter counts, operation counts and block tables match the files. Its section 6 gives a teacher temperature of T = 4, but in the training code this recipe uses the teacher probabilities without temperature (T = 1).")]
    (RES / "report.md").write_text(to_md(B), encoding="utf-8")
    h = RES / "report.html"; h.write_text(to_html(B), encoding="utf-8"); pdf = RES / "report.pdf"; pdf.unlink(missing_ok=True)
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    if edge.exists():
        subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", h.as_uri()], timeout=120, capture_output=True)
    h.unlink(); print("report.pdf:", pdf.exists())


if __name__ == "__main__":
    main()
