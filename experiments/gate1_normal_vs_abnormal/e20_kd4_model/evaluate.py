"""Evaluate the exported .onnx files on the official ICBHI 2017 test (2756 cycles, 49 patients). Nothing is trained or chosen here.

  ../../../../.venv/Scripts/python -W ignore evaluate.py       # needs data/icbhi/raw_data and onnx/ (run export_onnx.py first)

Uses onnxruntime if installed. Otherwise the graph is executed node by node with torch (OnnxTorch) and checked against
onnx.reference, ONNX's reference implementation, on real cycles. Writes results/metrics.json, results/confusion_*.png.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnx
import soundfile as sf
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from scipy.signal import resample_poly

from export_onnx import HERE, MODELS
from student import mel_cache, mel_cache_at                                      # front ends used in training
from student.mel_frontend import frontend
from student.report_kd4_local import cm_of, draw

RAW, CACHE, RES = HERE.parents[2] / "data/icbhi/raw_data/test", HERE / "cache", HERE / "results"


def cycles(mod):
    """Every annotated test cycle as 8 s of audio at mod.SR, with label, recording and start time."""
    X, y, rec, t0 = [], [], [], []
    for txt in sorted((RAW / "txt").glob("*.txt")):
        x, sr = sf.read(RAW / "wav" / f"{txt.stem}.wav", dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        f = Fraction(mod.SR, sr).limit_denominator(1000)
        x = mod.fade(resample_poly(x, f.numerator, f.denominator).astype(np.float32), mod.FADE, mod.FADE)
        for s, e, c, w in np.loadtxt(txt, ndmin=2)[:, :4]:
            seg = x[min(int(s * mod.SR), len(x)):min(int(e * mod.SR), len(x))]
            if len(seg):
                X.append(mod.cut_pad(seg)); y.append(int(c) + 2 * int(w)); rec.append(txt.stem); t0.append(s)
    return X, np.array(y), np.array(rec), np.array(t0)


def features(name):
    p = CACHE / f"{name}_test.npz"
    if not p.exists():
        CACHE.mkdir(exist_ok=True)
        mod = mel_cache if name == "EfficientNetB0" else mel_cache_at
        x, y, rec, t0 = cycles(mod)
        if mod is mel_cache:
            fb = mel_cache.mel_filterbank(); f = lambda b: mel_cache.logmel(b, fb)                                # noqa: E731
        else:
            fe = frontend()[0]; f = lambda b: fe(torch.from_numpy(b))[:, :, :800].detach().numpy().astype(np.float16)     # noqa: E731
        np.savez(p, X=np.concatenate([f(np.stack(x[i:i + 32])) for i in range(0, len(x), 32)]), y=y, rec=rec, t0=t0)
    return np.load(p)


class OnnxTorch:
    """Minimal executor for these two graphs: reads nodes and weights from the .onnx file, computes with torch."""
    def __init__(self, path, dev):
        g = onnx.load(str(path)).graph
        T = lambda t: torch.from_numpy(numpy_helper.to_array(t).copy()).to(dev)                                   # noqa: E731
        self.init, self.dev, self.nodes, self.out = {t.name: T(t) for t in g.initializer}, dev, [], [o.name for o in g.output]
        for n in g.node:
            a = {k.name: onnx.helper.get_attribute_value(k) for k in n.attribute}
            if n.op_type == "Constant":
                self.init[n.output[0]] = T(a["value"])
            else:
                self.nodes.append((n.op_type, list(n.input), list(n.output), a))

    def op(self, k, x, a):
        if k == "Conv":
            p = a.get("pads", [0] * 4); assert p[:2] == p[2:] and a.get("auto_pad", b"NOTSET") == b"NOTSET"
            return F.conv2d(x[0], x[1], x[2] if len(x) > 2 else None, a.get("strides", 1), p[:2], a.get("dilations", 1), a.get("group", 1))
        if k == "Gemm":
            assert a.get("transB") and not a.get("transA") and a.get("alpha", 1) == a.get("beta", 1) == 1
            return x[0] @ x[1].T + x[2]
        ax = lambda i=1: (x[i].tolist() if len(x) > i else list(a["axes"]))                                       # noqa: E731
        if k == "ReduceMean":
            return x[0].mean(ax(), keepdim=bool(a.get("keepdims", 1)))
        if k == "ReduceMax":
            return x[0].amax(ax(), keepdim=bool(a.get("keepdims", 1)))
        if k == "Unsqueeze":
            r = x[0]
            for i in sorted(ax()):
                r = r.unsqueeze(i)
            return r
        if k == "Squeeze":
            return x[0].squeeze(tuple(ax()))
        if k == "Gather":
            d, s = a.get("axis", 0), list(x[0].shape)
            return torch.index_select(x[0], d, x[1].reshape(-1)).reshape(s[:d] + list(x[1].shape) + s[d + 1:])
        if k == "Reshape":
            return x[0].reshape([x[0].shape[i] if d == 0 else d for i, d in enumerate(x[1].tolist())])
        return {"Add": lambda: x[0] + x[1], "Sub": lambda: x[0] - x[1], "Mul": lambda: x[0] * x[1], "Div": lambda: x[0] / x[1],
                "Relu": lambda: F.relu(x[0]), "HardSwish": lambda: F.hardswish(x[0]), "Sigmoid": lambda: torch.sigmoid(x[0]),
                "GlobalAveragePool": lambda: x[0].mean((2, 3), keepdim=True), "Flatten": lambda: x[0].flatten(a.get("axis", 1)),
                "Softmax": lambda: torch.softmax(x[0], a.get("axis", -1)), "Concat": lambda: torch.cat(x, a["axis"]),
                "Shape": lambda: torch.tensor(x[0].shape, device=self.dev)}[k]()

    @torch.no_grad()
    def __call__(self, mel):
        v = dict(self.init, mel=torch.from_numpy(mel).to(self.dev))
        for k, i, o, a in self.nodes:
            v[o[0]] = self.op(k, [v[n] for n in i if n], a)
        return v["prob"].cpu().numpy()


def runner(path):
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return (lambda x: s.run(["prob"], {"mel": x})[0]), "onnxruntime"
    except ImportError:
        return OnnxTorch(path, torch.device("cuda" if torch.cuda.is_available() else "cpu")), "graph executed with torch"


def score(cm):
    sp, se = cm[0, 0] / cm[0].sum(), np.trace(cm[1:, 1:]) / cm[1:].sum()
    return dict(Score=50 * (se + sp), Se=100 * se, Sp=100 * sp, Acc=100 * np.trace(cm) / cm.sum())


def collapse(cm):
    return np.array([[cm[0, 0], cm[0, 1:].sum()], [cm[1:, 0].sum(), cm[1:, 1:].sum()]])


def main():
    from onnx.reference import ReferenceEvaluator
    from sklearn.metrics import roc_auc_score
    RES.mkdir(exist_ok=True); out = {}
    ref32 = np.load(HERE.parents[2] / "workflow/runs/student_cache/mel32_test.npz")
    for name, c in MODELS.items():
        z = features(name); X, y, k = z["X"], z["y"], len(c["classes"])
        assert (y == ref32["y"]).all() and (z["rec"] == ref32["stems"]).all() and np.allclose(z["t0"], ref32["start_s"])
        if name == "MobileNetV3":
            print("log-mel equal to the repository's test cache:", np.array_equal(X, ref32["X"]), flush=True)
        path = HERE / "onnx" / c["file"]; run, how = runner(path)
        P = np.concatenate([run(X[i:i + 32].astype(np.float32)[:, None]) for i in range(0, len(X), 32)])
        pick = np.random.default_rng(0).choice(len(X), 24, replace=False)
        R = ReferenceEvaluator(str(path)).run(["prob"], {"mel": X[pick].astype(np.float32)[:, None]})[0]
        dif = float(np.abs(R - P[pick]).max()); assert dif < 1e-3, dif
        t, q = (y if k == 4 else (y > 0).astype(int)), P.argmax(1); cm = cm_of(t, q, k)
        old = np.array(json.load(open(HERE / name / "test_metrics.json"))["confusion"])
        pat = np.array([s.split("_")[0] for s in z["rec"]]); u = np.unique(pat); ix = [np.flatnonzero(pat == p) for p in u]; g = np.random.default_rng(0); B = []
        for _ in range(2000):
            i = np.concatenate([ix[j] for j in g.integers(0, len(u), len(u))]); b = cm_of(t[i], q[i], k); s, s2 = score(b), score(collapse(b))
            B.append([s["Score"], s["Se"], s["Sp"], s2["Score"], s2["Se"]])
        pr, rc = np.diag(cm) / np.maximum(cm.sum(0), 1) * 100, np.diag(cm) / cm.sum(1) * 100
        out[name] = dict(file=c["file"], runner=how, max_diff_vs_onnx_reference=dif, classes=c["classes"], confusion=cm.tolist(), **score(cm),
                         confusion_binary=collapse(cm).tolist(), binary=score(collapse(cm)), AUC_abnormal=float(roc_auc_score(y > 0, 1 - P[:, 0])),
                         per_class=[dict(cls=n, n=int(cm[i].sum()), recall=rc[i], precision=pr[i], f1=2 * pr[i] * rc[i] / max(pr[i] + rc[i], 1e-9)) for i, n in enumerate(c["classes"])],
                         detected_by_type={n: float((q[y == j] > 0).mean() * 100) for j, n in enumerate(["normal", "crackle", "wheeze", "both"])},
                         ci95=dict(zip(["Score", "Se", "Sp", "Score_binary", "Se_binary"], np.percentile(B, [2.5, 97.5], axis=0).T.tolist())),
                         delivered_confusion=old.tolist(), max_cell_difference=int(np.abs(cm - old).max()), n_test=len(y), n_patients=len(u))
        np.savez(CACHE / f"{name}_probs.npz", P=P, y=y, rec=z["rec"])
        draw([(f"{name}: Score {score(cm)['Score']:.1f}", cm)], [n.capitalize() for n in c["classes"]], RES / f"confusion_{name}.png", 1, 5.0 if k == 4 else 3.6)
        print(name, how, f"ref diff {dif:.1e}", cm.tolist(), {a: round(b, 2) for a, b in score(cm).items()}, "binary", collapse(cm).tolist(),
              "max cell diff vs delivered", out[name]["max_cell_difference"], flush=True)
    json.dump(out, open(RES / "metrics.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
