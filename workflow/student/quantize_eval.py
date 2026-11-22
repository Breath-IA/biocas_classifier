"""Cuantizacion y medicion para edge del estudiante AudioSet (EfficientAT mn10/mn04).

Variantes: fp32 (PyTorch), fp16 (pesos a mitad), ONNX fp32 (ORT CPU) e ONNX int8 (PTQ estatico QDQ, calibrado con
ciclos de TRAIN). Mide score/se/sp en el test oficial, acuerdo de prediccion con fp32, tamano en disco y latencia
(batch 1, 8 s de log-mel, mediana). El frontend mel (STFT+mel) NO esta incluido: la entrada es el log-mel de 128x800.

Uso (desde workflow/):  python -m student.quantize_eval --name at_ens_rand15 --arch at_mn10 --seeds 0 1 2
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

from student.train_student import AT_CKPT, build_at, icbhi, icbhi_bin


class ExportWrap(torch.nn.Module):
    """features -> classifier sin los squeeze/unsqueeze dependientes del lote (se fijan al trazar con batch 1)."""
    def __init__(self, at):
        super().__init__()
        self.f, self.c = at.m.features, at.m.classifier

    def forward(self, x):
        return self.c(self.f(x))


class Calib(CalibrationDataReader):
    def __init__(self, X, inp):
        self.it = iter([{inp: x[None, None].astype(np.float32)} for x in X])

    def get_next(self):
        return next(self.it, None)


def ort_session(path, threads):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def ort_predict(sess, X, bs=16):
    inp = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {inp: X[i:i + bs, None].astype(np.float32)})[0] for i in range(0, len(X), bs)])


def latency(sess, x, n=40, warm=5):
    inp = sess.get_inputs()[0].name; feed = {inp: x[None, None].astype(np.float32)}
    for _ in range(warm):
        sess.run(None, feed)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); sess.run(None, feed); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 90))


def mb(p):
    return os.path.getsize(p) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="at_mn10")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prefix", default="mel32")
    ap.add_argument("--cache", default="runs/student_cache")
    ap.add_argument("--runs", default="runs/student")
    ap.add_argument("--ncal", type=int, default=128)
    ap.add_argument("--lat-seed", type=int, default=0, help="semilla en la que se mide latencia")
    a = ap.parse_args()
    te = np.load(f"{a.cache}/{a.prefix}_test.npz"); Xte = te["X"]; yte = te["y"]
    tr = np.load(f"{a.cache}/{a.prefix}_train.npz", mmap_mode="r")
    rng = np.random.RandomState(0); cal = np.asarray(tr["X"][np.sort(rng.choice(len(tr["y"]), a.ncal, replace=False))]).astype(np.float32)
    out = Path(a.runs) / "quant"; out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s in a.seeds:
        d = out / f"{a.name}_s{s}"; d.mkdir(exist_ok=True)
        m = build_at(a.arch, "../../ckpt_efficientat"); ck = torch.load(f"{a.runs}/{a.name}/s{s}/model.pt", map_location="cpu")
        m.load_state_dict(ck["state"]); m.eval()
        torch.save(m.state_dict(), d / "fp32.pt")
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in m.state_dict().items()}, d / "fp16.pt")
        torch.onnx.export(ExportWrap(m).eval(), torch.zeros(2, 1, 128, 800), str(d / "fp32.onnx"), input_names=["mel"], output_names=["logits"],
                          dynamic_axes={"mel": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
        quantize_static(str(d / "fp32.onnx"), str(d / "int8.onnx"), Calib(cal, "mel"), quant_format=QuantFormat.QDQ,
                        per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        # fp16: pesos a half y vuelta a float para el calculo (mide el efecto de redondear los pesos)
        mh = build_at(a.arch, "../../ckpt_efficientat"); mh.load_state_dict({k: v.float() for k, v in torch.load(d / "fp16.pt").items()}); mh.eval()
        with torch.no_grad():
            pt32 = np.concatenate([m(torch.from_numpy(Xte[i:i + 16].astype(np.float32))[:, None]).numpy() for i in range(0, len(Xte), 16)])
            pt16 = np.concatenate([mh(torch.from_numpy(Xte[i:i + 16].astype(np.float32))[:, None]).numpy() for i in range(0, len(Xte), 16)])
        sess = {"onnx_fp32": ort_session(d / "fp32.onnx", 4), "onnx_int8": ort_session(d / "int8.onnx", 4)}
        logits = {"torch_fp32": pt32, "fp16_pesos": pt16, **{k: ort_predict(v, Xte) for k, v in sess.items()}}
        ref = logits["torch_fp32"].argmax(1)
        size = {"torch_fp32": mb(d / "fp32.pt"), "fp16_pesos": mb(d / "fp16.pt"), "onnx_fp32": mb(d / "fp32.onnx"), "onnx_int8": mb(d / "int8.onnx")}
        for k, lg in logits.items():
            p = lg.argmax(1); r = icbhi(yte, p); r.update(icbhi_bin(yte, p))
            res.setdefault(k, []).append(dict(score=r["score"], se=r["se"], sp=r["sp"], bin_score=r["bin_score"],
                                              agree=float((p == ref).mean()), mb=size[k]))
        if s == a.lat_seed:
            for k in ["onnx_fp32", "onnx_int8"]:
                for th in (1, 4):
                    se_ = ort_session(d / ("fp32.onnx" if k == "onnx_fp32" else "int8.onnx"), th)
                    res.setdefault("lat_" + k, {})[f"{th}thr"] = latency(se_, Xte[0])
        print("seed", s, {k: round(v[-1]["score"], 4) for k, v in res.items() if not k.startswith("lat")}, flush=True)
    json.dump(res, open(out / f"{a.name}_summary.json", "w"), indent=1)
    print(f"\n{a.name} ({a.arch}), {len(a.seeds)} semillas, test oficial")
    for k, v in res.items():
        if k.startswith("lat"):
            print(f"  {k}: " + ", ".join(f"{t}: mediana {m_[0]:.1f} ms (p90 {m_[1]:.1f})" for t, m_ in v.items())); continue
        f = lambda q: (np.mean([x[q] for x in v]), np.std([x[q] for x in v]))
        print(f"  {k:11s} score {f('score')[0]*100:.2f}±{f('score')[1]*100:.2f}  se {f('se')[0]*100:.1f} sp {f('sp')[0]*100:.1f}  "
              f"N-vs-ab {f('bin_score')[0]*100:.2f}  acuerdo {f('agree')[0]*100:.2f}%  tamano {f('mb')[0]:.2f} MB")


if __name__ == "__main__":
    main()
