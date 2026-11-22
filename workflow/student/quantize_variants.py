"""Variantes de PTQ int8 sobre los fp32.onnx ya exportados por quantize_eval (calibracion y capas excluidas).

Uso (desde workflow/):  python -m student.quantize_variants --name at_ens_rand15
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

from student.quantize_eval import Calib, mb, ort_predict, ort_session, latency
from student.train_student import icbhi, icbhi_bin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ncal", type=int, default=256)
    ap.add_argument("--cache", default="runs/student_cache")
    ap.add_argument("--runs", default="runs/student")
    a = ap.parse_args()
    te = np.load(f"{a.cache}/mel32_test.npz"); Xte, yte = te["X"], te["y"]
    tr = np.load(f"{a.cache}/mel32_train.npz", mmap_mode="r")
    rng = np.random.RandomState(0); cal = np.asarray(tr["X"][np.sort(rng.choice(len(tr["y"]), a.ncal, replace=False))]).astype(np.float32)
    res, lat = {}, {}
    for s in a.seeds:
        d = Path(a.runs) / "quant" / f"{a.name}_s{s}"
        g = onnx.load(d / "fp32.onnx").graph
        conv = [n.name for n in g.node if n.op_type == "Conv"]; gemm = [n.name for n in g.node if n.op_type == "Gemm"]
        ref = ort_predict(ort_session(d / "fp32.onnx", 4), Xte).argmax(1)
        V = {  # nombre: (metodo de calibracion, nodos excluidos)
            "minmax_fl":          (CalibrationMethod.MinMax, [conv[0], conv[-1]]),        # solo primera/ultima conv en fp32
            "perc_fl":            (CalibrationMethod.Percentile, [conv[0], conv[-1]]),
            "perc_f":             (CalibrationMethod.Percentile, [conv[0]]),               # solo la primera conv
        }
        for k, (cm, ex) in V.items():
            p = d / f"int8_{k}.onnx"
            quantize_static(str(d / "fp32.onnx"), str(p), Calib(cal, "mel"), quant_format=QuantFormat.QDQ, per_channel=True,
                            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, calibrate_method=cm, nodes_to_exclude=ex)
            pr = ort_predict(ort_session(p, 4), Xte).argmax(1); r = icbhi(yte, pr); r.update(icbhi_bin(yte, pr))
            res.setdefault(k, []).append(dict(score=r["score"], se=r["se"], sp=r["sp"], bin_score=r["bin_score"], agree=float((pr == ref).mean()), mb=mb(p)))
            if s == a.seeds[0]:
                lat[k] = latency(ort_session(p, 4), Xte[0])[0]
            print("seed", s, k, round(r["score"], 4), flush=True)
    json.dump({"res": res, "lat_4thr_ms": lat}, open(Path(a.runs) / "quant" / f"{a.name}_variants2.json", "w"), indent=1)
    print("\nRESUMEN")
    for k, v in res.items():
        f = lambda q: (np.mean([x[q] for x in v]), np.std([x[q] for x in v]))
        print(f"  {k:19s} score {f('score')[0]*100:.2f}±{f('score')[1]*100:.2f}  se {f('se')[0]*100:.1f} sp {f('sp')[0]*100:.1f}  "
              f"N-vs-ab {f('bin_score')[0]*100:.2f}  acuerdo {f('agree')[0]*100:.1f}%  {f('mb')[0]:.2f} MB  lat4 {lat[k]:.1f} ms")


if __name__ == "__main__":
    main()
