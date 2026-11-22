"""Cache de log-mel por ciclo para el estudiante preentrenado (16 kHz, 8 s, 128 mel, 25/10 ms).

Mismo recorrido y mismo orden de ciclos que teacher/bts_teacher.py, de modo que la fila i
del cache coincide con la fila i del volcado del profesor (se verifica al final).

Uso (desde workflow/):  python -m student.mel_cache --split train|test
"""
import argparse
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR, SECS = 16000, 8
TARGET = SR * SECS
FADE = SR // 16
N_FFT, HOP, N_MELS, FMIN, FMAX = 400, 160, 128, 20.0, 8000.0


def mel_filterbank() -> torch.Tensor:
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(FMIN), mel(FMAX), N_MELS + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((N_MELS, len(bins)), dtype=np.float32)
    for i in range(N_MELS):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (bins - lo) / (c - lo)
        dn = (hi - bins) / (hi - c)
        fb[i] = np.clip(np.minimum(up, dn), 0, None)
    return torch.from_numpy(fb)


def fade(x, fin, fout):
    x = x.copy()
    if fin:
        x[:fin] *= np.linspace(0, 1, fin, dtype=x.dtype)
    if fout:
        x[-fout:] *= np.linspace(1, 0, fout, dtype=x.dtype)
    return x


def cut_pad(x):
    if len(x) > TARGET:
        return x[:TARGET]
    x = np.tile(x, math.ceil(TARGET / len(x)))[:TARGET]
    return fade(x, 0, FADE)


def logmel(batch: np.ndarray, fb: torch.Tensor) -> np.ndarray:
    x = torch.from_numpy(batch)
    s = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT), center=True, return_complex=True).abs() ** 2
    m = torch.matmul(fb, s)                                      # (B, mel, T)
    return torch.log(m + 1e-6)[:, :, :SECS * 100].numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--raw", default="../data/icbhi/raw_data")
    ap.add_argument("--out", default="runs/student_cache")
    a = ap.parse_args()
    raw = Path(a.raw) / a.split
    fb = mel_filterbank()
    cyc, labels, stems, starts = [], [], [], []
    for txt in sorted((raw / "txt").glob("*.txt")):
        x, sr = sf.read(raw / "wav" / f"{txt.stem}.wav", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        f = Fraction(SR, sr).limit_denominator(1000)
        x = fade(resample_poly(x, f.numerator, f.denominator).astype(np.float32), FADE, FADE)
        for row in np.loadtxt(txt, ndmin=2):
            s, e, c, w = row[:4]
            # el profesor usa 48 kHz: se replica su criterio de ciclo vacio con el mismo tiempo
            seg = x[min(int(s * SR), len(x)):min(int(e * SR), len(x))]
            if len(seg) == 0:
                continue
            cyc.append(cut_pad(seg)); labels.append(int(c) + 2 * int(w)); stems.append(txt.stem); starts.append(float(s))
    X = np.concatenate([logmel(np.stack(cyc[i:i + 64]), fb) for i in range(0, len(cyc), 64)])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y, stems, starts = np.array(labels), np.array(stems), np.array(starts)
    t = np.load(f"runs/teacher/bts_{a.split}.npz")
    ok = len(t["y"]) == len(y) and (t["stems"] == stems).all() and np.allclose(t["start_s"], starts)
    print(a.split, X.shape, "alineado con el profesor:", ok)
    if not ok:
        raise SystemExit("el orden de ciclos no coincide con el volcado del profesor")
    np.savez(out / f"mel_{a.split}.npz", X=X, y=y, stems=stems, start_s=starts, tl=t["logits"])


if __name__ == "__main__":
    main()
