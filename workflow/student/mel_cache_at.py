"""Cache de mels con el frontend de EfficientAT (32 kHz, win 800, hop 320, 128 mel Kaldi, (log+4.5)/5).

Mismo recorrido/orden de ciclos que teacher/bts_teacher.py y student/mel_cache.py.
Uso (desde workflow/):  python -m student.mel_cache_at --split train|test
"""
import argparse
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from student.efficientat.preprocess import AugmentMelSTFT

SR, SECS = 32000, 8
TARGET = SR * SECS
FADE = SR // 16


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--raw", default="../data/icbhi/raw_data")
    ap.add_argument("--out", default="runs/student_cache")
    a = ap.parse_args()
    raw = Path(a.raw) / a.split
    mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320, n_fft=1024, freqm=0, timem=0).eval()
    cyc, labels, stems, starts = [], [], [], []
    for txt in sorted((raw / "txt").glob("*.txt")):
        x, sr = sf.read(raw / "wav" / f"{txt.stem}.wav", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        f = Fraction(SR, sr).limit_denominator(1000)
        x = fade(resample_poly(x, f.numerator, f.denominator).astype(np.float32), FADE, FADE)
        for row in np.loadtxt(txt, ndmin=2):
            s, e, c, w = row[:4]
            seg = x[min(int(s * SR), len(x)):min(int(e * SR), len(x))]
            if len(seg) == 0:
                continue
            cyc.append(cut_pad(seg)); labels.append(int(c) + 2 * int(w)); stems.append(txt.stem); starts.append(float(s))
    with torch.no_grad():
        X = np.concatenate([mel(torch.from_numpy(np.stack(cyc[i:i + 32])))[:, :, :SECS * 100].numpy().astype(np.float16)
                            for i in range(0, len(cyc), 32)])
    y, stems, starts = np.array(labels), np.array(stems), np.array(starts)
    t = np.load(f"runs/teacher/bts_{a.split}.npz")
    ok = len(t["y"]) == len(y) and (t["stems"] == stems).all() and np.allclose(t["start_s"], starts)
    print(a.split, X.shape, "media/std:", float(X.mean()), float(X.std()), "alineado con el profesor:", ok)
    if not ok:
        raise SystemExit("el orden de ciclos no coincide con el volcado del profesor")
    np.savez(Path(a.out) / f"mel32_{a.split}.npz", X=X, y=y, stems=stems, start_s=starts, tl=t["logits"])


if __name__ == "__main__":
    main()
