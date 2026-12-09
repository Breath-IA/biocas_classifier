"""crnn_w_fc.py - load and run the e12 CRNN ensembles (gate 2: wheeze W vs fine crackle FC) on any machine.

Needs: torch (CPU or CUDA build), numpy, scipy, soundfile. Self-contained: the model class and the log-mel are copied
from gate2_crnn_icbhi_colab.ipynb (same code, so the predictions match the notebook).

    from crnn_w_fc import load_ensemble, predict_wav
    model = load_ensemble("e12_crnn_icbhi.pt")                              # device="cuda" to use a GPU
    p_fc = predict_wav(model, "101_1b1_Al_sc_Meditron.wav", [(0.036, 2.3)])  # one probability of FC per event
    labels = model.labels(p_fc)                                             # "W" / "FC" at the validation threshold

Command line:
    python crnn_w_fc.py e12_crnn_icbhi.pt recording.wav [recording.txt]    # .txt = ICBHI cycle file (start end crackle wheeze)
    python crnn_w_fc.py e12_crnn_icbhi.pt recording.wav 0.5 2.7            # one event, start / end in seconds
"""
from math import gcd
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy import signal


# ---------------------------------------------------------------- model (same as the notebook)
def _conv_bn(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]


def _round4(v):
    return max(4, int(round(v / 4)) * 4)


class CRNN(nn.Module):
    def __init__(self, ch, hidden, layers, pool, drop, units, n_mels=64):
        super().__init__()
        blocks, c_in = [], 1
        for i, c in enumerate(ch):
            blocks += _conv_bn(c_in, c) + [nn.MaxPool2d(2 if i < 2 else (2, 1))]
            c_in = c
        self.conv = nn.Sequential(*blocks)
        self.rnn = nn.GRU(ch[-1] * (n_mels // 8), hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.pool = pool
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * hidden, units), nn.ReLU(), nn.Linear(units, 1))

    def forward(self, x):                      # x: (batch, 1, n_mels, frames) -> logit of FC
        h = self.conv(x).permute(0, 3, 1, 2).flatten(2)
        o = self.rnn(h)[0]
        o = o.mean(1) if self.pool == "mean" else o.max(1).values
        return self.head(o).squeeze(1)


def build_model(P, n_mels=64):
    ch = (P["c1"], _round4(P["c1"] * P["ratio"]), _round4(P["c1"] * P["ratio"] ** 2))
    return CRNN(ch, P["hidden"], P["gru_layers"], P["pool"], P["dropout"], P["units"], n_mels)


class Ensemble(nn.Module):
    """Mean of the sigmoid outputs of the seed models = P(FC). `threshold` = validation threshold of the notebook."""

    def __init__(self, models, bundle):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.bundle = {k: v for k, v in bundle.items() if k != "state_dicts"}
        self.pre = bundle["preprocessing"]
        self.classes = bundle["classes"]
        self.threshold = bundle["threshold_val"]
        self.fb = mel_filterbank(**{k: self.pre[k] for k in ("sr", "n_fft", "n_mels", "fmin", "fmax")})

    def forward(self, x):
        return torch.stack([torch.sigmoid(m(x).float()) for m in self.models]).mean(0)

    def labels(self, p, threshold=None):
        t = self.threshold if threshold is None else threshold
        return [self.classes[int(v >= t)] for v in np.atleast_1d(p)]


def load_ensemble(path, device=None):
    """Load an e12_crnn_<condition>.pt bundle. device: None -> CUDA if available, else CPU."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    b = torch.load(path, map_location="cpu", weights_only=False)
    assert b.get("format") == "e12_crnn_ensemble_v1", f"not an e12 CRNN bundle: {path}"
    models = []
    for sd in b["state_dicts"]:
        m = build_model(b["params"], b["preprocessing"]["n_mels"])
        m.load_state_dict(sd)
        models.append(m)
    return Ensemble(models, b).to(device).eval()


# ---------------------------------------------------------------- log-mel (same as the notebook)
def mel_filterbank(sr=4000, n_fft=512, n_mels=64, fmin=50.0, fmax=2000.0):
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    return fb


def to_mel(seg, model):
    """One event (mono, already at model.pre['sr']) -> z-scored log-mel (n_mels, frames), float32."""
    pre = model.pre
    n = int(pre["win_s"] * pre["sr"])
    w = seg[(len(seg) - n) // 2:(len(seg) - n) // 2 + n] if len(seg) >= n else np.tile(seg, int(np.ceil(n / len(seg))))[:n]
    _, _, z = signal.stft(w, nperseg=pre["n_fft"], noverlap=pre["n_fft"] - pre["hop"], window="hann", boundary="even", padded=True)
    d = 10 * np.log10(np.maximum(model.fb @ (np.abs(z) ** 2), 1e-10))
    return ((d - d.mean()) / (d.std() + 1e-6)).astype(np.float32)


def load_audio(path, sr):
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = x[:, 0]
    if fs != sr:
        g = gcd(int(fs), sr)
        x = signal.resample_poly(x, sr // g, fs // g).astype(np.float32)
    return x


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def predict_mels(model, mels, bs=256):
    """mels: array (n, n_mels, frames) from to_mel -> P(FC) per event."""
    dev = next(model.parameters()).device
    X = torch.from_numpy(np.ascontiguousarray(mels, dtype=np.float32))[:, None]
    return torch.cat([model(X[i:i + bs].to(dev)).cpu() for i in range(0, len(X), bs)]).numpy()


def predict_wav(model, wav, events):
    """events: list of (start_s, end_s) in seconds. Returns P(FC) per event (NaN if the event is shorter than 64 samples)."""
    sr = model.pre["sr"]
    x = load_audio(wav, sr)
    out = np.full(len(events), np.nan, dtype=np.float32)
    segs = [(k, x[int(s * sr):int(t * sr)]) for k, (s, t) in enumerate(events)]
    ok = [(k, s) for k, s in segs if len(s) >= 64]
    if ok:
        out[[k for k, _ in ok]] = predict_mels(model, np.stack([to_mel(s, model) for _, s in ok]))
    return out


def read_icbhi_cycles(txt):
    """ICBHI annotation file -> list of (start_s, end_s, crackle, wheeze)."""
    rows = []
    for line in Path(txt).read_text().splitlines():
        p = line.split()
        if len(p) >= 4:
            rows.append((float(p[0]), float(p[1]), int(p[2]), int(p[3])))
    return rows


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    model = load_ensemble(sys.argv[1])
    wav = Path(sys.argv[2])
    if len(sys.argv) == 5:
        events, truth = [(float(sys.argv[3]), float(sys.argv[4]))], [None]
    else:
        txt = Path(sys.argv[3]) if len(sys.argv) == 4 else wav.with_suffix(".txt")
        cyc = read_icbhi_cycles(txt)
        events = [(s, t) for s, t, _, _ in cyc]
        truth = [("FC" if c else "W") if c != w else ("both" if c else "none") for _, _, c, w in cyc]
    p = predict_wav(model, wav, events)
    print(f"{model.bundle['condition']} ensemble ({len(model.models)} models), threshold {model.threshold:.3f}, device {next(model.parameters()).device}")
    for (s, t), pv, tr in zip(events, p, truth):
        lab = "-" if np.isnan(pv) else model.labels(pv)[0]
        print(f"{s:7.3f}-{t:7.3f} s  P(FC) {pv:.3f}  -> {lab}" + (f"   (annotation: {tr})" if tr else ""))
