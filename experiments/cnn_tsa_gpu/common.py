"""Shared code of the CNN-TSA (+ frequency-band selection, + age-specific models) ICBHI experiment.

Method: Fraihi, Karrakchou, Ghogho, "Improving Deep Learning-based Respiratory Sound Analysis with Frequency Selection and Attention
Mechanism", arXiv:2507.20052 (4.6 M parameters, best lightweight model of ICBHI_SOTA_summary.md: 4-class 62.68, 2-class 68.53).
  * PANNs CNN6 backbone (4 conv blocks 64-128-256-512, 5x5, BN, ReLU, avg-pool), AudioSet-pretrained  -> 4.30 M parameters
  * mean + max over frequency, temporal self-attention (single head, d_k = d / 8)                     -> +0.33 M, then mean over time
  * 16 kHz, cycles of 8 s (cross-fade repetition), 64 mel bands 50-2000 Hz, window 1024, hop 512
Everything the paper does not specify is marked  # CHOICE  (layer details, SpecAugment strength, age cut-off, ...)."""
import json, math, os, random, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CACHE, WEIGHTS, RUNS, MASKS = HERE / "cache", HERE / "weights", HERE / "runs", HERE / "masks"
SPLIT_FILE = HERE / "ICBHI_official_split.txt"
SR, SECONDS, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 8.0, 1024, 512, 64, 50.0, 2000.0
L = int(SR * SECONDS); FADE = int(0.05 * SR)
CNN6_URL = "https://zenodo.org/record/3987831/files/Cnn6_mAP%3D0.343.pth?download=1"     # PANNs CNN6, AudioSet mAP 0.343
AGE_CUTOFF = 18.0                                                                            # CHOICE: the paper does not give the adult / child cut-off
CLASS_NAMES = {"4class": ["N", "C", "W", "B"], "2class": ["Normal", "Abnormal"]}


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ───────────────────────────────────────── data: ICBHI audio -> cached log-mel ─────────────────────────────────────────
def find_icbhi(icbhi_dir=None):
    """Returns (folder with the .wav/.txt cycle files, demographic file or None). `icbhi_dir` = the unzipped Kaggle / ICBHI folder; None -> kagglehub download."""
    if icbhi_dir is None:
        import kagglehub
        icbhi_dir = kagglehub.dataset_download("vbookshelf/respiratory-sound-database")
    root = Path(icbhi_dir)
    aud = root if any(root.glob("*.wav")) else next(p for p in root.rglob("audio_and_txt_files") if p.is_dir())
    demo = None
    for base in (root, aud.parent, aud.parent.parent):
        c = list(base.rglob("*demographic*.txt"))
        if c:
            demo = c[0]; break
    return aud, demo


def read_ages(demo):
    ages = {}
    if demo is not None:
        for line in Path(demo).read_text().splitlines():
            p = line.split()
            if len(p) >= 3:
                try:
                    ages[p[0]] = float(p[1])
                except ValueError:
                    pass
    return ages


def xfade_repeat(seg):
    """Cut to 8 s, or repeat the cycle with a 50 ms linear cross-fade at every junction (the paper: 'circular padding / repetition with fade')."""
    if len(seg) >= L:
        return seg[:L]
    out = seg.copy()
    while len(out) < L:
        f = min(FADE, len(seg) // 4, len(out) // 4)
        if f < 1:
            out = np.concatenate([out, seg]); continue
        r = np.linspace(0, 1, f, dtype=np.float32)
        out = np.concatenate([out[:-f], out[-f:] * (1 - r) + seg[:f] * r, seg[f:]])
    return out[:L]


def mel_filterbank():
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0); mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    hz = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), N_MELS + 2)); bins = np.fft.rfftfreq(N_FFT, 1.0 / SR); fb = np.zeros((N_MELS, len(bins)), np.float32)
    for i in range(N_MELS):
        lo, c, hi = hz[i:i + 3]; fb[i] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return fb


@torch.no_grad()
def logmel(waves, device):
    """(B, L) float32 -> (B, T=251, 64) log-mel in dB (10 log10 power, floor 1e-10 like PANNs)."""
    x = torch.from_numpy(np.asarray(waves, np.float32)).to(device)
    S = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT, device=device), center=True, pad_mode="reflect", return_complex=True).abs() ** 2
    M = torch.matmul(torch.from_numpy(mel_filterbank()).to(device), S)
    return (10.0 * torch.log10(M.clamp_min(1e-10))).transpose(1, 2).cpu().numpy()


def prepare_features(icbhi_dir=None, smoke=False, out=None):
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    out = Path(out or CACHE / ("icbhi_logmel_smoke.npz" if smoke else "icbhi_logmel.npz")); out.parent.mkdir(exist_ok=True)
    if out.exists():
        print("features already cached:", out); return out
    aud, demo = find_icbhi(icbhi_dir); ages = read_ages(demo)
    split = {Path(l.split()[0]).stem: l.split()[1] for l in SPLIT_FILE.read_text().splitlines() if l.strip()}
    wavs = sorted(w for w in aud.glob("*.wav") if w.stem in split)
    print(f"{len(wavs)} recordings of the official split found in {aud}; demographics: {demo}")
    if smoke:
        abn = lambda w: any(l.split()[2:4] != ["0", "0"] for l in w.with_suffix(".txt").read_text().splitlines() if len(l.split()) >= 4)
        wavs = sorted(wavs, key=lambda w: (not abn(w), w.stem))[:60] + sorted(wavs, key=lambda w: (abn(w), w.stem))[:60]
        seen, keep = set(), []
        for w in wavs:
            part = split[w.stem]; pid = w.stem.split("_")[0]
            if pid not in seen and sum(split[k.stem] == part for k in keep) < (14 if part == "train" else 5):
                seen.add(pid); keep.append(w)
        wavs = keep
    device = dev(); feats, rows, t0 = [], [], time.time()
    for i, w in enumerate(wavs):
        x, sr = sf.read(str(w), dtype="float32", always_2d=True); x = x[:, 0]
        if sr != SR:
            g = gcd(int(sr), SR); x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        segs = []
        for line in w.with_suffix(".txt").read_text().splitlines():
            p = line.split()
            if len(p) < 4:
                continue
            s, e, c, wz = float(p[0]), float(p[1]), int(p[2]), int(p[3]); seg = x[int(s * SR):int(e * SR)]
            if len(seg) < 256:
                continue
            segs.append(xfade_repeat(seg)); pid = w.stem.split("_")[0]
            rows.append(dict(file=w.stem, t0=s, t1=e, crackle=c, wheeze=wz, label=c + 2 * wz if c + wz < 2 else 3, patient=pid, split=split[w.stem], age=ages.get(pid, np.nan)))
        if segs:
            feats.append(logmel(np.stack(segs), device).astype(np.float16))
        if i % 100 == 0:
            print(f"{i}/{len(wavs)} recordings, {len(rows)} cycles [{time.time() - t0:.0f} s]", flush=True)
    X = np.concatenate(feats); meta = pd.DataFrame(rows)
    np.savez(out, X=X, meta=meta.to_json(orient="records")); print("saved", out, X.shape)
    return out


def load_features(path=None, smoke=False):
    path = Path(path or CACHE / ("icbhi_logmel_smoke.npz" if smoke else "icbhi_logmel.npz"))
    if not path.exists():
        sys.exit(f"{path} not found: run  python 01_prepare.py{' --smoke' if smoke else ''}  first")
    z = np.load(path, allow_pickle=True)
    from io import StringIO
    return z["X"], pd.read_json(StringIO(str(z["meta"])), orient="records")


def make_splits(meta, val_fraction=0.2):
    """train / validation (20 % of the TRAIN patients, patient-grouped, same recipe as the Colab notebooks) / official test."""
    from sklearn.model_selection import StratifiedGroupKFold
    y, g = meta.label.values, meta.patient.values
    TR_ALL = np.where(meta.split.values == "train")[0]; TE = np.where(meta.split.values == "test")[0]
    k = max(2, int(round(1 / val_fraction)))
    _, va_rel = next(StratifiedGroupKFold(k, shuffle=True, random_state=0).split(TR_ALL, y[TR_ALL], g[TR_ALL]))
    VA = TR_ALL[va_rel]
    return TR_ALL, np.setdiff1d(TR_ALL, VA), VA, TE


def task_labels(meta, task):
    y = meta.label.values
    return (y > 0).astype(np.int64) if task == "2class" else y.astype(np.int64)


def age_group(meta):
    """0 = adult (or unknown age), 1 = child."""
    return (meta.age.fillna(AGE_CUTOFF + 1).values < AGE_CUTOFF).astype(np.int64)


# ───────────────────────────────────────── model ─────────────────────────────────────────
class ConvBlock(nn.Module):
    """PANNs ConvBlock5x5 of CNN6: one 5x5 conv (no bias) + BN + ReLU + 2x2 average pooling."""
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 5, 1, 2, bias=False); self.bn1 = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.avg_pool2d(F.relu(self.bn1(self.conv1(x))), 2)


class TemporalSelfAttention(nn.Module):
    """Eq. 1-2 of the paper: Q = X Wq, K = X Wk (d -> d/8), V = X Wv (d -> d), softmax(Q K^T / sqrt(d_k)) V, then mean over time. No biases / heads / residual
    are mentioned in the paper, so none are used (0.33 M parameters for d = 512, as needed to reach the paper's 4.6 M)."""
    def __init__(self, d):
        super().__init__()
        self.dk = d // 8; self.q = nn.Linear(d, self.dk, bias=False); self.k = nn.Linear(d, self.dk, bias=False); self.v = nn.Linear(d, d, bias=False)

    def forward(self, x):                                   # (B, T, d)
        a = torch.softmax(self.q(x) @ self.k(x).transpose(1, 2) / math.sqrt(self.dk), dim=-1)
        return (a @ self.v(x)).mean(1)


class CNNTSA(nn.Module):
    """input (B, T, 64) log-mel -> optional band selection `bands` (indices of the kept mel bands: physically removed, so FLOPs drop) -> CNN6 -> mean+max over
    frequency -> temporal self-attention -> linear classifier."""
    def __init__(self, n_classes, bands=None, dropout=0.2, tsa=True):
        super().__init__()
        self.register_buffer("bands", torch.arange(N_MELS) if bands is None else torch.as_tensor(sorted(bands), dtype=torch.long))
        self.bn0 = nn.BatchNorm2d(N_MELS)                    # over the mel axis, before the band selection (as in PANNs)
        self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4 = ConvBlock(1, 64), ConvBlock(64, 128), ConvBlock(128, 256), ConvBlock(256, 512)
        self.dropout = dropout; self.tsa = TemporalSelfAttention(512) if tsa else None; self.fc = nn.Linear(512, n_classes)

    def forward(self, x, return_feat=False):
        x = x[:, None]                                       # (B, 1, T, F)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        x = x.index_select(3, self.bands)
        for blk in (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4):
            x = F.dropout(blk(x), self.dropout, self.training)
        feat = x                                             # (B, 512, T', F')
        h = feat.mean(3) + feat.amax(3)                      # mean + max over frequency, summed -> (B, 512, T')
        h = h.transpose(1, 2)
        h = self.tsa(h) if self.tsa is not None else h.mean(1)
        out = self.fc(h)
        return (out, feat) if return_feat else out


def ensure_pretrained(path=None):
    """Downloads the PANNs CNN6 checkpoint (AudioSet) once; returns its path or None if it cannot be obtained."""
    path = Path(path) if path else WEIGHTS / "Cnn6_mAP=0.343.pth"
    if path.exists():
        return path
    path.parent.mkdir(exist_ok=True)
    for attempt in range(3):
        try:
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(CNN6_URL, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0)); n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b); n += len(b)
            if total and n != total:
                raise IOError(f"incomplete download {n}/{total}")
            tmp.replace(path); print("downloaded", path); return path
        except Exception as e:
            print("download attempt", attempt + 1, "failed:", e)
    print("WARNING: could not download the pretrained CNN6; download it by hand from", CNN6_URL, "to", path, "or run with --pretrained none"); return None


def load_pretrained(model, path):
    """Loads the CONV blocks (+ their BN) of the AudioSet CNN6. weights_only=True: the file is tensors only, never unpickle a downloaded file otherwise."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
    keep = {k: v for k, v in sd.items() if k.startswith("conv_block")}
    missing, unexpected = model.load_state_dict(keep, strict=False)
    assert not unexpected and all(not k.startswith("conv_block") for k in missing), (missing, unexpected)
    return len(keep)


def build_model(n_classes, bands=None, pretrained=None):
    m = CNNTSA(n_classes, bands)
    if pretrained is not None:
        load_pretrained(m, pretrained)
    return m


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def gflops(m, T=251):
    """forward G multiply-adds of one cycle (= torch FlopCounter FLOPs / 2): 2.47 for 64 bands and 1.24 for 32 bands, the paper's 'GFLOPs' of CNN-TSA and CNN-TSA + FBS 50 %."""
    from torch.utils.flop_counter import FlopCounterMode
    m = m.eval().cpu(); x = torch.zeros(1, T, N_MELS)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(x)
    return fc.get_total_flops() / 2e9


# ───────────────────────────────────────── metrics ─────────────────────────────────────────
def confusion(y, p, K):
    return np.bincount(np.asarray(y) * K + np.asarray(p), minlength=K * K).reshape(K, K)


def se_sp(y, p, K):
    cm = confusion(y, p, K); se = np.trace(cm[1:, 1:]) / max(cm[1:].sum(), 1); sp = cm[0, 0] / max(cm[0].sum(), 1)
    return float(se), float(sp), float((se + sp) / 2)


def per_class(cm, names):
    rows, tot = [], cm.sum()
    for k, nm in enumerate(names):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = tot - tp - fn - fp
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append(dict(label=nm, support=int(tp + fn), predicted=int(tp + fp), precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0, accuracy_ovr=(tp + tn) / tot))
    return pd.DataFrame(rows)


def boot_ci(fn, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = [np.where(groups == u)[0] for u in ug]; v = []
    for _ in range(n):
        v.append(fn(np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])))
    v = np.array(v, float); v = v[~np.isnan(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


# ───────────────────────────────────────── training ─────────────────────────────────────────
def spec_augment(x, n_f=2, w_f=8, n_t=2, w_t=40):
    """SpecAugment on (B, T, F) log-mel; CHOICE: 2 frequency stripes <= 8 bands and 2 time stripes <= 40 frames, filled with the per-sample mean."""
    B, T, Fq = x.shape; fill = x.mean((1, 2), keepdim=True)
    for _ in range(n_f):
        w = torch.randint(0, w_f + 1, (B, 1), device=x.device); s = (torch.rand(B, 1, device=x.device) * (Fq - w)).long(); f = torch.arange(Fq, device=x.device)[None]
        x = torch.where(((f >= s) & (f < s + w))[:, None, :], fill, x)
    for _ in range(n_t):
        w = torch.randint(0, w_t + 1, (B, 1), device=x.device); s = (torch.rand(B, 1, device=x.device) * (T - w)).long(); t = torch.arange(T, device=x.device)[None]
        x = torch.where(((t >= s) & (t < s + w))[:, :, None], fill, x)
    return x


@torch.no_grad()
def predict(model, Xg, idx, bs=256, amp=True):
    model.eval(); out = []; d = Xg.device
    for i in range(0, len(idx), bs):
        with torch.autocast(d.type, dtype=torch.float16 if d.type == "cuda" else torch.bfloat16, enabled=amp and d.type == "cuda"):
            out.append(torch.softmax(model(Xg[torch.as_tensor(idx[i:i + bs], device=d)].float()).float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.fc.out_features))


def fit(Xg, y, tr, va, n_classes, bands=None, epochs=200, bs=128, lr=1e-3, wd=1e-4, seed=0, pretrained=None, tag="", amp=True, log_every=10):
    """Adam (lr 1e-3, wd 1e-4, cosine annealing), weighted cross-entropy (weights = inverse class frequency), SpecAugment; Xg = log-mel on the device.
    Returns dict(best_state, last_state, best_epoch, hist, model) ; the best epoch is the one with the highest VALIDATION ICBHI score (None validation -> last)."""
    set_seed(seed); d = Xg.device; model = build_model(n_classes, bands, pretrained).to(d).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cnt = np.bincount(y[tr], minlength=n_classes).clip(1); w = torch.tensor(1.0 / cnt, dtype=torch.float32, device=d); w = w / w.mean()
    yt = torch.as_tensor(y, device=d); use_amp = amp and d.type == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, best_ep, hist, trg = -1.0, None, 0, [], torch.as_tensor(tr, device=d)
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); perm = trg[torch.randperm(len(trg), device=d)]; tl, tn, tc = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            x = spec_augment(Xg[b].float())
            with torch.autocast(d.type, dtype=torch.float16, enabled=use_amp):
                lo = model(x)
            loss = F.cross_entropy(lo.float(), yt[b], weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(b); tn += len(b); tc += (lo.argmax(1) == yt[b]).sum().item()
        sched.step(); row = dict(epoch=ep, train_loss=tl / max(tn, 1), train_acc=tc / max(tn, 1), seconds=time.time() - t0)
        if va is not None and len(va):
            pv = predict(model, Xg, va, amp=amp); yv = y[va]; se, sp, sc = se_sp(yv, pv.argmax(1), n_classes)
            row.update(val_loss=float(-np.log(pv[np.arange(len(va)), yv] + 1e-7).mean()), val_acc=float((pv.argmax(1) == yv).mean()), val_Se=se, val_Sp=sp, val_score=sc)
            if sc > best:
                best, best_ep = sc, ep; best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        hist.append(row)
        if ep == 1 or ep % log_every == 0 or ep == epochs:
            print(f"{tag} ep {ep:3d}/{epochs}: loss {row['train_loss']:.4f} acc {row['train_acc']:.3f}" + (f" | val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f} "
                  f"score {row['val_score']:.3f} (Se {row['val_Se']:.3f} Sp {row['val_Sp']:.3f})" if "val_score" in row else "") + f" [{row['seconds']:.1f} s]", flush=True)
    last_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    return dict(model=model, best_state=best_state or last_state, last_state=last_state, best_epoch=best_ep or epochs, hist=pd.DataFrame(hist))


def gradcam_band_importance(model, Xg, idx, y, n_classes, bs=64):
    """Grad-CAM (no ReLU) of the true-class logit on the last conv feature map, bilinearly upsampled to the input, averaged over time and over the samples of each class
    -> (n_classes, n_kept_bands) attribution of every kept mel band (paper Eq. 3-5)."""
    model.eval(); d = Xg.device; nb = len(model.bands); acc = torch.zeros(n_classes, nb, device=d); cnt = torch.zeros(n_classes, device=d); yt = torch.as_tensor(y, device=d)
    for i in range(0, len(idx), bs):
        b = torch.as_tensor(idx[i:i + bs], device=d)
        with torch.enable_grad():
            lo, feat = model(Xg[b].float(), return_feat=True); g = torch.autograd.grad(lo.gather(1, yt[b][:, None]).sum(), feat)[0]
        cam = (g.mean((2, 3))[:, :, None, None] * feat).sum(1, keepdim=True).detach()
        cam = F.interpolate(cam, size=(Xg.shape[1], nb), mode="bilinear", align_corners=False)[:, 0].mean(1)       # (B, nb)
        for c in range(n_classes):
            m = yt[b] == c
            if m.any():
                acc[c] += cam[m].sum(0); cnt[c] += m.sum()
    return (acc / cnt.clamp_min(1)[:, None]).cpu().numpy()
