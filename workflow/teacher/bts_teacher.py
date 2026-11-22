"""Profesor BTS (Kim et al., INTERSPEECH 2024) sobre nuestro ICBHI oficial.

Reproduce el preprocesamiento del repo kaen2891/bts: audio a 48 kHz, fade 1/16 s,
ciclo recortado/repetido a 8 s, fbank de ClapProcessor, texto de metadatos
(edad/sexo/zona/dispositivo) y cabeza lineal sobre concat(text_embeds, audio_embeds).

Uso (desde workflow/):
  python -m teacher.bts_teacher --split test            # evalua y guarda logits
  python -m teacher.bts_teacher --split train           # solo logits (para destilar)

El checkpoint (.bin) y metadata.txt se descargan aparte (ver --ckpt-dir).
"""
import argparse
import importlib.util
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR = 48000
TARGET = 8 * SR
FADE = SR // 16
LOC = {"Tc": "trachea", "Al": "left anterior chest", "Ar": "right anterior chest",
       "Pl": "left posterior chest", "Pr": "right posterior chest",
       "Ll": "left lateral chest", "Lr": "right lateral chest"}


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


def load_cycles(raw_dir: Path, meta: pd.DataFrame):
    """Devuelve (audios[N,TARGET], labels, textos, stems, idx) de un split."""
    gen = _load_module(Path(__file__).parent / "bts_meta_description.py").generate_meta_description
    audios, labels, texts, stems, starts = [], [], [], [], []
    for txt in sorted((raw_dir / "txt").glob("*.txt")):
        stem = txt.stem
        x, sr = sf.read(raw_dir / "wav" / f"{stem}.wav", dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        f = Fraction(SR, sr).limit_denominator(1000)
        x = resample_poly(x, f.numerator, f.denominator).astype(np.float32)
        x = fade(x, FADE, FADE)
        pid = int(stem.split("_")[0])
        age, sex, loc = meta.loc[pid, "age"], meta.loc[pid, "sex"], meta.loc[pid, "loc"]
        age = -1 if pd.isna(age) else age
        dev = stem.split("_")[-1]
        sent = gen(age="adult" if int(age) >= 19 else "pediatric",
                   sex="male" if sex == "M" else "female", loc=LOC[loc], dev=dev)
        for row in np.loadtxt(txt, ndmin=2):
            s, e, c, w = row[:4]
            seg = x[min(int(s * SR), len(x)):min(int(e * SR), len(x))]
            if len(seg) == 0:
                continue
            audios.append(cut_pad(seg))
            labels.append(int(c) + 2 * int(w))  # 0 N, 1 C, 2 W, 3 WC
            texts.append(sent)
            stems.append(stem)
            starts.append(float(s))
    return np.stack(audios), np.array(labels), texts, np.array(stems), np.array(starts)


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(ckpt_path: Path, device):
    from transformers import ClapConfig, ClapModel, ClapProcessor
    name = "laion/clap-htsat-unfused"
    proc = ClapProcessor.from_pretrained(name, sampling_rate=SR)
    model = ClapModel(ClapConfig.from_pretrained(name))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.removeprefix("audio_features."): v for k, v in ck["model"].items()}
    print("load model:", model.load_state_dict(sd, strict=False))
    head = torch.nn.Linear(2 * 512, 4)
    head.load_state_dict(ck["classifier"])
    return proc, model.to(device).eval(), head.to(device).eval()


@torch.no_grad()
def run(audios, texts, proc, model, head, device, bs=16):
    out = []
    for i in range(0, len(audios), bs):
        a = proc.feature_extractor(list(audios[i:i + bs]), return_tensors="pt")["input_features"]
        t = proc.tokenizer(text=texts[i:i + bs], return_tensors="pt", padding="max_length", max_length=64)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            o = model(input_ids=t["input_ids"].to(device), attention_mask=t["attention_mask"].to(device),
                      input_features=a.to(device))
            f = torch.cat((o.text_embeds, o.audio_embeds), dim=-1)
            out.append(head(f).float().cpu())
        if (i // bs) % 20 == 0:
            print(f"  {i}/{len(audios)}", flush=True)
    return torch.cat(out).numpy()


def icbhi(y, pred):
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    sp = cm[0, 0] / cm[0].sum()
    se = np.diag(cm)[1:].sum() / cm[1:].sum()
    return dict(score=(se + sp) / 2, se=se, sp=sp, acc=np.trace(cm) / cm.sum(), cm=cm.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--raw", default="../data/icbhi/raw_data")
    ap.add_argument("--ckpt-dir", default="../../ckpt_bts")
    ap.add_argument("--out", default="runs/teacher")
    ap.add_argument("--limit", type=int, default=0, help="solo los primeros N ciclos (smoke test)")
    ap.add_argument("--no-meta", action="store_true", help="no implementado: el modelo se entreno con metadatos")
    a = ap.parse_args()
    ck = Path(a.ckpt_dir)
    meta = pd.read_csv(ck / "metadata.txt", sep="\t", header=None, index_col=0,
                       names=["age", "sex", "bmi", "weight", "height", "loc"], na_values="NA")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    audios, y, texts, stems, starts = load_cycles(Path(a.raw) / a.split, meta)
    if a.limit:
        audios, y, texts, stems, starts = audios[:a.limit], y[:a.limit], texts[:a.limit], stems[:a.limit], starts[:a.limit]
    print(a.split, "ciclos:", len(y), "clases:", np.bincount(y, minlength=4).tolist(), "ej. texto:", texts[0])
    proc, model, head = build(ck / "bts_ckpt.bin", dev)
    logits = run(audios, texts, proc, model, head, dev)
    m = icbhi(y, logits.argmax(1))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"bts_{a.split}{'_smoke' if a.limit else ''}.npz", logits=logits, y=y, stems=stems, start_s=starts)


if __name__ == "__main__":
    main()
