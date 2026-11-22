"""Estudiante pequeno preentrenado (ImageNet) sobre log-mel, con destilacion opcional del profesor BTS.

Protocolo igual al de los experimentos respiratory/: train oficial completo, sin validacion,
ultima epoca, evaluacion UNA vez en el test oficial (no se elige epoca ni umbral con test).

  python -m student.train_student --name st_ctl --kd 0 --seed 0
  python -m student.train_student --name st_kd  --kd 1 --seed 0 --arch mobilenet_v3_large
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


AT_CKPT = {"at_mn10": ("mn10_as_mAP_471.pt", 1.0), "at_mn04": ("mn04_as_mAP_432.pt", 0.4)}


class ATWrap(nn.Module):
    """EfficientAT devuelve (logits, features); aqui solo logits."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)[0]


def build_at(arch: str, ckpt_dir: str, n_cls: int = 4, scratch: bool = False) -> nn.Module:
    from student.efficientat.model import get_model
    fname, width = AT_CKPT[arch]
    m = get_model(num_classes=527, pretrained_name=None, width_mult=width, input_dim_f=128, input_dim_t=800)
    if not scratch:
        print("pesos AudioSet:", m.load_state_dict(torch.load(Path(ckpt_dir) / fname, map_location="cpu", weights_only=True), strict=True))
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    return ATWrap(m)


def build(arch: str, n_cls: int = 4) -> nn.Module:
    if arch == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.DEFAULT)
        conv = m.features[0][0]
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    elif arch == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
        conv = m.features[0][0]
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    elif arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        conv = m.features[0][0]
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    else:
        raise SystemExit(f"arch desconocida: {arch}")
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    new.weight.data = conv.weight.data.sum(1, keepdim=True)          # RGB -> 1 canal
    m.features[0][0] = new
    return m


def spec_augment(x: torch.Tensor, nf=2, wf=24, nt=2, wt=80) -> torch.Tensor:
    B, _, Fq, T = x.shape
    x = x.clone()
    fill = x.mean()
    for b in range(B):
        for _ in range(nf):
            w = np.random.randint(0, wf + 1); f0 = np.random.randint(0, Fq - w + 1)
            x[b, :, f0:f0 + w] = fill
        for _ in range(nt):
            w = np.random.randint(0, wt + 1); t0 = np.random.randint(0, T - w + 1)
            x[b, :, :, t0:t0 + w] = fill
    return x


def icbhi(y, pred):
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    sp = cm[0, 0] / cm[0].sum()
    se = np.diag(cm)[1:].sum() / cm[1:].sum()
    return dict(score=float((se + sp) / 2), se=float(se), sp=float(sp), acc=float(np.trace(cm) / cm.sum()),
                confusion=cm.tolist())


@torch.no_grad()
def icbhi_bin(y, pred):
    """N vs anormal (cualquier C/W/WC): Sp = normales acertados, Se = anormales marcados como anormal."""
    yb, pb = (np.asarray(y) > 0).astype(int), (np.asarray(pred) > 0).astype(int)
    sp = ((yb == 0) & (pb == 0)).sum() / (yb == 0).sum()
    se = ((yb == 1) & (pb == 1)).sum() / (yb == 1).sum()
    return dict(bin_score=float((se + sp) / 2), bin_se=float(se), bin_sp=float(sp))


@torch.no_grad()
def predict(model, X, mean, std, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = ((X[i:i + bs].to(dev).float() - mean) / std)[:, None]
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="mobilenet_v3_large")
    ap.add_argument("--kd", type=int, default=0)
    ap.add_argument("--ens-mode", choices=["none", "mean", "random"], default="none",
                    help="soft labels de un ensamble de profesores (receta BTSd, Toikkanen & Kim 2025); sustituye a la etiqueta dura")
    ap.add_argument("--ens-k", type=int, default=5)
    ap.add_argument("--ens-path", default="runs/teacher/ens30_train.npy", help="(N, n_profesores, 4) logits de train")
    ap.add_argument("--soft-weight", type=float, default=0.0,
                    help="potencia del peso de clase (por etiqueta dura) sobre la CE de soft labels; 0 = sin peso (como BTSd)")
    ap.add_argument("--attr-lambda", type=float, default=0.0,
                    help="PAC-KD-like: BCE de los marginales crackle=p1+p3 y wheeze=p2+p3 contra los marginales de las soft labels (solo 4 clases)")
    ap.add_argument("--scratch", type=int, default=0, help="1: backbone AudioSet con pesos aleatorios (ablacion del preentrenamiento)")
    ap.add_argument("--binary", type=int, default=0, help="1: N vs anormal (2 clases); colapsa logits/soft labels del profesor")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--lambda-kd", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--mixup", type=float, default=0.3)
    ap.add_argument("--cache", default="runs/student_cache")
    ap.add_argument("--prefix", default="mel", help="mel (16 kHz, ImageNet) | mel32 (EfficientAT)")
    ap.add_argument("--at-ckpt-dir", default="../../ckpt_efficientat")
    ap.add_argument("--out", default="runs/student")
    ap.add_argument("--wandb-project", default="biocas-destilacion")
    ap.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = np.load(f"{a.cache}/{a.prefix}_train.npz"); te = np.load(f"{a.cache}/{a.prefix}_test.npz")
    Xtr = torch.from_numpy(tr["X"]).to(dev); ytr = torch.from_numpy(tr["y"]).to(dev); tltr = torch.from_numpy(tr["tl"]).to(dev)
    ens = torch.from_numpy(np.load(a.ens_path)).float().to(dev) if a.ens_mode != "none" else None
    assert ens is None or len(ens) == len(Xtr), "el ensamble no coincide con el train"
    Xte = torch.from_numpy(te["X"]); yte = te["y"]
    n_cls = 2 if a.binary else 4
    if a.binary:
        ytr = (ytr > 0).long(); yte = (yte > 0).astype(int)
        tltr = torch.stack([tltr[:, 0], torch.logsumexp(tltr[:, 1:], 1)], 1)
    if a.arch in AT_CKPT:                                  # el frontend de EfficientAT ya normaliza: (log+4.5)/5
        mean, std = torch.zeros((), device=dev), torch.ones((), device=dev)
    else:
        mean, std = Xtr.float().mean(), Xtr.float().std()

    cnt = np.maximum(np.bincount(ytr.cpu().numpy(), minlength=n_cls).astype(np.float64), 1)
    w = (cnt.sum() / (n_cls * cnt)) ** (a.soft_weight if a.soft_weight > 0 else a.class_weight_power)
    w = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)

    model = (build_at(a.arch, a.at_ckpt_dir, n_cls, bool(a.scratch)) if a.arch in AT_CKPT else build(a.arch, n_cls)).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{a.arch}: {n_par/1e6:.2f} M parametros | kd={a.kd} T={a.T} | pesos de clase {w.cpu().numpy().round(2)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: (e + 1) / a.warmup if e < a.warmup else 0.5 * (1 + math.cos(math.pi * (e - a.warmup) / max(a.epochs - a.warmup, 1))))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    from student.wandb_utils import start_run, log_epoch, log_final, finish
    tags = [a.arch, "binary" if a.binary else "4cls", f"ens={a.ens_mode}" if a.ens_mode != "none" else ("kd" if a.kd else "ctl")]
    wb = start_run(a.name, a.seed, {**vars(a), "params": n_par}, a.wandb_project, a.wandb_mode, tags)
    N = len(Xtr)
    out_dir = Path(a.out) / a.name / f"s{a.seed}"; out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(N, device=dev); tot = 0.0
        for i in range(0, N - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]
            x = ((Xtr[idx].float() - mean) / std)[:, None]
            y, tl = ytr[idx], tltr[idx]
            ps = None
            if ens is not None:                              # soft label de ensamble: media de k profesores o uno al azar por muestra
                E = ens[idx][:, :a.ens_k]
                lg = E.mean(1) if a.ens_mode == "mean" else E[torch.arange(len(idx), device=dev), torch.randint(0, E.shape[1], (len(idx),), device=dev)]
                ps = F.softmax(lg, 1)
                if a.binary:
                    ps = torch.stack([ps[:, 0], 1 - ps[:, 0]], 1)
            shift = int(np.random.randint(0, x.shape[-1])); x = torch.roll(x, shift, dims=-1)     # ciclos con padding periodico
            x = spec_augment(x)
            B = x.shape[0]
            lam = torch.ones(B, device=dev)
            if a.mixup > 0:                                  # mixup entre ciclos de la misma clase
                pm = torch.arange(B, device=dev)
                for c in y.unique():
                    ii = (y == c).nonzero().flatten()
                    if len(ii) > 1:
                        pm[ii] = ii[torch.randperm(len(ii), device=dev)]
                lam = torch.where(torch.rand(B, device=dev) < a.mixup,
                                  torch.distributions.Beta(0.4, 0.4).sample((B,)).to(dev), lam)
                x = lam.view(B, 1, 1, 1) * x + (1 - lam.view(B, 1, 1, 1)) * x[pm]
                tl = lam.view(B, 1) * tl + (1 - lam.view(B, 1)) * tl[pm]
                if ps is not None:
                    ps = lam.view(B, 1) * ps + (1 - lam.view(B, 1)) * ps[pm]
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                logit = model(x).float()
            loss = F.cross_entropy(logit, y, weight=w)
            if ps is not None:                               # solo soft labels (como BTSd): sin etiqueta dura ni pesos
                ce = -(ps * F.log_softmax(logit, 1)).sum(1)
                loss = (ce * w[y]).sum() / w[y].sum() if a.soft_weight > 0 else ce.mean()
                if a.attr_lambda > 0 and not a.binary:
                    lp = F.log_softmax(logit, 1)
                    for pos in ([1, 3], [2, 3]):                 # crackle = C+WC ; wheeze = W+WC
                        neg = [i for i in range(4) if i not in pos]
                        t = ps[:, pos].sum(1)
                        loss = loss + a.attr_lambda * (-(t * torch.logsumexp(lp[:, pos], 1)
                                                         + (1 - t) * torch.logsumexp(lp[:, neg], 1))).mean()
            elif a.kd:
                kd = F.kl_div(F.log_softmax(logit / a.T, 1), F.softmax(tl / a.T, 1), reduction="batchmean") * a.T ** 2
                loss = loss + a.lambda_kd * kd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); tot += loss.item() * B
        sched.step()
        print(f"epoch {ep+1:3d}  loss={tot/N:.4f}  {time.time()-t0:.0f}s", flush=True)
        log_epoch(wb, ep + 1, tot / N, sched.get_last_lr()[0])

    lg = predict(model, Xte, mean, std, dev)
    pred = lg.argmax(1).numpy()
    if a.binary:
        m = icbhi_bin(yte, pred); m.update(score=m["bin_score"], se=m["bin_se"], sp=m["bin_sp"])
    else:
        m = icbhi(yte, pred); m.update(icbhi_bin(yte, pred))
    m.update(arch=a.arch, params=n_par, kd=a.kd, ens_mode=a.ens_mode, ens_k=a.ens_k, soft_weight=a.soft_weight, scratch=a.scratch, attr_lambda=a.attr_lambda, binary=a.binary, T=a.T, seed=a.seed, epochs=a.epochs)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "confusion"}, flush=True)
    if not a.binary:                                         # decision por marginales: C si p(crackle)>.5, W si p(wheeze)>.5
        pr = F.softmax(lg, 1)
        pm = ((pr[:, [1, 3]].sum(1) > .5).long() + 2 * (pr[:, [2, 3]].sum(1) > .5).long()).numpy()
        mm = icbhi(yte, pm); m.update({"marg_" + k: v for k, v in mm.items()})
    if a.binary:                                            # confusion 2x2 (antes no se guardaba para el binario)
        cm2 = np.zeros((2, 2), int)
        for t_, p_ in zip(yte, pred):
            cm2[int(t_), int(p_)] += 1
        m["confusion"] = cm2.tolist()
    json.dump(m, open(out_dir / "test_metrics.json", "w"), indent=1)
    log_final(wb, m, bool(a.binary)); finish(wb)
    torch.save({"state": model.state_dict(), "mean": float(mean), "std": float(std), "arch": a.arch}, out_dir / "model.pt")


if __name__ == "__main__":
    main()
