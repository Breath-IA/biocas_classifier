"""Export the two e20 models (model.pt) to ONNX.

  ../../../../.venv/Scripts/python -W ignore export_onnx.py                       # both models -> onnx/
  ../../../../.venv/Scripts/python -W ignore export_onnx.py --model MobileNetV3   # only one

Needs torch, torchvision, onnx and this repository (the MobileNetV3 code is in workflow/student/efficientat).

Input  `mel`    float32 (batch, 1, 128, 800): log-mel of one respiratory cycle of 8 s. Each model has its OWN front end (see report.md):
                EfficientNetB0 16 kHz, MobileNetV3 32 kHz. The global normalisation of EfficientNetB0, (x - mean) / std, is inside the graph:
                feed the plain log-mel.
Output `logits` (batch, classes) and `prob` (softmax). Decision = class of highest probability.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "workflow"))
from student.train_student import build_at                                      # noqa: E402

MODELS = {
    "EfficientNetB0": dict(file="efficientnet_b0_4class.onnx", classes=["normal", "crackle", "wheeze", "both"],
                           input="ln(mel + 1e-6), 16 kHz, n_fft 400, hop 160, periodic Hann, 128 triangular HTK mels 20-8000 Hz; NOT normalised (done in the graph)"),
    "MobileNetV3": dict(file="mobilenetv3_binary.onnx", classes=["normal", "abnormal"],
                        input="(ln(mel + 1e-5) + 4.5) / 5, 32 kHz, pre-emphasis 0.97, n_fft 1024, Hann 800, hop 320, 128 Kaldi mels 0-15000 Hz"),
}


class Deploy(nn.Module):
    """Normalisation -> features -> pooling -> classifier, without EfficientAT's squeeze() on the batch dimension."""
    def __init__(self, features, head, mean, std):
        super().__init__()
        self.features, self.head, self.norm = features, head, not (mean == 0 and std == 1)
        self.register_buffer("mean", torch.tensor(mean)); self.register_buffer("std", torch.tensor(std))

    def forward(self, mel):
        x = (mel - self.mean) / self.std if self.norm else mel
        logits = self.head(self.features(x))
        return logits, torch.softmax(logits, 1)


def load_model(name):
    ck = torch.load(HERE / name / "model.pt", map_location="cpu", weights_only=True)
    n = len(MODELS[name]["classes"])
    if ck["arch"] == "efficientnet_b0":
        import torchvision
        m = torchvision.models.efficientnet_b0(weights=None, num_classes=n)
        c = m.features[0][0]
        m.features[0][0] = nn.Conv2d(1, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)    # one input channel
        m.load_state_dict(ck["state"])
        feats, head = m.features, nn.Sequential(m.avgpool, nn.Flatten(1), m.classifier)
    else:
        with contextlib.redirect_stdout(io.StringIO()):                         # it prints the whole network
            m = build_at(ck["arch"], "", n_cls=n, scratch=True)                 # scratch: no download, the weights come from model.pt
        m.load_state_dict(ck["state"])
        feats, head = m.m.features, m.m.classifier
    return Deploy(feats, head, ck["mean"], ck["std"]).eval()


def export(name, out):
    import onnx
    c, m = MODELS[name], load_model(name)
    path = out / c["file"]
    torch.onnx.export(m, torch.zeros(2, 1, 128, 800), str(path), input_names=["mel"], output_names=["logits", "prob"],
                      dynamic_axes={k: {0: "batch"} for k in ("mel", "logits", "prob")}, opset_version=17, dynamo=False)
    g = onnx.load(str(path))
    for k, v in dict(model=name, classes=json.dumps(c["classes"]), input=c["input"], decision="argmax(prob)").items():
        e = g.metadata_props.add(); e.key, e.value = k, v
    onnx.checker.check_model(g); onnx.save(g, str(path))

    from onnx.reference import ReferenceEvaluator                                # official reference implementation, batch of 1 and of 2
    sess, worst = ReferenceEvaluator(str(path)), 0.0
    for b in (1, 2):
        x = (np.random.RandomState(b).randn(b, 1, 128, 800) * 2 - (6 if m.norm else 0)).astype(np.float32)
        with torch.no_grad():
            worst = max(worst, float(np.abs(sess.run(["prob"], {"mel": x})[0] - m(torch.from_numpy(x))[1].numpy()).max()))
    n = sum(p.numel() for p in m.parameters())
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, {n:,} parameters, max |ONNX - PyTorch| = {worst:.1e}", flush=True)
    assert worst < 1e-4


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=[*MODELS], default=None)
    ap.add_argument("--out", type=Path, default=HERE / "onnx")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    for n in ([a.model] if a.model else MODELS):
        export(n, a.out)
