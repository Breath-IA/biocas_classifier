# e12 exported models: CRNN, wheeze (W) vs fine crackle (FC)

Written by the "7 · Export" section of `../gate2_crnn_icbhi_colab.ipynb` (preset `standard`, 3 seeds). One file per training condition:

| file | trained on | test results (seed ensemble, validation threshold) |
|---|---|---|
| `e12_crnn_icbhi.pt` | ICBHI train patients | ICBHI test: AUC 0.746, balanced acc. 0.666 · SPRSound 2025: AUC 0.719 |
| `e12_crnn_spr.pt` | SPRSound 2022–2024 | see `../results_local/report.md` |
| `e12_crnn_spr_icbhi.pt` | both | see `../results_local/report.md` |

Each `.pt` is a dictionary: `state_dicts` (one per seed, best validation epoch), `params` (CRNN hyperparameters), `preprocessing` (log-mel settings),
`threshold_val` (decision threshold chosen on validation), `test_metrics`, `confusion_matrices`. The model outputs P(FC); the ensemble averages the 3 seeds.

## Use on another machine

Copy `crnn_w_fc.py` and the `.pt` file. Install `torch` (CPU or CUDA build), `numpy`, `scipy`, `soundfile`. Then:

```python
from crnn_w_fc import load_ensemble, predict_wav
model = load_ensemble("e12_crnn_icbhi.pt")            # GPU if available, else CPU; or device="cpu"
p_fc = predict_wav(model, "recording.wav", [(0.5, 2.7), (2.7, 4.9)])   # events: (start, end) in seconds
print(model.labels(p_fc))                             # ["W", "FC", ...] at the validation threshold
```

Command line: `python crnn_w_fc.py e12_crnn_icbhi.pt recording.wav` (ICBHI: reads `recording.txt` cycles next to it), or
`python crnn_w_fc.py e12_crnn_icbhi.pt recording.wav 0.5 2.7` for a single event.

Input: any sample rate (resampled to 4 kHz), mono (first channel), one event at a time (centre 3 s crop, shorter events are tiled). Events shorter than 64 samples get NaN.
The model only separates W from FC: use it on events already known to be adventitious (gate 1 decides normal vs abnormal).

Checked: loading `e12_crnn_icbhi.pt` with `crnn_w_fc.py` and predicting the ICBHI test cycles from the raw `.wav` files gives the notebook's numbers exactly
(335 events, AUC 0.746, confusion matrix W→W 108, W→FC 45, FC→W 68, FC→FC 114); CPU and GPU outputs agree to 2e-7.
