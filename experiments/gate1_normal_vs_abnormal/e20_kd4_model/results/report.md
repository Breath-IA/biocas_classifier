# Respiratory sound classifiers: model report

This report describes two small neural networks that classify one respiratory cycle (one breath) from a lung sound recording, and their results on the official ICBHI 2017 test set. **MobileNetV3** decides whether the cycle is normal or abnormal. **EfficientNet-B0** names the sound: normal, crackle, wheeze, or both.

## 1. Summary

|  | MobileNetV3 (normal vs abnormal) | EfficientNet-B0 (4 classes) |
|---|---|---|
| Score on the test set | **67.6** (95 % interval 63.1–71.8) | **62.4** (95 % interval 57.4–67.1) |
| Sensitivity (Se) | 58.6 | 38.1 |
| Specificity (Sp) | 76.6 | 86.6 |
| Trainable parameters | 4,204,306 | 4,012,096 |
| Multiply-accumulates per cycle | 429 million | 769 million |
| Pre-trained on | AudioSet | ImageNet |
| File | `mobilenetv3_binary.onnx`, 16.9 MB | `efficientnet_b0_4class.onnx`, 16.0 MB |

Score = (Se + Sp) / 2. Sp is the share of normal cycles recognised as normal. Se is the share of abnormal cycles classified correctly; with 4 classes the exact type must be right. The two Scores therefore measure different tasks and should not be compared directly (section 4.3 compares them on the same task).

- MobileNetV3 detects 690 of 1177 abnormal cycles (59 %) and raises a false alarm on 369 of 1579 normal cycles (23 %).
- EfficientNet-B0 is good at recognising normal cycles but weak on wheezes (26 % recognised) and on cycles with both sounds (17 %).
- Neither model is accurate enough to be used alone for a medical decision.

## 2. Preprocessing

Both networks receive an image of the sound: a log-mel spectrogram of 128 frequency bands × 800 time frames (8 s). **Each network has its own front end and they are not interchangeable.** The figure follows one real test cycle that contains both crackles and wheezes (recording `133_3p2_Pr_mc_AKGC417L`, 4.66–7.42 s).

![Preprocessing steps with a real cycle](preprocessing.png)

- The STFT is centred with reflection padding, and its power |X|² is used. The 801st frame is dropped.
- The EfficientNet-B0 normalisation (mean −7.967, standard deviation 4.189, from the training set) is inside its `.onnx` file. Feed the plain log-mel and do not normalise it again.
- The dark vertical lines at 2.8 s and 5.5 s are the joins between repetitions of the cycle, not lung sounds.
- The white horizontal lines in 3a are 3 of the 128 bands (numbers 2, 7 and 16, counting from 0) that are always empty: at low frequency those filters are narrower than the spacing of the FFT. The network was trained this way, so keep them.
- Of the 381 test recordings, 58 were made at 4 kHz and 6 at 10 kHz (the rest at 44.1 kHz). At 4 kHz there is no real energy above 2 kHz, whatever the front end.
- Code: `workflow/student/mel_cache.py` (16 kHz), `workflow/student/mel_cache_at.py` and `mel_frontend.py` (32 kHz).

## 3. Structure

### 3.1 MobileNetV3

An input convolution, 15 inverted-residual blocks, a 1×1 convolution, global pooling and a two-layer classifier. ReLU is used in `features.1` to `features.6`; Hardswish elsewhere. Eight blocks include squeeze-and-excitation (SE).

![Structure of MobileNetV3](structure_MobileNetV3.png)

### 3.2 EfficientNet-B0

An input convolution, 16 MBConv blocks, all with squeeze-and-excitation, a 1×1 convolution, global pooling and one linear layer.

![Structure of EfficientNet-B0](structure_EfficientNetB0.png)

### 3.3 Training

Both were trained by distillation on the official training set (4142 cycles): they imitate the probabilities given by an ensemble of BTS teacher models, picking one of 15 teachers at random for each sample, without the original labels. AdamW, 30 epochs, batch 32, learning rate 3e-4 (MobileNetV3) and 5e-4 (EfficientNet-B0), with SpecAugment and mixup inside each class. The last epoch is kept.

## 4. Evaluation

The exported `.onnx` files were run on the official ICBHI 2017 test set: 2756 cycles from 49 patients (1579 normal, 649 crackle, 385 wheeze, 143 both). The predicted class is the one with the highest probability; no threshold was adjusted.

### 4.1 MobileNetV3: normal vs abnormal

| True \ predicted | Normal | Abnormal |
|---|---|---|
| **Normal** (n=1579) | 1210 (76.6 %) | 369 (23.4 %) |
| **Abnormal** (n=1177) | 487 (41.4 %) | 690 (58.6 %) |

| Score | Se | Sp | Accuracy | AUC | Precision (abnormal) | F1 (abnormal) |
|---|---|---|---|---|---|---|
| **67.6** | 58.6 | 76.6 | 68.9 | 0.731 | 65.2 | 61.7 |

Abnormal cycles detected, by type: crackle 58 %, wheeze 58 %, both 64 %.

### 4.2 EfficientNet-B0: 4 classes

| True \ predicted | Normal | Crackle | Wheeze | Both |
|---|---|---|---|---|
| **Normal** (n=1579) | 1367 (86.6 %) | 159 (10.1 %) | 51 (3.2 %) | 2 (0.1 %) |
| **Crackle** (n=649) | 309 (47.6 %) | 323 (49.8 %) | 10 (1.5 %) | 7 (1.1 %) |
| **Wheeze** (n=385) | 224 (58.2 %) | 33 (8.6 %) | 102 (26.5 %) | 26 (6.8 %) |
| **Both** (n=143) | 57 (39.9 %) | 15 (10.5 %) | 47 (32.9 %) | 24 (16.8 %) |

| Class | Cycles | Recall | Precision | F1 |
|---|---|---|---|---|
| Normal | 1579 | 86.6 | 69.9 | 77.3 |
| Crackle | 649 | 49.8 | 60.9 | 54.8 |
| Wheeze | 385 | 26.5 | 48.6 | 34.3 |
| Both | 143 | 16.8 | 40.7 | 23.8 |

The most frequent error is calling an abnormal cycle normal: 590 of 1177. Cycles with both sounds are seldom recognised as such, partly because there are few of them (363 in training).

![confusion_MobileNetV3](confusion_MobileNetV3.png) ![confusion_EfficientNetB0](confusion_EfficientNetB0.png)

### 4.3 Both models on the same task

Counting crackle, wheeze and both as abnormal, EfficientNet-B0 can also answer the normal vs abnormal question:

| Model | Score | 95 % interval | Se | Sp | AUC |
|---|---|---|---|---|---|
| MobileNetV3 | 67.6 | 63.1–71.8 | 58.6 | 76.6 | 0.731 |
| EfficientNet-B0, grouped | 68.2 | 63.5–72.1 | 49.9 | 86.6 | 0.734 |

The overall performance is practically the same. The balance differs: MobileNetV3 finds more abnormal cycles; EfficientNet-B0 raises fewer false alarms.

### 4.4 Reading these numbers

- Each file is one training run out of three (EfficientNet-B0 seed 1, MobileNetV3 seed 0). The averages over three runs given in the architecture document are 62.1 ± 0.3 and 67.4 ± 0.3; use those to compare with other work.
- The 95 % intervals come from resampling the 49 test patients 2000 times. They are wide because there are few patients.
- Patients 156 and 218 have recordings in both the training and the test set. This is a property of the official split.
- All data come from one dataset. Performance with other patients, stethoscopes or rooms has not been measured.

## 5. ONNX files

|  | Name | Shape | Content |
|---|---|---|---|
| Input | `mel` | (batch, 1, 128, 800), float32 | log-mel of the cycle, section 2 |
| Output | `logits` | (batch, classes) | values before softmax |
| Output | `prob` | (batch, classes) | probabilities; the decision is the largest |

Class order: MobileNetV3 = normal, abnormal. EfficientNet-B0 = normal, crackle, wheeze, both. It is also stored in the file's metadata. ONNX opset 17, 32-bit floats, any batch size.

```bash
python export_onnx.py      # model.pt -> onnx/
python evaluate.py         # test set results -> results/metrics.json
python make_report.py      # figures and this report
```

Checks made:

- On the whole test set, the `.onnx` files give the same confusion matrices as the PyTorch models in 32-bit precision.
- The metrics delivered with the models differ by at most 3 cycles per cell (Scores 67.8 and 62.4). They had been computed in 16-bit mixed precision, which changes a few borderline cycles.
- ONNX Runtime is not available for the Python version of this PC. The graphs were executed node by node with PyTorch and checked against ONNX's reference implementation on 24 real cycles per model (largest difference 1e-06). They have not been run in ONNX Runtime itself.

Note on the architecture document (`ARQUITECTURA_MEJORES_MODELOS.pdf`): its parameter counts, operation counts and block tables match the files. Its section 6 gives a teacher temperature of T = 4, but in the training code this recipe uses the teacher probabilities without temperature (T = 1).
