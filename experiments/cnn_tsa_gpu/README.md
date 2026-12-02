# CNN-TSA (+ frequency-band selection, + age-specific) on ICBHI — lightweight model, GPU

The best **lightweight** model of `ICBHI_SOTA_summary.md`: *Age-specific CNN-TSA + FBS* (Fraihi, Karrakchou, Ghogho, arXiv 2507.20052), **4.6 M parameters, 1.24 G multiply-adds**,
paper score **4-class 62.68, 2-class 68.53** on the official ICBHI 60/40 split (the AST models that beat it have 86-190 M parameters).

| piece | what it is here |
|---|---|
| backbone | PANNs **CNN6**, AudioSet-pretrained (downloaded automatically, 23 MB): 4 blocks 64-128-256-512, 5x5 conv + BN + ReLU + 2x2 avg-pool, 4.30 M parameters |
| head | mean + max over frequency, **temporal self-attention** (Q,K: 512 -> 64, V: 512 -> 512, mean over time, 0.33 M), linear classifier |
| input | 16 kHz, cycles cut / cross-fade-repeated to 8 s, 64 mel bands 50-2000 Hz, window 1024, hop 512 (64 x 251) |
| training | Adam lr 1e-3, weight decay 1e-4, cosine annealing, batch 128 (64 age-specific), 200 epochs, class-weighted cross-entropy, SpecAugment |
| FBS (`02_fbs.py`) | Grad-CAM band importance in patient-wise K-fold CV, `I_f = mean_c A_c(f) - lambda * max-diff`, removes 4 bands per iteration (75 % = 48 bands, 50 % = 32 bands) |
| age-specific | one model for adults, one for children (`--mode age`, cut-off 18 y, routed by the patient's age) |

Checked on this code: **4,634,180 parameters** and **2.47 / 1.24 G multiply-adds** for 64 / 32 bands, the paper's 4.6 M and 2.48 / 1.24.
The paper does not give kernel sizes (taken from CNN6), the age cut-off, SpecAugment strength, TSA details, or its epoch-selection rule: these are my choices (marked `# CHOICE` in `common.py`).

## Honest protocol
Per seed the epoch is chosen on **validation patients** (20 % of the TRAIN patients); FBS uses CV on the train patients only; the **test patients choose nothing**.
`04_report.py` shows both the best-validation epoch and the **last epoch** (the paper's fixed 200 epochs), single-seed mean +- sd and the seed ensemble with a patient-bootstrap CI.
The paper does not say how its epoch was selected, so a gap to its numbers is not by itself a bug.

## Stages (each one is independent and can be re-run)
| script | does | GPU |
|---|---|---|
| `01_prepare.py` | cycles -> 8 s -> log-mel, cached in `cache/` (once, a few minutes) | optional |
| `02_fbs.py` | frequency-band selection -> `masks/fbs_<task>_<75|50>.json` (the longest stage: K x iterations trainings) | yes |
| `03_train.py` | trains one configuration (global or age-specific, with or without a mask), several seeds -> `runs/<tag>/` | yes |
| `04_report.py` | tables, per-class metrics, confusion matrices, comparison with the paper -> `runs/report.md`, `runs/summary.csv` | no |
| `run_all.py` | all of the above for presets `smoke`, `quick`, `standard`, `paper` | yes |

## Run it on another PC with an NVIDIA GPU
1. Copy this whole folder (`cnn_tsa_gpu/`, it is self-contained: the official split file is inside) to the other PC. Python 3.10+.
2. Environment:
   ```
   python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install torch --index-url https://download.pytorch.org/whl/cu121     # pick the CUDA build for your driver: https://pytorch.org/get-started/locally/
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"      # must print True
   ```
3. ICBHI data (pick one):
   * **Kaggle (automatic):** put your Kaggle token in `~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` / `KAGGLE_KEY`); `01_prepare.py` downloads `vbookshelf/respiratory-sound-database` by itself.
   * **Manual:** download and unzip that dataset (or the official ICBHI 2017 files) and pass `--icbhi-dir <folder>`; the folder must contain `audio_and_txt_files` (the `.wav` + `.txt` cycles) and the demographic file (`demographic_info.txt`, needed only for `--mode age`).
4. The AudioSet CNN6 weights are downloaded on first use to `weights/Cnn6_mAP=0.343.pth` (Zenodo). Offline: copy that file there by hand, or use `--pretrained none` (worse).
5. Check everything in minutes (also works on CPU): `python run_all.py --preset smoke --tasks 4class`
6. Real run — everything for both tasks:
   ```
   python run_all.py --preset standard [--icbhi-dir <folder>]        # 3 seeds x 200 epochs; use --preset paper for 5 seeds, --preset quick for 1 seed x 60 epochs
   ```
   Or by hand, stage by stage (4-class shown; use `--task 2class` for gate 1):
   ```
   python 01_prepare.py [--icbhi-dir <folder>]
   python 03_train.py --task 4class --tag base      --seeds 0 1 2 3 4                          # CNN-TSA, no selection
   python 02_fbs.py   --task 4class --keep 0.75 0.5                                            # masks/fbs_4class_75.json, fbs_4class_50.json
   python 03_train.py --task 4class --tag fbs50     --mask masks/fbs_4class_50.json --seeds 0 1 2 3 4
   python 03_train.py --task 4class --tag age_fbs50 --mask masks/fbs_4class_50.json --mode age --seeds 0 1 2 3 4     # the paper's best configuration
   python 04_report.py
   ```
7. Bring back: `runs/report.md`, `runs/summary.csv` and `runs/*/probabilities.npz` + `runs/*/cycles_meta.csv` (+ `masks/*.json`). Every `03_train.py` epoch prints its time; one 200-epoch run is
   (epoch time x 200), so measure the first epochs before launching `standard` / `paper`. If the GPU runs out of memory lower `--bs` (e.g. 64); mixed precision is on (`--no-amp` to disable).

## Using a result as gate 1 of the CPU mixture of experts
`runs/<tag>/probabilities.npz` has the same format as the Colab notebooks (column 0 = P(Normal); for `--task 2class` columns are `[P(N), P(abnormal), 0, 0]`). On the PC with the project:
`python moe_gate2_e12.py --gate1-npz <runs/tag>/probabilities.npz` (the `cycles_meta.csv` must be next to it).
