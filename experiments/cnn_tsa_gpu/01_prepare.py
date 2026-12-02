"""Stage 1: ICBHI cycles -> 16 kHz, 8 s (cross-fade repetition) -> 64-band log-mel (50-2000 Hz, window 1024, hop 512), cached in cache/icbhi_logmel.npz.
usage: python 01_prepare.py [--icbhi-dir <unzipped ICBHI / Kaggle folder>] [--smoke]
Without --icbhi-dir the Kaggle dataset 'vbookshelf/respiratory-sound-database' is downloaded with kagglehub (needs Kaggle credentials)."""
import argparse
from common import prepare_features

ap = argparse.ArgumentParser(); ap.add_argument("--icbhi-dir"); ap.add_argument("--smoke", action="store_true", help="tiny subset, checks the whole pipeline in minutes")
a = ap.parse_args()
prepare_features(a.icbhi_dir, a.smoke)
