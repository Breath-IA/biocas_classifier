"""
hydra_compat.py — importar ANTES de `import hydra`.

Hydra 1.3.x (última: 1.3.8) + Python ≥3.14: argparse valida el help de `--shell-completion`
y falla con "badly formed help string". Se desactiva solo ese chequeo, solo en este proceso.
"""
import argparse
import sys

if sys.version_info >= (3, 14):
    argparse.ArgumentParser._check_help = lambda self, action: None
