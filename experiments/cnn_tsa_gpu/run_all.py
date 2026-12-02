"""Runs the whole experiment: prepare -> (per task) FBS masks -> base / FBS 75 % / FBS 50 % / age-specific + FBS 50 % -> report.
usage: python run_all.py --preset smoke|quick|standard|paper [--tasks 4class 2class] [--icbhi-dir DIR] [--skip-fbs]
smoke    tiny subset, 2 epochs: checks the pipeline (minutes, also on CPU)
quick    1 seed, 60 epochs, FBS with 3 folds x 15 epochs
standard 3 seeds, 200 epochs (the paper's), FBS with 5 folds x 30 epochs
paper    5 seeds, 200 epochs, FBS with 5 folds x 30 epochs (the paper's mean over 5 runs)"""
import argparse, subprocess, sys
from pathlib import Path

PRESETS = {"smoke": dict(epochs=2, seeds=[0], fbs_epochs=1, folds=2, remove=16, extra=["--smoke"]), "quick": dict(epochs=60, seeds=[0], fbs_epochs=15, folds=3, remove=4, extra=[]),
           "standard": dict(epochs=200, seeds=[0, 1, 2], fbs_epochs=30, folds=5, remove=4, extra=[]), "paper": dict(epochs=200, seeds=[0, 1, 2, 3, 4], fbs_epochs=30, folds=5, remove=4, extra=[])}
ap = argparse.ArgumentParser(); ap.add_argument("--preset", choices=list(PRESETS), required=True); ap.add_argument("--tasks", nargs="+", default=["4class", "2class"])
ap.add_argument("--icbhi-dir"); ap.add_argument("--skip-fbs", action="store_true"); ap.add_argument("--pretrained", default="auto"); a = ap.parse_args()
P = PRESETS[a.preset]; here = Path(__file__).resolve().parent; suf = "_smoke" if a.preset == "smoke" else ""
def run(script, *args):
    cmd = [sys.executable, str(here / script), *map(str, args)]; print("\n$", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, cwd=here)
run("01_prepare.py", *(["--icbhi-dir", a.icbhi_dir] if a.icbhi_dir else []), *P["extra"])
for task in a.tasks:
    tag = lambda n: f"{task}_{n}{suf}"; seeds = ["--seeds", *P["seeds"]]; common = ["--task", task, "--epochs", P["epochs"], "--pretrained", a.pretrained, *P["extra"]]
    run("03_train.py", *common, "--tag", tag("base"), *seeds)
    if not a.skip_fbs:
        run("02_fbs.py", "--task", task, "--keep", 0.75, 0.5, "--folds", P["folds"], "--epochs", P["fbs_epochs"], "--remove", P["remove"], "--pretrained", a.pretrained, *P["extra"])
        for k in (75, 50):
            run("03_train.py", *common, "--tag", tag(f"fbs{k}"), "--mask", f"masks/fbs_{task}_{k}{suf}.json", *seeds)
        run("03_train.py", *common, "--tag", tag("age_fbs50"), "--mode", "age", "--mask", f"masks/fbs_{task}_50{suf}.json", *seeds)
    else:
        run("03_train.py", *common, "--tag", tag("age"), "--mode", "age", *seeds)
run("04_report.py", *[str(here / "runs" / f"{t}_{n}{suf}") for t in a.tasks for n in (["base", "age"] if a.skip_fbs else ["base", "fbs75", "fbs50", "age_fbs50"])])
