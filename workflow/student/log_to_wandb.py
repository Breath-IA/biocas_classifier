"""Sube a WandB las corridas del estudiante YA terminadas (una corrida de WandB por experimento y semilla).

Lee runs/student/<exp>/s<seed>/test_metrics.json y la curva de perdida de runs/student_logs/<exp>_s<seed>.log.
Los entrenamientos nuevos de train_student.py ya se registran solos: no vuelvas a subir esos (se duplicarian).

Uso (desde workflow/):  python -m student.log_to_wandb [--mode online|offline] [--only at_ens_rand15 ...] [--dry]
"""
import argparse
import json
import re
from pathlib import Path

from student.report_results import EXPS, RUNS, ensure_binary_confusion
from student.wandb_utils import finish, log_epoch, log_final, start_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="biocas-destilacion")
    ap.add_argument("--mode", choices=["online", "offline"], default="online")
    ap.add_argument("--only", nargs="*", help="solo estos experimentos")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ensure_binary_confusion("at_r15_bin")
    n = 0
    for g, name, desc in EXPS:
        if a.only and name not in a.only:
            continue
        for f in sorted((RUNS / name).glob("s*/test_metrics.json")):
            m = json.load(open(f)); seed = m["seed"]
            lg = Path("runs/student_logs") / f"{name}_s{seed}.log"
            losses = [(int(e), float(l)) for e, l in re.findall(r"epoch\s+(\d+)\s+loss=([\d.]+)", lg.read_text(errors="ignore"))] if lg.exists() else []
            print(f"{name} s{seed}: {len(losses)} epocas de perdida", "(dry)" if a.dry else "")
            if a.dry:
                continue
            cfg = {k: v for k, v in m.items() if k not in ("confusion", "marg_confusion")}
            cfg.update(group_kd=g, descripcion=desc)
            run = start_run(name, seed, cfg, a.project, a.mode, [m["arch"], g, "backfill"])
            for e, l in losses:
                log_epoch(run, e, l, None)
            log_final(run, m, "binary" in m and bool(m["binary"]))
            finish(run); n += 1
    print("corridas subidas:", n)


if __name__ == "__main__":
    main()
