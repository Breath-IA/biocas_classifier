#!/bin/bash
# PREGUNTA: ¿lo mismo con un backbone preentrenado en AudioSet (EfficientAT mn10)?
# Compara at_ctl (sin KD) vs at_kd (KD de 1 profesor). 3 semillas. Resultado: 56.1 -> 59.5.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
mkdir -p runs/student_logs
A="--arch at_mn10 --prefix mel32 --lr 3e-4"
for s in 0 1 2; do
  $PY -W ignore -m student.train_student --name at_ctl --kd 0 --seed $s $A > runs/student_logs/at_ctl_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_kd  --kd 1 --seed $s $A > runs/student_logs/at_kd_s$s.log 2>&1
done
echo done >> runs/student_at_queue.log
