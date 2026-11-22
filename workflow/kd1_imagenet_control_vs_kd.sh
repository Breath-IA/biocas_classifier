#!/bin/bash
# PREGUNTA: ¿destilar un solo profesor BTS ayuda a un estudiante pequeno con pesos de ImageNet?
# Compara st_ctl (sin KD) vs st_kd (KD de 1 profesor). MobileNetV3-L ImageNet, 3 semillas. Resultado: 56.2 -> 58.7.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
mkdir -p runs/student_logs
for s in 0 1 2; do
  $PY -m student.train_student --name st_ctl --kd 0 --seed $s > runs/student_logs/st_ctl_s$s.log 2>&1
  $PY -m student.train_student --name st_kd  --kd 1 --seed $s > runs/student_logs/st_kd_s$s.log 2>&1
done
echo done >> runs/student_queue.log
