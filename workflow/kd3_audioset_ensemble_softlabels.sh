#!/bin/bash
# PREGUNTA: ¿mejor usar soft labels del ensamble de 30 profesores BTS (receta BTSd)?
# at_ens_mean5 (media de 5 profesores) vs at_ens_rand15 (un profesor al azar de 15 por muestra). Resultado: 59.6 y 61.5 (la mejor receta).
# Espera a kd2 (necesita su log de fin).
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
while [ ! -f runs/student_at_queue.log ]; do sleep 20; done     # espera a la tanda at_ctl/at_kd
A="--arch at_mn10 --prefix mel32 --lr 3e-4"
for s in 0 1 2; do
  $PY -W ignore -m student.train_student --name at_ens_mean5   --ens-mode mean   --ens-k 5  --seed $s $A > runs/student_logs/at_ens_mean5_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_ens_rand15  --ens-mode random --ens-k 15 --seed $s $A > runs/student_logs/at_ens_rand15_s$s.log 2>&1
done
echo done >> runs/student_ens_queue.log
