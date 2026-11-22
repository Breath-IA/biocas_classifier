#!/bin/bash
# PREGUNTA: ¿una perdida sobre los marginales crackle/wheeze (tipo PAC-KD) corrige WC?
# at_r15_attr1 y at_r15_attr1_w05 sobre rand15. Resultado: no (WC recall sigue en 0.11-0.15).
# Espera a kd4.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
while [ ! -f runs/student_wc_queue.log ]; do sleep 20; done
A="--arch at_mn10 --prefix mel32 --lr 3e-4 --ens-mode random --ens-k 15"
for s in 0 1 2; do
  $PY -W ignore -m student.train_student --name at_r15_attr1     --attr-lambda 1 --seed $s $A > runs/student_logs/at_r15_attr1_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_r15_attr1_w05 --attr-lambda 1 --soft-weight 0.5 --seed $s $A > runs/student_logs/at_r15_attr1_w05_s$s.log 2>&1
done
echo done >> runs/student_attr_queue.log
