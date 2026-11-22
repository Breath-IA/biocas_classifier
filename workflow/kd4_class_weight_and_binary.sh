#!/bin/bash
# PREGUNTA: ¿se arregla el recall de WC con peso de clase? ¿y se mejora N vs anormal con un modelo binario?
# at_r15_w05 / at_r15_w10 (peso de clase 0.5 / 1.0 sobre rand15) y at_r15_bin (estudiante de 2 clases). Resultado: WC casi no mejora; el binario no supera a colapsar el de 4 clases (67.5).
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
A="--arch at_mn10 --prefix mel32 --lr 3e-4 --ens-mode random --ens-k 15"
for s in 0 1 2; do
  $PY -W ignore -m student.train_student --name at_r15_w05 --soft-weight 0.5 --seed $s $A > runs/student_logs/at_r15_w05_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_r15_w10 --soft-weight 1.0 --seed $s $A > runs/student_logs/at_r15_w10_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_r15_bin --binary 1 --seed $s $A > runs/student_logs/at_r15_bin_s$s.log 2>&1
done
echo done >> runs/student_wc_queue.log
