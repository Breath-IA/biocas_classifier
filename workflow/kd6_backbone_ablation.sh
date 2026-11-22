#!/bin/bash
# PREGUNTA: ¿cuanto aporta el backbone / el preentrenamiento, con la misma receta rand15?
# at_r15_scratch (AudioSet sin preentrenar), at_r15_mn04 (0.72 M params), st_r15_mbv3 (ImageNet), st_r15_eb0 (EfficientNet-B0 ImageNet).
# Resultado: 45.5 / 59.3 / 59.9 / 62.1.  Espera a kd5.
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
PY=../breath_venv/Scripts/python
while [ ! -f runs/student_attr_queue.log ]; do sleep 20; done
E="--ens-mode random --ens-k 15"
AT="--prefix mel32 --lr 3e-4"
for s in 0 1 2; do
  $PY -W ignore -m student.train_student --name at_r15_scratch --arch at_mn10 --scratch 1 $AT $E --seed $s > runs/student_logs/at_r15_scratch_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name at_r15_mn04    --arch at_mn04 $AT $E --seed $s > runs/student_logs/at_r15_mn04_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name st_r15_mbv3    --arch mobilenet_v3_large $E --seed $s > runs/student_logs/st_r15_mbv3_s$s.log 2>&1
  $PY -W ignore -m student.train_student --name st_r15_eb0     --arch efficientnet_b0 $E --seed $s > runs/student_logs/st_r15_eb0_s$s.log 2>&1
done
echo done >> runs/student_bb_queue.log
