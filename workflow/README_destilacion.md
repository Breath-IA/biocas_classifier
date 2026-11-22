# Destilación de BTS a un estudiante pequeño (ICBHI 2017)

Objetivo: un clasificador de sonidos respiratorios **pequeño (≈4 M de parámetros, ≈5 MB en int8)** para edge, que se acerque al estado del arte
(≈62–65 de score en ICBHI con modelos de 90–190 M) destilando el modelo **BTS** (Kim et al., Interspeech 2024) con la receta **BTSd**
(Toikkanen y Kim, 2025: soft labels de un ensamble de 30 BTS, sin etiqueta dura).

- Datos: ICBHI 2017, split oficial (539/381 grabaciones, 4142/2756 ciclos), 4 clases: N, C (crackle), W (wheeze), WC (ambos).
- Métrica: `Score = (Se + Sp) / 2`. `Sp` = normales acertados / normales; `Se` = anormales acertados con su clase exacta / anormales.
  "N vs anormal" cuenta como acierto cualquier anormal marcado como anormal.
- Protocolo de todos los estudiantes: entrenamiento completo en el train oficial, **sin validación, última época, test evaluado una sola vez**
  (no se elige época ni umbral con el test), 3 semillas.
- Resultados completos (métricas, matrices de confusión, cuantización): [`resultados_destilacion.md`](resultados_destilacion.md) y
  [`resultados_destilacion/`](resultados_destilacion/) (figuras).

## Flujo

```
profesor BTS ──► logits  ─┐
ensamble 30 BTS (logits)  ├─► runs/teacher/*.npz|npy
                          │
audio ICBHI ─► log-mel ───┴─► runs/student_cache/{mel,mel32}_{train,test}.npz   (alineado fila a fila con el profesor)
                                   │
                         train_student.py ──► runs/student/<exp>/s<semilla>/{test_metrics.json, model.pt}
                                   │
                  quantize_eval.py / quantize_variants.py ──► runs/student/quant/
                                   │
                  report_results.py ──► resultados_destilacion.md + figuras      log_to_wandb.py ──► WandB
```

Se ejecuta todo **desde `workflow/`** con `../breath_venv/Scripts/python -m ...`.
Activos fuera del repo (en `breathai/`, junto a la carpeta del repo): `ckpt_bts/` (checkpoint BTS `bts_ckpt.bin`, `metadata.txt`, logits del ensamble BTSd) y
`ckpt_efficientat/` (MobileNetV3 preentrenado en AudioSet: `mn10_as_mAP_471.pt`, `mn04_as_mAP_432.pt`).

| Paso | Comando |
|---|---|
| Profesor (logits train/test) | `python -m teacher.bts_teacher --split train` y `--split test` |
| Cache mel 16 kHz (ImageNet) | `python -m student.mel_cache --split train` / `test` |
| Cache mel 32 kHz (EfficientAT) | `python -m student.mel_cache_at --split train` / `test` |
| Un entrenamiento | `python -m student.train_student --name at_ens_rand15 --arch at_mn10 --prefix mel32 --lr 3e-4 --ens-mode random --ens-k 15 --seed 0` |
| Cuantización int8 | `python -m student.quantize_eval --name at_ens_rand15 --arch at_mn10` y `python -m student.quantize_variants --name at_ens_rand15` |
| Informe | `python -m student.report_results` |
| Subir corridas viejas a WandB | `python -m student.log_to_wandb` |

## Los 6 experimentos (`kd1_…` a `kd6_….sh`)

Cada `.sh` es una cola que lanza sus entrenamientos con 3 semillas, uno tras otro; los de `kd3`, `kd5` y `kd6` esperan a que termine el anterior.
Se corrieron en este orden, cada uno por una pregunta que dejó el anterior.

| # | Archivo | Pregunta | Qué compara | Resultado (score) |
|---|---|---|---|---|
| 1 | `kd1_imagenet_control_vs_kd.sh` | ¿Destilar un profesor ayuda a un estudiante pequeño con pesos de ImageNet? | `st_ctl` (sin KD) vs `st_kd` (KD de 1 profesor) | 56.2 → 58.7 |
| 2 | `kd2_audioset_control_vs_kd.sh` | ¿Y con un backbone preentrenado en AudioSet? | `at_ctl` vs `at_kd` | 56.1 → 59.5 |
| 3 | `kd3_audioset_ensemble_softlabels.sh` | ¿Mejor con soft labels del ensamble de 30 profesores? | `at_ens_mean5` (media de 5) vs `at_ens_rand15` (1 al azar de 15) | 59.6 y **61.5** |
| 4 | `kd4_class_weight_and_binary.sh` | ¿Se arregla el recall de WC con peso de clase? ¿Un modelo binario mejora N vs anormal? | `at_r15_w05`, `at_r15_w10`, `at_r15_bin` | WC casi igual; binario 67.4 = colapsar el de 4 clases |
| 5 | `kd5_attribute_loss.sh` | ¿Una pérdida sobre crackle/wheeze (tipo PAC-KD) corrige WC? | `at_r15_attr1`, `at_r15_attr1_w05` | No (recall de WC 0.11–0.15) |
| 6 | `kd6_backbone_ablation.sh` | ¿Cuánto aporta el backbone y el preentrenamiento con la misma receta? | `at_r15_scratch`, `at_r15_mn04`, `st_r15_mbv3`, `st_r15_eb0` | 45.5 / 59.3 / 59.9 / **62.1** |

Convención de nombres: `st_` = backbone torchvision con ImageNet sobre mel de 16 kHz; `at_` = EfficientAT (AudioSet) sobre mel de 32 kHz;
`r15` = soft labels "1 profesor al azar de 15 por muestra".

Banderas de `train_student.py`: `--kd 1` (KL con un profesor), `--ens-mode mean|random --ens-k K` (soft labels del ensamble, sustituyen a la etiqueta dura),
`--soft-weight P` (peso de clase a la potencia P sobre las soft labels), `--attr-lambda L` (pérdida de marginales crackle/wheeze), `--binary 1` (N vs anormal),
`--scratch 1` (backbone sin preentrenar), `--T`, `--lambda-kd`, `--epochs`, `--lr`.

## Lo que muestran los resultados

- **Preentrenar es lo que más pesa** (sin preentrenar: 45.5). La destilación suma ≈3 puntos con un profesor y ≈5 con el ensamble (receta rand15).
- **El backbone de AudioSet no explica la ventaja**: EfficientNet-B0 con ImageNet queda igual o mejor (62.1 contra 61.5). Importa más la receta.
- **Punto débil**: sensibilidad ≈ 38 y recall de WC ≈ 0.11. El score sube sobre todo por especificidad. El peso de clase y la pérdida de atributos no lo arreglan.
- **Edge**: en int8 con calibración por percentil y la primera convolución en fp32, el modelo pasa de 17.0 a 4.76 MB sin perder score.
  La latencia no está medida de forma fiable (se midió con entrenamientos en paralelo; el int8 tampoco fue más rápido en una CPU x86 de escritorio).
- **Cuantización, anomalía**: la variante `entropy` da lo mismo que `minmax` (probablemente no se aplicó); no usarla como resultado.
- **Semilla repetida**: `at_r15_bin` semilla 1 se cayó con un error de CUDA (`illegal memory access`) en la cola original y se volvió a correr aparte.
- **Ruido**: la desviación entre semillas va de ±0.1 a ±1.2; diferencias menores de ~1 punto no son concluyentes.

## WandB

- Proyecto: **`biocas-destilacion`**. Una corrida por (experimento, semilla), con `group` = nombre del experimento para comparar las semillas.
  Registra la pérdida por época, las métricas de test (`test/score`, `test/se`, `test/sp`, `test/acc`, recall por clase, F1 macro…), la matriz de confusión y la tabla por clase.
- Los entrenamientos nuevos de `train_student.py` se registran solos. Opciones: `--wandb-mode online|offline|disabled` (sin `wandb login`, el modo online cae a offline; luego `wandb sync runs/wandb/<run>`) y `--wandb-project`.
- Las corridas anteriores a este cambio se subieron una vez con `log_to_wandb.py` (etiqueta `backfill`). **No lo vuelvas a ejecutar sobre las mismas**: duplicaría las corridas.
  Se puede limitar con `--only <exp>`. La carpeta local de WandB es `runs/wandb/` (ignorada por git).

## Archivos

```
teacher/bts_teacher.py            profesor BTS (reproduce 63.82) y volcado de logits
student/mel_cache.py, mel_cache_at.py   cache de log-mel alineado con el profesor
student/efficientat/              copia de fschmid56/EfficientAT (MIT), MobileNetV3 AudioSet
student/train_student.py          entrenamiento del estudiante (KD, soft labels de ensamble, binario, atributos…)
student/quantize_eval.py          exportación ONNX + int8 (ExportWrap: el modelo hace squeeze/unsqueeze del lote)
student/quantize_variants.py      variantes de calibración y capas excluidas
student/report_results.py         informe de métricas y matrices de confusión
student/wandb_utils.py, log_to_wandb.py   registro en WandB
kd1_….sh … kd6_….sh               las 6 colas de experimentos
resultados_destilacion.md, resultados_destilacion/   informe generado
runs/                             (ignorado por git) logits, caches, resultados, logs
```
