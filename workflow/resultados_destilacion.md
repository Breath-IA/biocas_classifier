# Resultados de la destilación (ICBHI 2017, split oficial)

Generado por `python -m student.report_results`. Test oficial (2756 ciclos: 1579 N, 649 C, 385 W, 143 WC), 3 semillas por experimento, última época, test evaluado una sola vez. `Score = (Se + Sp) / 2`; media ± desviación entre semillas.
Los experimentos están descritos en `README_destilacion.md`.

## Resumen

| Grupo | Experimento | Modelo base | Preentrenamiento | Etiquetas de entrenamiento | Parámetros | Score | Se | Sp | Acc | F1 macro | N vs anormal (score) | Se / Sp (N vs anormal) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kd1 | `st_ctl` | MobileNetV3-Large (torchvision) | ImageNet | etiqueta dura | 4,206,868 (4.21 M) | **56.2 ± 1.1** | 42.4 ± 0.8 | 70.0 ± 3.1 | 58.2 ± 1.4 | 44.8 ± 0.5 | 64.9 ± 1.0 | 59.8 ± 1.9 / 70.0 ± 3.1 |
| kd1 | `st_kd` | MobileNetV3-Large (torchvision) | ImageNet | etiqueta dura + KD de 1 profesor | 4,206,868 (4.21 M) | **58.7 ± 0.4** | 41.1 ± 2.8 | 76.4 ± 2.1 | 61.3 ± 0.3 | 47.4 ± 1.0 | 66.3 ± 0.8 | 56.2 ± 3.3 / 76.4 ± 2.1 |
| kd2 | `at_ctl` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | etiqueta dura | 4,206,868 (4.21 M) | **56.1 ± 0.7** | 35.3 ± 1.4 | 76.9 ± 0.5 | 59.2 ± 0.7 | 43.5 ± 1.4 | 64.7 ± 0.5 | 52.4 ± 0.8 / 76.9 ± 0.5 |
| kd2 | `at_kd` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | etiqueta dura + KD de 1 profesor | 4,206,868 (4.21 M) | **59.5 ± 1.2** | 36.1 ± 2.8 | 82.9 ± 0.9 | 62.9 ± 1.0 | 46.6 ± 1.7 | 66.6 ± 1.3 | 50.2 ± 3.1 / 82.9 ± 0.9 |
| kd3 | `at_ens_mean5` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | soft labels: media de 5 profesores | 4,206,868 (4.21 M) | **59.6 ± 0.8** | 35.6 ± 1.9 | 83.5 ± 0.5 | 63.1 ± 0.6 | 44.9 ± 1.4 | 66.1 ± 0.4 | 48.8 ± 1.2 / 83.5 ± 0.5 |
| kd3 | `at_ens_rand15` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | soft labels: rand15 | 4,206,868 (4.21 M) | **61.5 ± 0.1** | 38.1 ± 0.2 | 84.9 ± 0.3 | 64.9 ± 0.1 | 45.9 ± 0.2 | 67.4 ± 0.5 | 50.0 ± 0.9 / 84.9 ± 0.3 |
| kd4 | `at_r15_w05` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | rand15 + peso de clase 0.5 | 4,206,868 (4.21 M) | **61.1 ± 0.5** | 38.6 ± 1.2 | 83.6 ± 0.4 | 64.4 ± 0.4 | 46.3 ± 1.1 | 67.4 ± 0.4 | 51.1 ± 1.1 / 83.6 ± 0.4 |
| kd4 | `at_r15_w10` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | rand15 + peso de clase 1.0 | 4,206,868 (4.21 M) | **61.1 ± 0.5** | 40.2 ± 1.4 | 81.9 ± 0.6 | 64.1 ± 0.4 | 47.0 ± 0.7 | 67.5 ± 0.4 | 53.2 ± 0.8 / 81.9 ± 0.6 |
| kd4 | `at_r15_bin` | MobileNetV3-Large (EfficientAT mn10), 2 clases | AudioSet | rand15 agrupado en N / anormal | 4,204,306 (4.20 M) | **67.4 ± 0.3** | 56.7 ± 1.6 | 78.0 ± 1.1 | 68.9 ± 0.2 | 67.6 ± 0.3 | 67.4 ± 0.3 | 56.7 ± 1.6 / 78.0 ± 1.1 |
| kd5 | `at_r15_attr1` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | rand15 + pérdida de atributos | 4,206,868 (4.21 M) | **61.4 ± 0.2** | 37.5 ± 0.8 | 85.3 ± 0.4 | 64.9 ± 0.2 | 45.6 ± 1.2 | 67.3 ± 0.5 | 49.3 ± 1.3 / 85.3 ± 0.4 |
| kd5 | `at_r15_attr1_w05` | MobileNetV3-Large (EfficientAT mn10) | AudioSet | rand15 + atributos + peso 0.5 | 4,206,868 (4.21 M) | **61.5 ± 0.4** | 37.3 ± 0.5 | 85.6 ± 0.2 | 65.0 ± 0.3 | 45.8 ± 0.7 | 67.5 ± 0.7 | 49.3 ± 1.4 / 85.6 ± 0.2 |
| kd6 | `at_r15_scratch` | MobileNetV3-Large (EfficientAT mn10) | ninguno (pesos aleatorios) | soft labels: rand15 | 4,206,868 (4.21 M) | **45.5 ± 0.9** | 32.6 ± 0.3 | 58.5 ± 1.7 | 47.4 ± 1.0 | 34.6 ± 1.1 | 54.1 ± 1.4 | 49.8 ± 1.4 / 58.5 ± 1.7 |
| kd6 | `at_r15_mn04` | MobileNetV3 ancho 0.4 (EfficientAT mn04) | AudioSet | soft labels: rand15 | 715,300 (0.72 M) | **59.3 ± 1.1** | 41.4 ± 0.8 | 77.3 ± 3.0 | 61.9 ± 1.4 | 44.7 ± 1.5 | 65.7 ± 0.8 | 54.2 ± 1.3 / 77.3 ± 3.0 |
| kd6 | `st_r15_mbv3` | MobileNetV3-Large (torchvision) | ImageNet | soft labels: rand15 | 4,206,868 (4.21 M) | **59.9 ± 0.3** | 40.6 ± 1.9 | 79.1 ± 1.3 | 62.7 ± 0.1 | 45.2 ± 1.7 | 66.5 ± 0.4 | 53.9 ± 2.1 / 79.1 ± 1.3 |
| kd6 | `st_r15_eb0` | EfficientNet-B0 (torchvision) | ImageNet | soft labels: rand15 | 4,012,096 (4.01 M) | **62.1 ± 0.3** | 39.4 ± 0.8 | 84.9 ± 1.4 | 65.5 ± 0.4 | 47.3 ± 0.8 | 68.2 ± 0.5 | 51.5 ± 1.1 / 84.9 ± 1.4 |

*Binario: en `at_r15_bin` el score, Se y Sp ya son los de N vs anormal; la F1 macro y la Acc son de 2 clases, no comparables con las de 4.*

## Detalle por experimento

Matrices de confusión: filas = clase real, columnas = predicha; cada celda es `% de la fila (ciclos por semilla, promedio)`. La tabla por clase usa la suma de las 3 semillas.

### `st_ctl` — MobileNetV3-L ImageNet, sin KD

Score 56.2 ± 1.1 · Se 42.4 ± 0.8 · Sp 70.0 ± 3.1 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 70 % (1105) | 21 % (325) | 8 % (124) | 2 % (25) |
| **C** (n≈649) | 39 % (253) | 56 % (363) | 2 % (14) | 3 % (19) |
| **W** (n≈385) | 44 % (168) | 15 % (59) | 24 % (94) | 17 % (64) |
| **WC** (n≈143) | 36 % (52) | 16 % (23) | 18 % (26) | 29 % (42) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 70.0 | 70.0 | 70.0 |
| C | 55.9 | 47.2 | 51.2 |
| W | 24.4 | 36.4 | 29.2 |
| WC | 29.4 | 28.1 | 28.7 |

### `st_kd` — MobileNetV3-L ImageNet, KD de 1 profesor

Score 58.7 ± 0.4 · Se 41.1 ± 2.8 · Sp 76.4 ± 2.1 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 76 % (1206) | 16 % (249) | 7 % (111) | 1 % (13) |
| **C** (n≈649) | 43 % (278) | 52 % (337) | 3 % (17) | 3 % (18) |
| **W** (n≈385) | 50 % (191) | 9 % (35) | 26 % (99) | 16 % (60) |
| **WC** (n≈143) | 32 % (46) | 13 % (19) | 21 % (30) | 33 % (48) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 76.4 | 70.1 | 73.1 |
| C | 51.9 | 52.7 | 52.3 |
| W | 25.6 | 38.4 | 30.8 |
| WC | 33.3 | 34.5 | 33.9 |

### `at_ctl` — MobileNetV3-L AudioSet, sin KD

Score 56.1 ± 0.7 · Se 35.3 ± 1.4 · Sp 76.9 ± 0.5 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 77 % (1215) | 15 % (241) | 6 % (99) | 2 % (24) |
| **C** (n≈649) | 50 % (325) | 45 % (289) | 2 % (14) | 3 % (21) |
| **W** (n≈385) | 48 % (183) | 14 % (54) | 23 % (87) | 16 % (61) |
| **WC** (n≈143) | 37 % (53) | 15 % (21) | 21 % (29) | 28 % (40) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 76.9 | 68.4 | 72.4 |
| C | 44.6 | 47.8 | 46.1 |
| W | 22.5 | 37.9 | 28.2 |
| WC | 27.7 | 27.2 | 27.5 |

### `at_kd` — MobileNetV3-L AudioSet, KD de 1 profesor

Score 59.5 ± 1.2 · Se 36.1 ± 2.8 · Sp 82.9 ± 0.9 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 83 % (1309) | 12 % (187) | 4 % (68) | 1 % (15) |
| **C** (n≈649) | 51 % (330) | 45 % (291) | 2 % (11) | 2 % (16) |
| **W** (n≈385) | 52 % (200) | 10 % (39) | 24 % (93) | 14 % (53) |
| **WC** (n≈143) | 39 % (55) | 11 % (16) | 22 % (31) | 28 % (41) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 82.9 | 69.1 | 75.4 |
| C | 44.9 | 54.7 | 49.3 |
| W | 24.2 | 45.7 | 31.6 |
| WC | 28.4 | 32.5 | 30.3 |

### `at_ens_mean5` — AudioSet, soft labels: media de 5 profesores

Score 59.6 ± 0.8 · Se 35.6 ± 1.9 · Sp 83.5 ± 0.5 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 84 % (1319) | 12 % (186) | 4 % (67) | 0 % (7) |
| **C** (n≈649) | 51 % (328) | 47 % (302) | 2 % (12) | 1 % (7) |
| **W** (n≈385) | 56 % (214) | 11 % (42) | 24 % (92) | 10 % (37) |
| **WC** (n≈143) | 42 % (61) | 15 % (21) | 25 % (36) | 17 % (25) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 83.5 | 68.6 | 75.3 |
| C | 46.5 | 54.8 | 50.3 |
| W | 24.0 | 44.5 | 31.2 |
| WC | 17.5 | 33.0 | 22.9 |

### `at_ens_rand15` — AudioSet, soft labels: 1 profesor al azar de 15 (mejor receta)

Score 61.5 ± 0.1 · Se 38.1 ± 0.2 · Sp 84.9 ± 0.3 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 85 % (1341) | 9 % (148) | 6 % (88) | 0 % (3) |
| **C** (n≈649) | 49 % (315) | 48 % (314) | 2 % (13) | 1 % (6) |
| **W** (n≈385) | 54 % (209) | 10 % (39) | 30 % (117) | 5 % (19) |
| **WC** (n≈143) | 45 % (64) | 11 % (16) | 33 % (47) | 11 % (16) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 84.9 | 69.5 | 76.4 |
| C | 48.4 | 60.8 | 53.9 |
| W | 30.5 | 44.2 | 36.1 |
| WC | 11.4 | 36.8 | 17.4 |

### `at_r15_w05` — rand15 + peso de clase 0.5

Score 61.1 ± 0.5 · Se 38.6 ± 1.2 · Sp 83.6 ± 0.4 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 84 % (1320) | 10 % (165) | 6 % (90) | 0 % (4) |
| **C** (n≈649) | 49 % (316) | 48 % (313) | 2 % (12) | 1 % (8) |
| **W** (n≈385) | 51 % (198) | 10 % (39) | 32 % (123) | 7 % (25) |
| **WC** (n≈143) | 43 % (61) | 10 % (14) | 34 % (49) | 13 % (19) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 83.6 | 69.7 | 76.0 |
| C | 48.2 | 59.0 | 53.1 |
| W | 32.0 | 44.9 | 37.4 |
| WC | 13.1 | 32.9 | 18.7 |

### `at_r15_w10` — rand15 + peso de clase 1.0

Score 61.1 ± 0.5 · Se 40.2 ± 1.4 · Sp 81.9 ± 0.6 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 82 % (1293) | 11 % (177) | 7 % (104) | 0 % (4) |
| **C** (n≈649) | 47 % (305) | 50 % (321) | 2 % (12) | 2 % (11) |
| **W** (n≈385) | 49 % (190) | 10 % (38) | 34 % (131) | 7 % (26) |
| **WC** (n≈143) | 40 % (57) | 9 % (13) | 36 % (52) | 15 % (21) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 81.9 | 70.1 | 75.6 |
| C | 49.5 | 58.5 | 53.6 |
| W | 34.0 | 43.8 | 38.3 |
| WC | 14.9 | 34.0 | 20.7 |

### `at_r15_bin` — rand15, estudiante binario N vs anormal

Score 67.4 ± 0.3 · Se 56.7 ± 1.6 · Sp 78.0 ± 1.1 · 3 semillas · 4.20 M parámetros

| real \ predicho | Normal | Anormal |
|---|---|---|
| **Normal** (n≈1579) | 78 % (1232) | 22 % (347) |
| **Anormal** (n≈1177) | 43 % (510) | 57 % (667) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| Normal | 78.0 | 70.7 | 74.2 |
| Anormal | 56.7 | 65.8 | 60.9 |

### `at_r15_attr1` — rand15 + perdida de atributos (crackle/wheeze)

Score 61.4 ± 0.2 · Se 37.5 ± 0.8 · Sp 85.3 ± 0.4 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 85 % (1348) | 9 % (147) | 5 % (81) | 0 % (3) |
| **C** (n≈649) | 50 % (322) | 48 % (309) | 2 % (14) | 1 % (5) |
| **W** (n≈385) | 55 % (212) | 9 % (36) | 30 % (117) | 5 % (20) |
| **WC** (n≈143) | 44 % (63) | 12 % (17) | 33 % (47) | 11 % (15) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 85.3 | 69.3 | 76.5 |
| C | 47.6 | 60.8 | 53.4 |
| W | 30.5 | 45.2 | 36.4 |
| WC | 10.7 | 35.1 | 16.4 |

### `at_r15_attr1_w05` — rand15 + perdida de atributos + peso 0.5

Score 61.5 ± 0.4 · Se 37.3 ± 0.5 · Sp 85.6 ± 0.2 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 86 % (1352) | 9 % (142) | 5 % (81) | 0 % (4) |
| **C** (n≈649) | 50 % (322) | 47 % (308) | 2 % (12) | 1 % (7) |
| **W** (n≈385) | 55 % (211) | 10 % (37) | 30 % (115) | 6 % (22) |
| **WC** (n≈143) | 44 % (63) | 10 % (14) | 34 % (49) | 12 % (17) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 85.6 | 69.4 | 76.7 |
| C | 47.5 | 61.5 | 53.6 |
| W | 29.8 | 44.7 | 35.7 |
| WC | 11.7 | 33.3 | 17.3 |

### `at_r15_scratch` — rand15, MobileNetV3 AudioSet SIN preentrenar

Score 45.5 ± 0.9 · Se 32.6 ± 0.3 · Sp 58.5 ± 1.7 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 58 % (923) | 18 % (291) | 23 % (359) | 0 % (6) |
| **C** (n≈649) | 57 % (371) | 35 % (230) | 7 % (43) | 1 % (5) |
| **W** (n≈385) | 41 % (159) | 18 % (69) | 37 % (141) | 4 % (15) |
| **WC** (n≈143) | 42 % (61) | 24 % (34) | 25 % (36) | 9 % (12) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 58.5 | 61.0 | 59.7 |
| C | 35.5 | 36.9 | 36.2 |
| W | 36.6 | 24.4 | 29.3 |
| WC | 8.6 | 31.6 | 13.6 |

### `at_r15_mn04` — rand15, MobileNetV3 AudioSet ancho 0.4 (0.72 M)

Score 59.3 ± 1.1 · Se 41.4 ± 0.8 · Sp 77.3 ± 3.0 · 3 semillas · 0.72 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 77 % (1220) | 12 % (196) | 10 % (161) | 0 % (2) |
| **C** (n≈649) | 45 % (295) | 50 % (326) | 4 % (25) | 0 % (3) |
| **W** (n≈385) | 48 % (186) | 10 % (40) | 39 % (149) | 3 % (10) |
| **WC** (n≈143) | 41 % (58) | 11 % (16) | 39 % (56) | 9 % (12) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 77.3 | 69.3 | 73.1 |
| C | 50.3 | 56.3 | 53.1 |
| W | 38.6 | 38.0 | 38.3 |
| WC | 8.6 | 46.8 | 14.6 |

### `st_r15_mbv3` — rand15, MobileNetV3-L ImageNet

Score 59.9 ± 0.3 · Se 40.6 ± 1.9 · Sp 79.1 ± 1.3 · 3 semillas · 4.21 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 79 % (1250) | 13 % (198) | 8 % (128) | 0 % (4) |
| **C** (n≈649) | 45 % (294) | 52 % (335) | 2 % (16) | 1 % (4) |
| **W** (n≈385) | 51 % (197) | 10 % (37) | 33 % (127) | 6 % (24) |
| **WC** (n≈143) | 36 % (51) | 15 % (22) | 37 % (53) | 12 % (17) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 79.1 | 69.7 | 74.1 |
| C | 51.6 | 56.6 | 54.0 |
| W | 32.9 | 39.1 | 35.7 |
| WC | 11.9 | 34.9 | 17.7 |

### `st_r15_eb0` — rand15, EfficientNet-B0 ImageNet

Score 62.1 ± 0.3 · Se 39.4 ± 0.8 · Sp 84.9 ± 1.4 · 3 semillas · 4.01 M parámetros

| real \ predicho | N | C | W | WC |
|---|---|---|---|---|
| **N** (n≈1579) | 85 % (1341) | 11 % (173) | 4 % (63) | 0 % (2) |
| **C** (n≈649) | 45 % (290) | 52 % (338) | 2 % (13) | 1 % (8) |
| **W** (n≈385) | 58 % (224) | 8 % (32) | 26 % (102) | 7 % (27) |
| **WC** (n≈143) | 40 % (57) | 14 % (20) | 30 % (42) | 17 % (24) |

| Clase | Recall | Precisión | F1 |
|---|---|---|---|
| N | 84.9 | 70.1 | 76.8 |
| C | 52.0 | 60.0 | 55.8 |
| W | 26.5 | 46.3 | 33.7 |
| WC | 16.6 | 38.4 | 23.1 |

## Cuantización (modelo `at_ens_rand15`, 3 semillas)

| Versión | Score | Se | Sp | N vs anormal | Predicciones iguales a fp32 | Tamaño (MB) |
|---|---|---|---|---|---|---|
| torch_fp32 | 61.52 ± 0.21 | 38.2 ± 0.1 | 84.9 ± 0.3 | 67.48 ± 0.54 | 100.0 ± 0.0 % | 17.02 |
| fp16_pesos | 61.53 ± 0.11 | 38.2 ± 0.1 | 84.8 ± 0.2 | 67.50 ± 0.60 | 99.8 ± 0.1 % | 8.55 |
| onnx_fp32 | 61.52 ± 0.21 | 38.2 ± 0.1 | 84.9 ± 0.3 | 67.48 ± 0.54 | 100.0 ± 0.0 % | 16.86 |
| onnx_int8 | 60.22 ± 0.44 | 34.6 ± 0.1 | 85.8 ± 1.0 | 65.50 ± 0.76 | 87.8 ± 1.0 % | 4.76 |

| Variante int8 | Score | Se | Sp | N vs anormal | Iguales a fp32 | Tamaño (MB) |
|---|---|---|---|---|---|---|
| minmax_base | 58.95 ± 0.91 | 32.5 ± 1.7 | 85.4 ± 1.6 | 63.91 ± 1.26 | 85.7 ± 1.7 % | 4.76 |
| percentile | 60.48 ± 0.51 | 37.1 ± 2.0 | 83.9 ± 3.1 | 66.11 ± 0.23 | 89.4 ± 0.9 % | 4.76 |
| entropy | 58.95 ± 0.91 | 32.5 ± 1.7 | 85.4 ± 1.6 | 63.91 ± 1.26 | 85.7 ± 1.7 % | 4.76 |
| minmax_sin_gemm | 58.96 ± 1.02 | 32.2 ± 2.0 | 85.7 ± 2.0 | 63.68 ± 1.50 | 86.0 ± 1.9 % | 12.87 |
| minmax_sin_gemm_fl | 60.65 ± 0.05 | 37.2 ± 1.5 | 84.1 ± 1.6 | 66.53 ± 0.63 | 92.0 ± 1.0 % | 13.31 |
| perc_sin_gemm_fl | 61.34 ± 0.27 | 39.2 ± 0.9 | 83.5 ± 1.4 | 67.55 ± 0.55 | 93.1 ± 0.8 % | 13.31 |

| Variante int8 | Score | Se | Sp | N vs anormal | Iguales a fp32 | Tamaño (MB) |
|---|---|---|---|---|---|---|
| minmax_fl | 60.67 ± 0.20 | 37.0 ± 1.3 | 84.4 ± 1.2 | 66.50 ± 0.64 | 91.8 ± 1.0 % | 5.20 |
| perc_fl | 61.52 ± 0.26 | 39.6 ± 1.0 | 83.4 ± 1.4 | 67.77 ± 0.60 | 93.0 ± 0.7 % | 5.20 |
| perc_f | 61.49 ± 0.25 | 40.0 ± 1.2 | 83.0 ± 1.7 | 67.70 ± 0.69 | 92.9 ± 0.8 % | 4.76 |

*La latencia no se incluye como cifra: se midió con la GPU entrenando en paralelo y la CPU compartida. Variantes: `minmax`/`percentile`/`entropy` = método de calibración; `_fl` = primera y última conv en fp32; `_f` = solo la primera.
**Ojo:** `entropy` da resultados idénticos a `minmax_base` (mismo score, mismo tamaño); lo más probable es que ONNX Runtime no aplicara esa calibración, así que no cuenta como variante válida. `minmax_sin_gemm*` dejan en fp32 las capas lineales (atención por canal y clasificador), por eso pesan 13 MB.*
