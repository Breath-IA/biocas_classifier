# Gate 2 · e12 — e09 CRNN with SPRSound and ICBHI (W vs FC)

CRNN of e09 (515,617 parameters, fixed parameters), preset `standard`, seeds [0, 1, 2], up to 40 epochs. Splits by patient. ICBHI labels: wheeze-only cycle → W, crackle-only cycle → FC (fine/coarse not distinguished).

| split | events | W | FC | FC share |
|---|---|---|---|---|
| SPRSound train | 2265 | 956 | 1309 | 58% |
| SPRSound validation | 580 | 244 | 336 | 58% |
| SPRSound test 2025 | 2190 | 305 | 1885 | 86% |
| ICBHI train | 1870 | 538 | 1332 | 71% |
| ICBHI validation | 545 | 195 | 350 | 64% |
| ICBHI test | 335 | 153 | 182 | 54% |

## Test results (seed ensemble, validation threshold; 95 % patient-clustered intervals)

| train on | test on | AUC (95 % CI) | accuracy (CI) | balanced acc. (CI) | recall W | recall FC | F1 W | F1 FC | macro-F1 |
|---|---|---|---|---|---|---|---|---|---|
| spr | SPRSound 2025 | 0.861 (0.808-0.912) | 0.811 (0.770-0.840) | 0.787 (0.735-0.839) | 0.754 | 0.820 | 0.526 | 0.882 | 0.704 |
| spr | ICBHI test | 0.679 (0.451-0.766) | 0.585 (0.453-0.660) | 0.592 (0.437-0.650) | 0.673 | 0.511 | 0.597 | 0.572 | 0.585 |
| spr+icbhi | SPRSound 2025 | 0.856 (0.805-0.912) | 0.840 (0.801-0.866) | 0.790 (0.746-0.842) | 0.721 | 0.859 | 0.557 | 0.903 | 0.730 |
| spr+icbhi | ICBHI test | 0.789 (0.616-0.889) | 0.764 (0.613-0.869) | 0.754 (0.619-0.839) | 0.641 | 0.868 | 0.713 | 0.800 | 0.756 |
| icbhi | SPRSound 2025 | 0.707 (0.596-0.781) | 0.156 (0.094-0.244) | 0.489 (0.461-0.504) | 0.951 | 0.028 | 0.239 | 0.053 | 0.146 |
| icbhi | ICBHI test | 0.783 (0.590-0.883) | 0.719 (0.584-0.804) | 0.718 (0.579-0.805) | 0.699 | 0.736 | 0.695 | 0.740 | 0.718 |

## Reading (generated from the numbers above)

- **Adding ICBHI to SPRSound training** changes the AUC on SPRSound 2025 by -0.005 (0.861 → 0.856) and the balanced accuracy by +0.004. Compare it with the seed spread (0.851±0.017 for `spr`) and the interval width before calling it an improvement.
- **Adding SPRSound to ICBHI training** changes the AUC on the ICBHI test patients by +0.006 (0.783 → 0.789).
- **Cross-dataset transfer:** trained on SPRSound only, AUC on ICBHI is 0.679; trained on ICBHI only, AUC on SPRSound 2025 is 0.707. Against the in-dataset values (0.861 and 0.783) this is the size of the domain shift (device, age of the patients, annotation protocol).
- **Caveats:** the ICBHI test set is small and has few patients (wide intervals); ICBHI crackles are not all fine crackles; SPRSound 2025 and ICBHI have very different FC prevalence, so accuracy is not comparable between them (use AUC and balanced accuracy); a gain on the pooled data can come from the extra sample size and not from a better match to the 2025 domain. Per-device leakage in ICBHI is avoided only by the patient split (the device is a property of the recording, not of the patient list).
