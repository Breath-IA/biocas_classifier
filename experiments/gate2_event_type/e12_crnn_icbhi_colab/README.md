# gate 2 · e12 — e09 CRNN trained with SPRSound and ICBHI (W vs FC)

`gate2_crnn_icbhi_colab.ipynb`: the tuned CRNN of e09 (515 617 parameters, parameters fixed from `../e09_crnn_optuna_colab/best_params.json`, no new search), same recipe and seeds, three training sets:
`spr` (SPRSound 2022–24, = e09), `spr+icbhi`, `icbhi`. Each is tested on **SPRSound 2025** and on **ICBHI test patients**.

- **Labels:** SPRSound W / FC events as in e09. ICBHI cycles: wheeze-only → W, crackle-only → FC (ICBHI does not separate fine from coarse crackles: assumption), both/none → discarded.
- **Splits, by patient:** SPRSound train 2022–24 (20 % of the patients = validation) / test 2025; ICBHI 20 % of the patients = test, then 20 % of the rest = validation. Validation = early stopping + threshold; the test sets choose nothing. A patient-leakage assertion is in the notebook.
- **Output:** accuracy and loss per epoch (train/validation, per seed, plus validation accuracy per source), `results_test.csv` (AUC, accuracy, balanced accuracy, recall/precision/F1 of W and FC at threshold 0.5 and at the validation threshold, patient-clustered 95 % CIs), confusion matrices, bar chart, `report.md`, zip.
- **ICBHI data** is not in the SPRSound repo: the notebook tries the official URLs; otherwise download `ICBHI_final_database.zip` (https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge), put it in `/content` or Drive and set `ICBHI_ZIP`.
- **Run:** `PRESET = "smoke"` first (CPU is fine), then `"standard"` (3 seeds, ≤ 40 epochs; GPU recommended).

Status: tested end to end on CPU with synthetic data; the ICBHI file parser was checked with synthetic wav/txt files. Not run on the real data: there are no results yet.
