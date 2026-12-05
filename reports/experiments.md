# Experiment log

CV = StratifiedGroupKFold on `assortment_wave_id`, seed 42, scored with `baseline/evaluate.py` on OOF predictions.

| date | author | branch | model | CV Macro-F1 | Bal. Acc | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | DecisionTree depth 20 (reference baseline) | 0.4338 | – | same 5 grouped folds |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM balanced, 400 trees, lr 0.1, date intervals + missing flags | 0.5613 | 0.5895 | `run_pipeline.py --preset full`, 314 s; weighted-F1 0.8428 |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM, no class weight | 0.1066 | – | suspect: likely divergence at lr 0.1, needs investigation |
| 2026-12-05 | julian-schn | dep/backend-api-scaffold | LightGBM balanced, no date intervals | 0.1276 | – | suspect: same as above |
