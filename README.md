# The Middle Path of Entropy — experiment code and results

This repository holds the full experiment for the paper *The Middle Path of Entropy*.
It infers the distribution of four code smells (CC, CDSP, GC, SC) in five Java projects:
ArgoUML, Ant, Eclipse, HSQLDB and Xerces-J.

Six inference models are compared: Jaynes and the Middle Path models M1–M5.
Each model is run with KL refinement (With KL) and without it (Without KL).
λ = 1 is the main setting. The other λ values (0.001 to 1000) are for the sensitivity analysis.

## Pipeline and ablation study

The full pipeline is: normalisation → regression → inference model → KL refinement.
The ablation study changes only the input that the six models receive:

| Index | Normalisation | Regression | Input to the six models |
|---|---|---|---|
| 00 | No | No | Raw constraints of the last training release |
| 10 | Yes (10 techniques) | No | Normalised constraints of the last training release |
| 01 | No | Yes (15 regressors) | Regression forecast of the held-out release from raw constraints |
| 11 | Yes | Yes | Regression forecast after normalisation: 10 × 15 = 150 configurations (the original experiment) |

The models, their formulas and the evaluation metrics are the same in all four.
In each project, the last release is held out for evaluation.
Every normaliser and regressor is fitted on the training releases only.

## Folder layout

```
input/                  10 input workbooks: smell counts and release-wise metrics per project
notebooks/
  COMPLETE_FIVE_PROJECT_SIX_METHOD_EXPERIMENT_(WITH_KL_REFINEMENT).ipynb
  COMPLETE_FIVE_PROJECT_SIX_METHOD_EXPERIMENT_(NO_KL_REFINEMENT).ipynb
  Statistical_Tests.ipynb
original_results/       results of the original experiment (combination 11), unchanged
  With KL refinement/   one workbook per λ
  Without KL/           one workbook per λ
results/
  With KL refinement/   00_, 10_, 01_ and 11_ workbooks for each of the 11 λ values (44 files)
  Without KL/           the same for Without KL (44 files)
  Normalised_Constraints_All_Projects.xlsx    step 1: constraints after each of the 10 normalisations
  Raw_Regression_Next_Release_Forecasts.xlsx  step 2: next-release forecasts of the 15 regressors on raw data
  Ablation_Summary_With_KL_refinement.xlsx    medians per project, model, index and λ
  Ablation_Summary_Without_KL.xlsx
  ablation_analysis/    best models and pipelines, effects of normalisation and regression
  checks/               verification of every result
  KL_Solver_Reproducibility.xlsx              the With-KL solver on two machines
  statistical_tests_original_11/              statistical tests of the original experiment
analysis/
  verify_results.py     checks the results
  ablation_analysis.py  builds the tables in results/ablation_analysis/
```

Each result workbook has the sheets of the original experiment, including
`All_Six_Method_Results`, `All_Inferred_Probabilities`, `Project_Median_Summary` and `Equal_Project_Weight_Summary`.
00 and 10 add `Inference_Input_Constraints`, and 10 also adds `Normalised_Constraints`.
01 adds `Constraint_Forecasts_15` and the regression error sheets. 00 and 10 contain no predicted constraints.
The `11_` files are exact copies of the files in `original_results/`.

## How to reproduce

```bash
pip install -r requirements.txt
# Run both experiment notebooks from notebooks/ (about one minute each). They write results/.
python analysis/verify_results.py     # every check must pass
python analysis/ablation_analysis.py  # builds results/ablation_analysis/
```

Each notebook pins the library versions of the original run in its first cell and prints them.
The original 150-configuration experiment (11) runs again only if `RUN_ORIGINAL_11 = True` is set in the Main cell.

To run `Statistical_Tests.ipynb` on one index, set `DATA_DIR` to `results` and read only that index's files,
for example `glob.glob(os.path.join(DIR_NOKL, "00_*.xlsx"))`.
The statistical tests in `results/statistical_tests_original_11/` cover the original experiment (11) only.

## Notes on the results

1. **Without KL, λ and the prior have no effect.** The No-KL objective uses neither. So results are the same
   at every λ, and M1 equals M4.
2. **With KL, high λ is numerically sensitive.** At λ ≥ 5, differences as small as round-off can change
   some results. `KL_Solver_Reproducibility.xlsx` shows this for the original results solved on two machines.
   PCA/ZCA whitening in 10 is the most sensitive case.
3. **CYCLO and WMC are identical columns** in every project.
4. **KL divergence and cross-entropy in bits** become very large when a model gives a near-zero probability to an
   observed smell. TV, JS, RMSE and MAE are stable.
5. **The 01 forecasts may differ slightly from 11.** 01 re-runs the 15 regressors on raw data, which are also
   11's configurations 1–15. A few forecasts differ from the original ones by up to 1.1%, from numerical
   differences between machines.
6. **Best pipelines are optimistic.** They are chosen on one held-out release per project, so they show the
   best observed performance, not expected performance.
