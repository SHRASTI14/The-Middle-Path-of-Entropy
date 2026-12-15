"""
Ablation analysis of the six models over the four inputs (00, 10, 01, 11).

lambda = 1 is the main setting; the other lambda values are for the sensitivity analysis.
Performance = TV between the inferred and the actual held-out distribution (lower is better).

Writes into results/ablation_analysis/:
  Best_Model_Comparison_KL_vs_NoKL_lambda1.xlsx  best input per project and model, With vs Without KL
  Top_Models_and_Step_Effects_lambda1.xlsx       all pipelines ranked; effects of normalisation and regression
  Best_Pipeline_lambda1_and_00_Comparison.xlsx   best complete pipeline per project; how 00 compares
  Best_Pipeline_All_Lambdas_Sensitivity.xlsx     best pipeline when lambda is also searched (sensitivity only)

Usage (from the repository root):  python analysis/ablation_analysis.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "ablation_analysis"
LAMBDAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 1000]
INDICES = ["00", "10", "01", "11"]
FOLDER = {"Yes": "With KL refinement", "No": "Without KL"}
COLS = ["Project", "Input", "Normalisation", "Regression", "Model", "KL", "Lambda", "TV", "JS_bits", "KL_bits", "RMSE"]


def name(kl, lam, index):
    n = (f"Complete_Six_Model_Experiment_Results_with_KL Refinement lambda{lam:g}.xlsx" if kl == "Yes"
         else f"Complete_Six_Model_Experiment_Results Lambda{lam:g}.xlsx")
    return f"{index}_{n}"


def load(lam_by_kl):
    rows, probs = [], []
    for kl, lams in lam_by_kl.items():
        for lam in lams:
            for i in INDICES:
                path = RES / FOLDER[kl] / name(kl, lam, i)
                r = pd.read_excel(path, "All_Six_Method_Results")
                r = r[r.Solver_Success.eq(True)].copy()
                r["KL"], r["Lambda"], r["Input"] = kl, lam, i
                r["Model"] = r.Model.str.split("-").str[0]
                rows.append(r)
                if lam == 1:
                    p = pd.read_excel(path, "All_Inferred_Probabilities")
                    p["KL"], p["Input"] = kl, i
                    p["Model"] = p.Model.str.split("-").str[0]
                    probs.append(p)
    A = pd.concat(rows, ignore_index=True).sort_values(["Project", "TV", "JS_bits"])
    return A, (pd.concat(probs, ignore_index=True) if probs else None)


def write(path, sheets):
    with pd.ExcelWriter(path, engine="xlsxwriter") as w:
        for k, v in sheets.items():
            v.to_excel(w, sheet_name=k, index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A, P = load({"Yes": [1], "No": [1]})

    # 1. Best input per project and model, With KL vs Without KL (medians over configurations)
    D = A.groupby(["KL", "Project", "Model", "Input"])[["TV", "JS_bits"]].median().reset_index()
    best = D.loc[D.groupby(["KL", "Project", "Model"]).TV.idxmin()]
    w = best.pivot_table(index=["Project", "Model"], columns="KL", values=["Input", "TV"], aggfunc="first")
    T = pd.DataFrame({"Best input (KL)": w[("Input", "Yes")], "TV (KL)": w[("TV", "Yes")],
                      "Best input (no KL)": w[("Input", "No")], "TV (no KL)": w[("TV", "No")]}).reset_index()
    T["TV diff (KL - noKL)"] = T["TV (KL)"] - T["TV (no KL)"]
    T["Better"] = np.select([T["TV diff (KL - noKL)"] < -1e-6, T["TV diff (KL - noKL)"] > 1e-6],
                            ["With KL", "Without KL"], "Tie")
    write(OUT / "Best_Model_Comparison_KL_vs_NoKL_lambda1.xlsx", {
        "Best_per_Project_Model": T,
        "Best_Model_per_Project": best.loc[best.groupby(["KL", "Project"]).TV.idxmin()],
        "All_Project_Medians": D})

    # 2. Top pipelines and the effects of normalisation and regression
    M = A.groupby(["Project", "KL", "Model", "Input"]).TV.median().unstack("Input")
    E = pd.DataFrame({"Norm_effect_no_reg (10-00)": M["10"] - M["00"],
                      "Norm_effect_with_reg (11-01)": M["11"] - M["01"],
                      "Reg_effect_no_norm (01-00)": M["01"] - M["00"],
                      "Reg_effect_with_norm (11-10)": M["11"] - M["10"]}).reset_index()
    Pm = P.groupby(["Project", "KL", "Model", "Input", "State"]).Predicted_Probability.median().unstack("Input")

    def shift(a, b):
        return 0.5 * (Pm[a] - Pm[b]).abs().groupby(level=[0, 1, 2]).sum()
    S = pd.DataFrame({"TV(00,10) normalisation only": shift("00", "10"),
                      "TV(00,01) regression only": shift("00", "01"),
                      "TV(00,11) both": shift("00", "11")}).reset_index()
    top5 = A.groupby("Project").head(5)[COLS]
    write(OUT / "Top_Models_and_Step_Effects_lambda1.xlsx", {
        "Top5_per_Project": top5, "All_Pipelines_Ranked": A[COLS],
        "Step_Effects_on_TV": E, "Distribution_Shift_vs_00": S})

    # 3. Best complete pipeline per project at lambda = 1, and condition 00
    bestp = A.groupby("Project").head(1)[COLS]
    tie = A.merge(bestp[["Project", "TV"]], on="Project", suffixes=("", "_best"))
    tie = tie[(tie.TV - tie.TV_best).abs() < 1e-6][COLS]
    b00 = A[A.Input == "00"].groupby("Project").head(1)
    cmp_ = bestp[["Project", "TV"]].merge(b00[["Project", "Model", "KL", "TV"]], on="Project", suffixes=("_best", "_best_00"))
    win = M.idxmin(axis=1).value_counts().rename_axis("Input").reset_index(name="Cases_with_lowest_median_TV")
    write(OUT / "Best_Pipeline_lambda1_and_00_Comparison.xlsx", {
        "Best_Pipeline_lambda1": bestp, "Tied_Best": tie, "Best_vs_Best_00": cmp_,
        "Lowest_Median_Input_Counts": win, "Median_TV_by_Input": M.reset_index()})

    # 4. Sensitivity only: best pipeline when lambda is also searched
    #    (Without KL, lambda has no effect, so lambda = 1 represents every value)
    S_all, _ = load({"Yes": LAMBDAS, "No": [1]})
    write(OUT / "Best_Pipeline_All_Lambdas_Sensitivity.xlsx", {
        "Best_Pipeline": S_all.groupby("Project").head(1)[COLS],
        "Top20_per_Project": S_all.groupby("Project").head(20)[COLS]})

    print("Best complete pipeline per project (lambda = 1):")
    print(bestp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
