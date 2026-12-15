"""
Verify the ablation results (00, 10, 01, 11) in results/.

Writes results/checks/Ablation_Checks.xlsx and exits with an error if any check fails.
Usage (from the repository root):  python analysis/verify_results.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, ORIG = ROOT / "results", ROOT / "original_results"
LAMBDAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 5, 10, 50, 100, 1000]
METRICS = ["KL_bits", "JS_bits", "CrossEntropy_bits", "TV", "RMSE", "MAE"]
CONS = ["CYCLO", "ELOC", "LCOM", "NMNOPARAM", "NOA", "NOPA", "WMC"]
FOLDER = {"KL": "With KL refinement", "NoKL": "Without KL"}
EXPECTED_ROWS = {"00": 30, "10": 300, "01": 450, "11": 4500}   # 5 projects x inputs x 6 models


def name(variant, lam, index=None):
    n = (f"Complete_Six_Model_Experiment_Results_with_KL Refinement lambda{lam:g}.xlsx" if variant == "KL"
         else f"Complete_Six_Model_Experiment_Results Lambda{lam:g}.xlsx")
    return n if index is None else f"{index}_{n}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    rows = []

    def add(variant, lam, index, check, observed, ok):
        rows.append(dict(Variant=FOLDER.get(variant, variant), Lambda=lam, Index=index, Check=check,
                         Observed=str(observed), Passed=bool(ok)))

    no_kl = {}
    for v in FOLDER:
        for lam in LAMBDAS:
            R = {}
            for i in EXPECTED_ROWS:
                path = RES / FOLDER[v] / name(v, lam, i)
                r = pd.read_excel(path, "All_Six_Method_Results")
                p = pd.read_excel(path, "All_Inferred_Probabilities")
                R[i] = r
                add(v, lam, i, "Rows (5 projects x inputs x 6 models)", len(r), len(r) == EXPECTED_ROWS[i])
                s = p.groupby(["Project", "Configuration", "Model"]).Predicted_Probability.sum()
                add(v, lam, i, "Probabilities sum to 1 and are non-negative", float((s - 1).abs().max()),
                    (s - 1).abs().max() < 1e-9 and (p.Predicted_Probability >= 0).all())
                if i in ("00", "10"):
                    add(v, lam, i, "No regression used", sorted(r.Regression.unique()), set(r.Regression) == {"No Regression"})
                if v == "NoKL" and i != "11":
                    no_kl.setdefault(i, []).append(r[METRICS].to_numpy())
            add(v, lam, "11", "Byte-identical to the original results workbook", "",
                sha(RES / FOLDER[v] / name(v, lam, "11")) == sha(ORIG / FOLDER[v] / name(v, lam)))
            a = R["00"].set_index(["Project", "Model"]).sort_index()[METRICS]
            b = R["10"][R["10"].Normalisation == "No Normalisation"].set_index(["Project", "Model"]).sort_index()[METRICS]
            d = float(np.nanmax(np.abs(a.to_numpy() - b.to_numpy())))
            add(v, lam, "10", "10 with 'No Normalisation' equals 00", d, d == 0)
            r01 = R["01"].set_index(["Project", "Configuration", "Model"]).sort_index()
            r11 = R["11"][R["11"].Configuration <= 15].set_index(["Project", "Configuration", "Model"]).sort_index().loc[r01.index]
            add(v, lam, "01", "Solver-success pattern equals 11 configurations 1-15", "",
                (r01.Solver_Success.astype(bool) == r11.Solver_Success.astype(bool)).all())
    for i, arrs in no_kl.items():
        spread = max(float(np.nanmax(np.abs(x - arrs[0]))) for x in arrs)
        add("NoKL", "all", i, "Without KL: identical results at every lambda", spread, spread == 0)

    p = RES / FOLDER["KL"] / name("KL", 1, "00")
    inp = pd.read_excel(p, "Inference_Input_Constraints")
    rel = pd.read_excel(p, "Release_Constraints")
    meta = pd.read_excel(p, "Experiment_Metadata")
    err = 0.0
    for _, m in meta.iterrows():
        rr = rel[rel.Project == m.Project].reset_index(drop=True)
        k = rr.index[rr.RELEASE.astype(str) == str(m.Heldout_Release)][0]
        err = max(err, float(np.abs(inp[inp.Project == m.Project][CONS].to_numpy() - rr.loc[k - 1, CONS].to_numpy(float)).max()))
    add("All", "all", "00", "Input = constraints of the last training release (max abs diff)", err, err == 0)
    nc = pd.read_excel(RES / "Normalised_Constraints_All_Projects.xlsx", "Normalised_Constraints")
    counts = nc.groupby(["Project", "Normalisation"]).size()
    n_train = rel.groupby("Project").size() - 1
    add("All", "all", "10", "Normalisers fitted on training releases only", dict(n_train),
        all(counts[(pr, nm)] == n_train[pr] for pr, nm in counts.index))
    z = nc[nc.Normalisation == "Standardisation (Z-score)"].groupby("Project")[CONS].mean().abs().max().max()
    add("All", "all", "10", "Z-score training means are 0 (max |mean|)", float(z), z < 1e-9)
    rr = pd.read_excel(RES / "Raw_Regression_Next_Release_Forecasts.xlsx", "Constraint_Forecasts_15")
    add("All", "all", "01", "Raw regression: 15 regressors x 5 projects, no normalisation", len(rr),
        len(rr) == 75 and set(rr.Normalisation) == {"No Normalisation"})

    checks = pd.DataFrame(rows)
    (RES / "checks").mkdir(exist_ok=True)
    with pd.ExcelWriter(RES / "checks" / "Ablation_Checks.xlsx", engine="xlsxwriter") as w:
        checks.groupby(["Index", "Check"]).Passed.agg(Passed="sum", Settings="count").reset_index().to_excel(
            w, sheet_name="Overview", index=False)
        checks.to_excel(w, sheet_name="All_Checks", index=False)
    print(f"{int(checks.Passed.sum())} / {len(checks)} checks passed")
    if not checks.Passed.all():
        print(checks[~checks.Passed].to_string())
        sys.exit(1)


if __name__ == "__main__":
    main()
