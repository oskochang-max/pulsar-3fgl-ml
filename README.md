# Fermi-LAT 3FGL Pulsar Classification & First-Order Optimizer Benchmark
![CI](https://github.com/oskochang-max/pulsar-3fgl-ml/actions/workflows/ci.yml/badge.svg)

A zero-leakage, from-scratch machine learning pipeline built to classify **Pulsar** vs. **Non-Pulsar** gamma-ray sources in the **Fermi-LAT 3FGL** catalog (`n = 1,904`, ~8.7% positive class). Beyond classification metrics, this repository provides a **same-objective, wall-clock benchmark** of custom NumPy first-order optimizers (`Batch GD`, `SGD`, `Mini-batch SGD`, `Momentum`, `Adam`, and `AdamW`) validated against an exact `L-BFGS-B` convex reference and automated finite-difference gradient checks.

---

## Key Engineering & Research Highlights

- **Verified From-Scratch Optimization**: Implemented numerically stable L2-regularized logistic regression (`logaddexp` BCE, unregularized bias) and custom first-order optimizers verified via central finite-difference **gradcheck** (`rel_err = 1.91e-10`).
- **Apples-to-Apples Optimizer Benchmarking**: Replaced misleading iteration-count comparisons with **equivalent epochs (`samples_seen / n_train`)** and **wall-clock time (`ms`) to a fixed target loss (`J* + 1e-3`)**, aggregated over 5 random seeds (`mean ± SE`).
- **Root-Cause Attribution (`AdamW` vs. `L-BFGS-B`)**: Diagnosed why `AdamW (wd=1e-2)` outperformed `L-BFGS-B (l2=1e-2)` on CV Log-Loss (`0.0519` vs. `0.0689`, **−24.7%**). An L2 sweep proved the gain stemmed from **~10× weaker effective regularization** rather than optimizer superiority, closely matched by convex `L-BFGS-B (l2=1e-3)` (`PR-AUC 0.9620`, `Log-Loss 0.0500`, `Brier 0.0128`).
- **Zero-Leakage Fold-Level Pipeline**: All preprocessing steps—zero-variance removal, median-normalized `log1p(x / median)` skew compression, greedy correlation pruning (`|r| > 0.9`), and `ddof=1` standardization—are strictly fit inside each CV training fold.
- **Cost-Sensitive Decisioning**: Replaced the naive `0.50` probability threshold with out-of-fold (OOF) optimization under an asymmetric cost matrix (`C_FN = 5`, `C_FP = 1`), matching the theoretical Bayes threshold (`1/6 = 0.167`).

---

## Dataset & Preprocessing Summary

- **Dataset**: Fermi-LAT 3FGL (`train_agnpsr_3fgl.csv`: `1,333 × 35`, `116` Pulsars / `8.70%`; `test_agnpsr_3fgl.csv`: `571 × 35`, `50` Pulsars / `8.76%`). Private CSV files are excluded from version control via `.gitignore`.
- **Preprocessing (`Log+Std`)**:
  - Dropped `15` collinear features (`|r| > 0.9`).
  - Applied `log1p(x / median)` to `18` strongly right-skewed non-negative flux/SED features (resolving `1e-10` scale underflow where raw `log1p(x)` behaves linearly).
  - Final feature dimensionality: `d = 21` (augmented condition number $\kappa = 19.0$, compared to `d = 20`, $\kappa = 10.6$ for `Raw+Std`).

---

## Results

### 1. Real-Data Optimizer Benchmark (Same Objective, `Log+Std`, `l2 = 1e-2`)
*Target: $J^* + 10^{-3} = 0.091066$ ($J^* = 0.090066$, Lipschitz constant $L = 1.502$, safe Batch GD step $1/L = 0.666$).*

| Method | Hit (5 seeds) | Epochs → Target | Time (ms) → Target | Final Gap ($J - J^*$) | $\|\theta - \theta^*\|_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MB-Momentum (bs=64)** | `5/5` | `5.00 ± 0.00` | **`2.43 ± 0.05`** | `5.08e-06` | `1.13e-02` |
| **MB-Adam (lr=0.05, d=0.1)** | `5/5` | `20.80 ± 0.20` | `12.71 ± 0.52` | `2.75e-05` | `2.75e-02` |
| **Batch GD (1/L)** | `5/5` | `172.00 ± 0.00` | `16.73 ± 0.35` | **`4.84e-11`** | **`9.73e-05`** |
| **SGD (bs=1)** | `5/5` | `6.00 ± 0.00` | `123.14 ± 2.98` | `5.04e-05` | `9.55e-02` |
| Mini-batch SGD (bs=64) | `0/5` | N/A | N/A | `3.82e-03` | `7.57e-01` |
| MB-Adam (lr=0.05, d=0.5) | `0/5` | N/A | N/A | `1.84e-03` | `5.46e-01` |

> **Key Takeaway**: Data passes invert wall-clock speed—`SGD (bs=1)` needed **28.7× fewer epochs** than `Batch GD` (`6` vs. `172`), yet ran **7.4× slower** (`123.1 ms` vs. `16.7 ms`) due to Python loop overhead. On real 3FGL data, `MB-Adam` (`5/5` hit) outperformed `Mini-batch SGD` (`0/5` hit) by **~139× lower final loss gap**, while `MB-Momentum` was the fastest overall (**6.9× faster** than `Batch GD`, **50.7× faster** than `SGD`).

---

### 2. Stratified 5-Fold CV Ablation (Train Only, `mean ± SE`)

| Model | PR-AUC | ROC-AUC | Log-Loss | Brier |
| :--- | :---: | :---: | :---: | :---: |
| `LogReg (Raw+Std, l2=1e-2)` | `0.9497 ± 0.0162` | `0.9869 ± 0.0061` | `0.0729 ± 0.0053` | `0.0181 ± 0.0017` |
| `LogReg (Log+Std, l2=1e-2)` | `0.9557 ± 0.0142` | `0.9884 ± 0.0058` | `0.0689 ± 0.0050` | `0.0169 ± 0.0016` |
| `LogReg (Log+Std, l2=1e-1)` | `0.9164 ± 0.0202` | `0.9784 ± 0.0073` | `0.1292 ± 0.0051` | `0.0328 ± 0.0018` |
| `LogReg (Log+Std, Adam)` | `0.9554 ± 0.0141` | `0.9885 ± 0.0058` | `0.0701 ± 0.0048` | `0.0168 ± 0.0016` |
| **`LogReg (Log+Std, AdamW)`** | **`0.9627 ± 0.0107`** | `0.9916 ± 0.0040` | `0.0519 ± 0.0056` | `0.0128 ± 0.0016` |
| **`LogReg (Log+Std, l2=1e-3)`** | **`0.9620 ± 0.0129`** | `0.9912 ± 0.0044` | **`0.0500 ± 0.0074`** | **`0.0128 ± 0.0019`** |
| `LogReg (Log+Std, l2=1e-4)` | `0.9602 ± 0.0124` | `0.9919 ± 0.0035` | `0.0495 ± 0.0105` | `0.0124 ± 0.0024` |
| `HistGBT (NZV only)` | `0.9301 ± 0.0203` | `0.9858 ± 0.0051` | `0.0717 ± 0.0100` | `0.0173 ± 0.0016` |

> **Engineering Decision**: For deterministic production deployment on `n = 1,333` tabular data, **`L-BFGS-B (l2=1e-3)` is preferred over `AdamW (wd=1e-2)`** (`PR-AUC 0.9620` vs. `0.9627`, `Log-Loss 0.0500` vs. `0.0519`, zero learning-rate tuning cost). Reducing `l2` further to `1e-4` leaves Log-Loss essentially flat while inflating cross-fold SE by **+41.9%**.

---

### 3. OOF Threshold Optimization (`C_FN = 5`, `C_FP = 1`)

| Policy | Threshold | Completeness (Recall) | Contamination (1 − Precision) | F1 | Cost | TP / FP / FN / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default `0.50` | `0.500` | `0.828` | `0.010` | `0.901` | `101` | `96 / 1 / 20 / 1216` |
| **OOF Best F1** | **`0.385`** | **`0.888`** | **`0.055`** | **`0.916`** | `71` | `103 / 6 / 13 / 1211` |
| OOF Best Cost | `0.175` | `0.957` | `0.190` | `0.877` | **`51`** | `111 / 26 / 5 / 1191` |
| Theoretical Bayes (`1/6`) | `0.167` | `0.957` | `0.196` | `0.874` | `52` | `111 / 27 / 5 / 1190` |

---

### 4. Single-Shot Held-Out Test Set (`n = 571`, `50` Pulsars)

| Model | PR-AUC | ROC-AUC | Log-Loss | Brier | F1 @ 0.50 | F1 @ OOF Thr | Recall / Cont @ OOF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogReg (Log+Std, AdamW)` | `0.9511` | `0.9868` | `0.0606` | `0.0160` | `0.851` | **`0.875`** | `0.840 / 0.087` (`t = 0.39`) |
| `HistGBT (NZV only)` | `0.9521` | `0.9934` | `0.0559` | `0.0169` | `0.833` | `0.865` | `0.900 / 0.167` (`t = 0.23`) |

> *Note on Test-Set Parity*: While linear models led CV by `+0.0326` PR-AUC, `HistGBT` matched on the single held-out test split (`+0.0010`). Both shifts fall within `±0.48 SD` of their respective CV fold distributions—expected sampling variance with only `50` positive test examples, plus extra training-sample density (`1,066 → 1,333` rows) benefiting `min_samples_leaf=20` tree splits.

---

## Diagnostic Plots

- **Real 3FGL Comprehensive Report (2×2)**: log-log wall-clock convergence, OOF PR curves, uniform-bin reliability diagram, and threshold trade-off curves.

![Real 3FGL Evaluation Report](results/real_pulsar_report_adam.png)

- **Synthetic Optimizer Benchmark**: linear convergence of `Batch GD` vs. `Adam` noise floor and under-stepping under aggressive decay.

![Synthetic Optimizer Benchmark](results/optimizer_benchmark_adam_tuned.png)

- **L-BFGS-B Convergence & Gradient Verification**: synthetic reference convergence, learned weights, and class probability separation under class imbalance.

![L-BFGS-B Convergence & Gradient Check](results/objective_report.png)

---

## Verification & Unit Tests

Run the self-contained test suite (no private CSV files required; also configured in GitHub Actions CI):

```bash
python -m pytest -v
```

- **Analytical gradient verification (`gradcheck`)**: Central finite-difference check (`float64`, `eps=1e-6`) passed for `l2` in `{0.0, 0.01, 0.1}`; standalone `src/ML_objective.py` run achieved **`rel_err = 1.91e-10`** (threshold `< 1e-7`).
- **Regularization & optimizer sanity checks**: Confirmed unregularized bias term, `Batch GD` convergence to the `L-BFGS-B` reference solution, and `Adam` convergence toward `J*`.
- **Leakage guard**: Confirmed `fit_transform_fold` output on training folds is invariant to extreme validation-set perturbations.
- **Test suite coverage**: 7 unit tests (`tests/test_gradcheck.py`); run `python -m pytest -v` locally to verify in your environment.

---

## Repository Structure & Quickstart

```text
pulsar-3fgl-ml/
├── .github/workflows/ci.yml                 # Automated pytest CI (Python 3.12)
├── .gitignore
├── pyproject.toml                           # pytest config (pythonpath = ["src"])
├── requirements.txt
├── README.md
├── src/
│   ├── ML1.py                               # Synthetic imbalanced smoke-test generator
│   ├── ML_objective.py                      # L2LogisticObjective, sigmoid, L-BFGS-B, gradcheck
│   ├── ML_optimizer.py                      # Batch GD, SGD, Mini-batch SGD, Momentum, Adam, AdamW
│   └── ML_pulsar_final.py                   # CLI 3FGL pipeline: 5-fold CV, ablation & 2x2 plots
├── tests/
│   └── test_gradcheck.py                    # 7 self-contained pytest unit tests
├── results/
│   ├── objective_report.png
│   ├── optimizer_benchmark_adam_tuned.png
│   └── real_pulsar_report_adam.png
└── data/                                    # Local only (excluded by .gitignore)
    ├── train_agnpsr_3fgl.csv
    └── test_agnpsr_3fgl.csv
```

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated unit tests (no CSV required)
python -m pytest -v

# 3. Run synthetic smoke tests & generate figures
python src/ML_objective.py --no-show
python src/ML_optimizer.py --no-show

# 4. Run full real 3FGL pipeline (supply your local CSV paths)
python src/ML_pulsar_final.py --train data/train_agnpsr_3fgl.csv --test data/test_agnpsr_3fgl.csv --no-show
```

---

## Limitations & Planned Improvements

- **Private Dataset Distribution**: Raw Fermi-LAT 3FGL CSV splits are kept local and not redistributed in this repository; `src/ML_pulsar_final.py` accepts `--train` / `--test` CLI paths and exits with a clear message if missing.
- **Small Positive Sample**: With only `116` training and `50` test Pulsars, uniform-bin calibration diagrams show high variance in mid-probability bins (`0.4–0.9`).
- **Optional Extension**: Add a vectorized 2-layer NumPy MLP with backpropagation `gradcheck` to bridge linear models and `HistGBT`.
