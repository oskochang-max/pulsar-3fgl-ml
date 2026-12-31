# src/ML_pulsar_final.py
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from ML_objective import L2LogisticObjective, sigmoid
from ML_optimizer import run_optimizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "train_agnpsr_3fgl.csv"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "test_agnpsr_3fgl.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results"
TARGET_COL = "pulsarness"
POS_LABEL = "Pulsar"
NEG_LABEL = "Non-Pulsar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fermi-LAT 3FGL Pulsar Classification & First-Order Optimizer Benchmark"
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH, help="Training CSV path")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH, help="Held-out test CSV path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for figures")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening GUI window")
    return parser.parse_args()


def load_raw_dataset(
    train_path: str | Path, test_path: str | Path
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, list[str]]:
    for name, p in [("train", Path(train_path)), ("test", Path(test_path))]:
        if not p.exists():
            raise FileNotFoundError(
                f"找不到 {name} CSV: {p}\n"
                "私有 3FGL 数据未随仓库上传，请用 --train / --test 传入本地路径，"
                "或先运行 python -m pytest -v / python src/ML_objective.py（纯合成数据）。"
            )

    tr_df = pd.read_csv(train_path)
    te_df = pd.read_csv(test_path)

    for name, df in [("train", tr_df), ("test", te_df)]:
        if TARGET_COL not in df.columns:
            raise ValueError(f"{name} 缺少目标列 '{TARGET_COL}'")
        if df[TARGET_COL].isna().any():
            raise ValueError(f"{name} 的目标列存在缺失值")
        uniq = set(df[TARGET_COL].unique())
        if not uniq.issubset({POS_LABEL, NEG_LABEL}):
            raise ValueError(f"{name} 目标列含非预期取值: {uniq}")

    y_tr = (tr_df[TARGET_COL] == POS_LABEL).astype(np.int64).to_numpy()
    y_te = (te_df[TARGET_COL] == POS_LABEL).astype(np.int64).to_numpy()

    tr_feat_cols = [c for c in tr_df.columns if c != TARGET_COL]
    te_feat_cols = [c for c in te_df.columns if c != TARGET_COL]
    if tr_feat_cols != te_feat_cols:
        missing = sorted(set(tr_feat_cols) - set(te_feat_cols))
        extra = sorted(set(te_feat_cols) - set(tr_feat_cols))
        raise ValueError(f"训练/测试特征列不一致 | 缺: {missing} | 多: {extra}")

    num_cols = tr_df[tr_feat_cols].select_dtypes(include=[np.number]).columns.tolist()
    non_num = sorted(set(tr_feat_cols) - set(num_cols))
    if non_num:
        print(f"[提示] 已自动排除非数值列: {non_num}")

    for name, df in [("train", tr_df), ("test", te_df)]:
        if df[num_cols].isna().any().any():
            raise ValueError(f"{name} 数值特征中存在 NaN，请先在折内补齐")
        if not np.isfinite(df[num_cols].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"{name} 数值特征中存在 Inf")

    return tr_df[num_cols].copy(), y_tr, te_df[num_cols].copy(), y_te, num_cols


def find_correlation_legacy(corr_df: pd.DataFrame, cutoff: float = 0.9) -> list[str]:
    corr_abs = np.nan_to_num(corr_df.abs().to_numpy(copy=True), nan=0.0)
    mean_abs = corr_abs.mean(axis=0)
    n = corr_abs.shape[0]
    to_drop: set[int] = set()
    for i in range(n):
        for j in range(i + 1, n):
            if corr_abs[i, j] > cutoff:
                if mean_abs[i] > mean_abs[j]:
                    to_drop.add(i)
                else:
                    to_drop.add(j)
    return [corr_df.columns[idx] for idx in sorted(to_drop)]


def find_correlation_greedy(corr_df: pd.DataFrame, cutoff: float = 0.9) -> list[str]:
    """改进版：跳过已标记剔除的列，避免因已删列而连带多删。"""
    corr_abs = np.nan_to_num(corr_df.abs().to_numpy(copy=True), nan=0.0)
    np.fill_diagonal(corr_abs, 0.0)
    n = corr_abs.shape[0]
    mean_abs = corr_abs.sum(axis=0) / max(n - 1, 1)
    to_drop: set[int] = set()
    for i in range(n):
        if i in to_drop:
            continue
        for j in range(i + 1, n):
            if j in to_drop:
                continue
            if corr_abs[i, j] > cutoff:
                if mean_abs[i] > mean_abs[j]:
                    to_drop.add(i)
                    break
                else:
                    to_drop.add(j)
    return [corr_df.columns[idx] for idx in sorted(to_drop)]


def fit_transform_fold(
    X_tr_df: pd.DataFrame,
    X_other_dfs: list[pd.DataFrame],
    use_log_scale: bool = False,
    corr_cutoff: float | None = 0.9,
    skew_thr: float = 1.5,
    standardize: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], dict]:
    # 1. 仅按训练集剔除零方差列
    keep_cols = [c for c in X_tr_df.columns if X_tr_df[c].nunique(dropna=True) > 1]
    zero_var = [c for c in X_tr_df.columns if c not in keep_cols]

    tr = X_tr_df[keep_cols].copy()
    others = [df[keep_cols].copy() for df in X_other_dfs]

    # 2. 对非负且强右偏特征做训练集中位数归一化 log1p（解决 1e-10 通量直接 log1p 无效的问题）
    log_scales: dict[str, float] = {}
    neg_clip_count = 0
    if use_log_scale:
        for c in keep_cols:
            vals = tr[c].to_numpy(dtype=np.float64)
            if vals.min() >= 0.0 and float(tr[c].skew()) > skew_thr:
                pos = vals[vals > 0.0]
                scale = float(np.median(pos)) if pos.size > 0 else 1.0
                if scale <= 0.0:
                    scale = 1.0
                log_scales[c] = scale
                tr[c] = np.log1p(vals / scale)
                for df_o in others:
                    ov = df_o[c].to_numpy(dtype=np.float64)
                    neg_clip_count += int((ov < 0.0).sum())
                    df_o[c] = np.log1p(np.maximum(ov, 0.0) / scale)

    # 3. 仅按训练集剔除高相关冗余列
    drop_corr: list[str] = []
    if corr_cutoff is not None:
        drop_corr = find_correlation_greedy(tr.corr(), cutoff=corr_cutoff)
        keep_cols = [c for c in keep_cols if c not in drop_corr]
        tr = tr[keep_cols]
        others = [df_o[keep_cols] for df_o in others]

    X_tr = tr.to_numpy(dtype=np.float64)
    X_others = [df_o.to_numpy(dtype=np.float64) for df_o in others]

    # 4. 仅按训练集做标准化（ddof=1 与 R scale() 一致）
    if standardize:
        mu = X_tr.mean(axis=0)
        sigma = X_tr.std(axis=0, ddof=1)
        sigma[sigma == 0.0] = 1.0
        X_tr = (X_tr - mu) / sigma
        X_others = [(arr - mu) / sigma for arr in X_others]

    info = {
        "zero_var": zero_var,
        "drop_corr": drop_corr,
        "keep_cols": keep_cols,
        "log_cols": list(log_scales.keys()),
        "neg_clip_count": neg_clip_count,
    }
    return X_tr, X_others, info


def fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, spec: dict, seed: int = 42) -> np.ndarray:
    """统一训练入口：支持 L-BFGS-B、标准 Adam、解耦 AdamW。"""
    obj = L2LogisticObjective(X_tr, y_tr.astype(np.float64), l2=spec["l2"])
    solver = spec["solver"]
    if solver == "lbfgs":
        theta, _ = obj.solve_reference()
        return theta

    res = run_optimizer(
        obj,
        name=solver,
        algo=solver,
        batch_size=spec.get("batch_size", 64),
        lr=spec.get("lr", 0.05),
        lr_decay=spec.get("lr_decay", 0.25),
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=spec["wd"] if solver == "adamw" else None,
        max_epochs=spec.get("max_epochs", 120),
        seed=seed,
        record_history=False,
    )
    return res.theta


def aug_cond(X: np.ndarray) -> float:
    return float(np.linalg.cond(np.column_stack([X, np.ones(len(X))])))


def mean_se_str(vals: list[float]) -> str:
    if not vals:
        return "N/A"
    arr = np.asarray(vals, dtype=np.float64)
    se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return f"{arr.mean():.4f} +/- {se:.4f}"


def eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float, c_fn: float = 5.0, c_fp: float = 1.0) -> dict:
    pred = (y_prob >= thr).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    completeness = tp / max(tp + fn, 1)  # Recall
    contamination = fp / (tp + fp) if (tp + fp) > 0 else np.nan  # 1 - Precision
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    cost = c_fn * fn + c_fp * fp
    return {
        "thr": float(thr),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "completeness": float(completeness),
        "contamination": float(contamination),
        "f1": float(f1),
        "cost": float(cost),
    }


def main() -> None:
    args = parse_args()
    print("[RUN] ML_pulsar_final.py (Adam + AdamW + L2 Sweep + Uniform Calib)")
    X_tr_df, y_tr, X_te_df, y_te, num_cols = load_raw_dataset(args.train, args.test)
    print(
        f"Loaded Train={X_tr_df.shape} (Pulsar={y_tr.sum()}, {y_tr.mean():.2%}) | "
        f"Test={X_te_df.shape} (Pulsar={y_te.sum()}, {y_te.mean():.2%})"
    )

    # 对照旧版 vs 改进版高相关删列 & 预处理前后条件数
    nzv_cols = [c for c in num_cols if X_tr_df[c].nunique(dropna=True) > 1]
    legacy_drop = find_correlation_legacy(X_tr_df[nzv_cols].corr(), cutoff=0.9)
    greedy_drop = find_correlation_greedy(X_tr_df[nzv_cols].corr(), cutoff=0.9)
    X_raw_full, _, _ = fit_transform_fold(X_tr_df, [], use_log_scale=False, corr_cutoff=0.9)
    X_log_full, _, info_log = fit_transform_fold(X_tr_df, [], use_log_scale=True, corr_cutoff=0.9)
    print(f"Corr(>0.9) drop count : legacy={len(legacy_drop)} vs greedy={len(greedy_drop)}")
    print(f"Log1p(x/med) cols ({len(info_log['log_cols'])}): {info_log['log_cols']}")
    print(f"Dim & cond (Raw+Std)  : d={X_raw_full.shape[1]}, cond={aug_cond(X_raw_full):.2e}")
    print(f"Dim & cond (Log+Std)  : d={X_log_full.shape[1]}, cond={aug_cond(X_log_full):.2e}\n")

    # ==========================================================
    # Part A: 真实训练集（LogScale+Std）上的同目标优化器公平对比
    # ==========================================================
    l2_bench = 1e-2
    obj_bench = L2LogisticObjective(X_log_full, y_tr.astype(np.float64), l2=l2_bench)
    theta_star, j_star = obj_bench.solve_reference()
    target_loss = j_star + 1e-3

    X_aug = np.column_stack([X_log_full, np.ones(len(X_log_full))])
    L_lip = (float(np.linalg.norm(X_aug, ord=2)) ** 2) / (4.0 * len(X_log_full)) + l2_bench
    lr_batch = 1.0 / L_lip
    print(f"=== Part A: Real-Data Optimizer Benchmark (Log+Std, l2={l2_bench}) ===")
    print(f"J*={j_star:.6f} | Target={target_loss:.6f} | L_lip={L_lip:.3f} | lr_batch(1/L)={lr_batch:.3f}")

    opt_configs = [
        {"name": "Batch GD (1/L)",           "algo": "sgd",      "batch_size": None, "lr": lr_batch, "lr_decay": 0.00, "momentum": 0.0, "max_epochs": 1500},
        {"name": "SGD (bs=1)",               "algo": "sgd",      "batch_size": 1,    "lr": 0.03,     "lr_decay": 0.40, "momentum": 0.0, "max_epochs": 25},
        {"name": "Mini-batch SGD (bs=64)",   "algo": "sgd",      "batch_size": 64,   "lr": 0.15,     "lr_decay": 0.10, "momentum": 0.0, "max_epochs": 80},
        {"name": "MB-Momentum (bs=64)",      "algo": "momentum", "batch_size": 64,   "lr": 0.08,     "lr_decay": 0.05, "momentum": 0.9, "max_epochs": 80},
        {"name": "MB-Adam (lr=0.05, d=0.1)", "algo": "adam",     "batch_size": 64,   "lr": 0.05,     "lr_decay": 0.10, "momentum": 0.0, "max_epochs": 80},
        {"name": "MB-Adam (lr=0.05, d=0.5)", "algo": "adam",     "batch_size": 64,   "lr": 0.05,     "lr_decay": 0.50, "momentum": 0.0, "max_epochs": 80},
    ]
    seeds = [0, 1, 2, 3, 4]
    _ = run_optimizer(obj_bench, "warmup", batch_size=64, lr=0.05, max_epochs=2, record_history=False)

    print(f"{'Method':<26} {'Hit':<6} {'Epochs->Target':<19} {'Time(ms)->Target':<19} {'Final Gap':<11} {'||th-th*||'}")
    print("-" * 96)
    opt_histories: dict[str, list[dict]] = {}
    for cfg in opt_configs:
        ep_hits, t_hits_ms, final_gaps, param_errs = [], [], [], []
        for s in seeds:
            res = run_optimizer(obj_bench, target_loss=target_loss, seed=s, **cfg)
            if cfg["name"] not in opt_histories:
                opt_histories[cfg["name"]] = res.history
            final_gaps.append(res.final_loss - j_star)
            param_errs.append(float(np.linalg.norm(res.theta - theta_star)))
            if res.samples_to_target is not None and res.time_to_target_s is not None:
                ep_hits.append(res.samples_to_target / obj_bench.n_samples)
                t_hits_ms.append(res.time_to_target_s * 1000.0)
        print(
            f"{cfg['name']:<26} {len(ep_hits)}/{len(seeds):<4} "
            f"{mean_se_str(ep_hits):<19} {mean_se_str(t_hits_ms):<19} "
            f"{np.mean(final_gaps):<11.2e} {np.mean(param_errs):.2e}"
        )
    print()

    # ==========================================================
    # Part B: 严格零泄露 Stratified 5-Fold CV 消融（含 Adam / AdamW / L2 sweep）
    # ==========================================================
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logreg_specs = {
        "LogReg (Raw+Std, l2=1e-2)": {"use_log": False, "solver": "lbfgs", "l2": 1e-2, "wd": 0.0},
        "LogReg (Log+Std, l2=1e-2)": {"use_log": True,  "solver": "lbfgs", "l2": 1e-2, "wd": 0.0},
        "LogReg (Log+Std, l2=1e-1)": {"use_log": True,  "solver": "lbfgs", "l2": 1e-1, "wd": 0.0},
        "LogReg (Log+Std, Adam)":    {"use_log": True,  "solver": "adam",  "l2": 1e-2, "wd": 0.0,  "lr": 0.05, "lr_decay": 0.25, "max_epochs": 120},
        "LogReg (Log+Std, AdamW)":   {"use_log": True,  "solver": "adamw", "l2": 0.0,  "wd": 1e-2, "lr": 0.05, "lr_decay": 0.25, "max_epochs": 120},
        "LogReg (Log+Std, l2=1e-3)": {"use_log": True,  "solver": "lbfgs", "l2": 1e-3, "wd": 0.0},
        "LogReg (Log+Std, l2=1e-4)": {"use_log": True,  "solver": "lbfgs", "l2": 1e-4, "wd": 0.0},
    }
    model_names = [*logreg_specs.keys(), "HistGBT (NZV only)"]
    oof_probs = {m: np.zeros(len(y_tr), dtype=np.float64) for m in model_names}
    cv_metrics = {m: {"pr_auc": [], "roc_auc": [], "logloss": [], "brier": []} for m in model_names}
    cv_neg_clip = 0

    for fold, (idx_tr, idx_va) in enumerate(skf.split(X_tr_df, y_tr)):
        df_tr_f, y_tr_f = X_tr_df.iloc[idx_tr], y_tr[idx_tr]
        df_va_f, y_va_f = X_tr_df.iloc[idx_va], y_tr[idx_va]

        X_tr_r, [X_va_r], _ = fit_transform_fold(df_tr_f, [df_va_f], use_log_scale=False, corr_cutoff=0.9)
        X_tr_l, [X_va_l], info_l = fit_transform_fold(df_tr_f, [df_va_f], use_log_scale=True, corr_cutoff=0.9)
        cv_neg_clip += info_l["neg_clip_count"]
        X_tr_g, [X_va_g], _ = fit_transform_fold(
            df_tr_f, [df_va_f], use_log_scale=False, corr_cutoff=None, standardize=False
        )

        # 1-7: L2 Logistic Regression（L-BFGS-B / Adam / AdamW / L2 sweep）
        for name, spec in logreg_specs.items():
            Xt, Xv = (X_tr_l, X_va_l) if spec["use_log"] else (X_tr_r, X_va_r)
            theta_f = fit_logreg(Xt, y_tr_f, spec, seed=42 + fold)
            oof_probs[name][idx_va] = sigmoid(Xv @ theta_f[:-1] + theta_f[-1])

        # 8: HistGradientBoostingClassifier（树模型对单调缩放不敏感，直接用未删高相关的 NZV 特征）
        gb = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42 + fold,
        )
        gb.fit(X_tr_g, y_tr_f)
        oof_probs["HistGBT (NZV only)"][idx_va] = gb.predict_proba(X_va_g)[:, 1]

        for name in model_names:
            p_va = np.clip(oof_probs[name][idx_va], 1e-12, 1.0 - 1e-12)
            cv_metrics[name]["pr_auc"].append(float(average_precision_score(y_va_f, p_va)))
            cv_metrics[name]["roc_auc"].append(float(roc_auc_score(y_va_f, p_va)))
            cv_metrics[name]["logloss"].append(float(log_loss(y_va_f, p_va, labels=[0, 1])))
            cv_metrics[name]["brier"].append(float(brier_score_loss(y_va_f, p_va)))

    if cv_neg_clip > 0:
        print(f"[警告] CV 验证折共有 {cv_neg_clip} 个负值被截断为 0 后才做 log1p")

    print("=== Part B: Stratified 5-Fold CV (mean +/- SE, Train only) ===")
    print(f"{'Model':<27} {'PR-AUC':<18} {'ROC-AUC':<18} {'Log-Loss':<18} {'Brier'}")
    print("-" * 98)
    for name in model_names:
        m = cv_metrics[name]
        print(
            f"{name:<27} {mean_se_str(m['pr_auc']):<18} {mean_se_str(m['roc_auc']):<18} "
            f"{mean_se_str(m['logloss']):<18} {mean_se_str(m['brier'])}"
        )

    best_lin = max(logreg_specs.keys(), key=lambda n: float(np.mean(cv_metrics[n]["pr_auc"])))
    print(f"\nSelected linear model (by CV PR-AUC): {best_lin}")

    # ==========================================================
    # Part C: OOF 阈值寻优（代价矩阵 C_FN=5, C_FP=1）
    # ==========================================================
    C_FN, C_FP = 5.0, 1.0
    thr_bayes = C_FP / (C_FP + C_FN)
    thr_grid = np.linspace(0.01, 0.99, 197)

    p_oof_lin = oof_probs[best_lin]
    sweep_lin = [eval_at_threshold(y_tr, p_oof_lin, t, C_FN, C_FP) for t in thr_grid]
    thr_f1_lin = max(sweep_lin, key=lambda d: d["f1"])["thr"]
    thr_cost_lin = min(sweep_lin, key=lambda d: d["cost"])["thr"]

    print(f"\n=== Part C: OOF Threshold Analysis for {best_lin} (C_FN={C_FN:g}, C_FP={C_FP:g}) ===")
    print(f"{'Policy':<18} {'Thr':<7} {'Comp(Rec)':<11} {'Cont(1-P)':<11} {'F1':<8} {'Cost':<8} {'TP/FP/FN/TN'}")
    print("-" * 82)
    for label, thr in [
        ("Default 0.50", 0.50),
        ("OOF Best F1", thr_f1_lin),
        ("OOF Best Cost", thr_cost_lin),
        ("Bayes 1/6", thr_bayes),
    ]:
        r = eval_at_threshold(y_tr, p_oof_lin, thr, C_FN, C_FP)
        cont_s = f"{r['contamination']:.3f}" if np.isfinite(r["contamination"]) else "N/A"
        print(
            f"{label:<18} {r['thr']:<7.3f} {r['completeness']:<11.3f} {cont_s:<11} "
            f"{r['f1']:<8.3f} {r['cost']:<8.0f} {r['tp']}/{r['fp']}/{r['fn']}/{r['tn']}"
        )

    # ==========================================================
    # Part D: 唯一一次未触碰测试集评估（绝不用测试集挑参数或阈值）
    # ==========================================================
    best_spec = logreg_specs[best_lin]
    X_tr_fin, [X_te_fin], info_fin = fit_transform_fold(
        X_tr_df, [X_te_df], use_log_scale=best_spec["use_log"], corr_cutoff=0.9
    )
    if info_fin["neg_clip_count"] > 0:
        print(f"[警告] 测试集有 {info_fin['neg_clip_count']} 个负值被截断为 0 后才做 log1p")

    theta_fin = fit_logreg(X_tr_fin, y_tr, best_spec, seed=42)
    p_te_lin = np.clip(sigmoid(X_te_fin @ theta_fin[:-1] + theta_fin[-1]), 1e-12, 1.0 - 1e-12)

    X_tr_gf, [X_te_gf], _ = fit_transform_fold(
        X_tr_df, [X_te_df], use_log_scale=False, corr_cutoff=None, standardize=False
    )
    gb_fin = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
    )
    gb_fin.fit(X_tr_gf, y_tr)
    p_te_gb = np.clip(gb_fin.predict_proba(X_te_gf)[:, 1], 1e-12, 1.0 - 1e-12)

    p_oof_gb = oof_probs["HistGBT (NZV only)"]
    thr_f1_gb = max((eval_at_threshold(y_tr, p_oof_gb, t, C_FN, C_FP) for t in thr_grid), key=lambda d: d["f1"])["thr"]

    print(f"\n=== Part D: Single-Shot Held-Out Test Set (n={len(y_te)}, Pulsar={y_te.sum()}) ===")
    print(f"{'Model':<27} {'PR-AUC':<9} {'ROC-AUC':<9} {'LogLoss':<9} {'Brier':<9} {'F1@0.5':<8} {'F1@OOF':<8} {'Rec/Cont@OOF'}")
    print("-" * 102)
    for label, p_te, thr_oof in [
        (best_lin, p_te_lin, thr_f1_lin),
        ("HistGBT (NZV only)", p_te_gb, thr_f1_gb),
    ]:
        r05 = eval_at_threshold(y_te, p_te, 0.50, C_FN, C_FP)
        ro = eval_at_threshold(y_te, p_te, thr_oof, C_FN, C_FP)
        cont_s = f"{ro['contamination']:.3f}" if np.isfinite(ro["contamination"]) else "N/A"
        print(
            f"{label:<27} {average_precision_score(y_te, p_te):<9.4f} "
            f"{roc_auc_score(y_te, p_te):<9.4f} {log_loss(y_te, p_te, labels=[0, 1]):<9.4f} "
            f"{brier_score_loss(y_te, p_te):<9.4f} {r05['f1']:<8.3f} {ro['f1']:<8.3f} "
            f"{ro['completeness']:.3f}/{cont_s} (t={thr_oof:.2f})"
        )

    # ==========================================================
    # Part E: 2x2 综合诊断图
    # ==========================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))

    # 图 1：真实数据优化器壁钟时间收敛曲线（横纵双对数，展开所有曲线）
    for name, hist in opt_histories.items():
        t_ms = [max(h["elapsed_s"] * 1000.0, 1e-3) for h in hist[1:]]
        gaps = [max(h["loss"] - j_star, 1e-16) for h in hist[1:]]
        ls = "--" if "d=0.5" in name else "-"
        axes[0, 0].loglog(t_ms, gaps, linestyle=ls, label=name)
    axes[0, 0].axhline(1e-3, color="k", linestyle="--", linewidth=0.8, label="target gap (1e-3)")
    axes[0, 0].set_title("Real 3FGL: Convergence vs Wall-Clock Time")
    axes[0, 0].set_xlabel("Wall-clock Time (ms, log scale)")
    axes[0, 0].set_ylabel("Train Loss Gap: J - J* (log scale)")
    axes[0, 0].legend(fontsize=7.2)
    axes[0, 0].grid(True, which="both", alpha=0.25)

    # 图 2：OOF Precision-Recall 曲线（Adam/AdamW 用虚线避免与 L-BFGS 完全重合）
    for name in model_names:
        prec, rec, _ = precision_recall_curve(y_tr, oof_probs[name])
        ap_mean = float(np.mean(cv_metrics[name]["pr_auc"]))
        ls = "--" if ("Adam" in name) else "-"
        axes[0, 1].plot(rec, prec, linestyle=ls, label=f"{name} (CV={ap_mean:.3f})")
    axes[0, 1].axhline(y_tr.mean(), color="k", linestyle="--", linewidth=0.8, label=f"random ({y_tr.mean():.3f})")
    r05_p = eval_at_threshold(y_tr, p_oof_lin, 0.50)
    rf1_p = eval_at_threshold(y_tr, p_oof_lin, thr_f1_lin)
    axes[0, 1].scatter([r05_p["completeness"]], [1 - r05_p["contamination"]], marker="x", s=65, color="black", zorder=5, label="lin @ 0.50")
    axes[0, 1].scatter([rf1_p["completeness"]], [1 - rf1_p["contamination"]], marker="*", s=110, color="red", zorder=5, label=f"lin @ {thr_f1_lin:.2f}")
    axes[0, 1].set_title("OOF Precision-Recall Curves")
    axes[0, 1].set_xlabel("Completeness (Recall)")
    axes[0, 1].set_ylabel("Precision (1 - Contamination)")
    axes[0, 1].legend(fontsize=6.2)
    axes[0, 1].grid(True, alpha=0.3)

    # 图 3：OOF 概率校准图（Reliability Diagram，改用 uniform 分箱并修复去重）
    axes[1, 0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfectly calibrated")
    for name in dict.fromkeys([best_lin, "LogReg (Raw+Std, l2=1e-2)", "LogReg (Log+Std, Adam)", "HistGBT (NZV only)"]):
        pt, pp = calibration_curve(y_tr, oof_probs[name], n_bins=8, strategy="uniform")
        ls = "--" if ("Adam" in name) else "-"
        axes[1, 0].plot(pp, pt, marker="o", markersize=4, linestyle=ls, label=f"{name}")
    axes[1, 0].set_title("OOF Reliability Diagram (Uniform Bins)")
    axes[1, 0].set_xlabel("Mean Predicted Probability")
    axes[1, 0].set_ylabel("Empirical Pulsar Fraction")
    axes[1, 0].legend(fontsize=7.5)
    axes[1, 0].grid(True, alpha=0.3)

    # 图 4：阈值权衡曲线
    f1s = [d["f1"] for d in sweep_lin]
    recs = [d["completeness"] for d in sweep_lin]
    conts = [d["contamination"] for d in sweep_lin]
    axes[1, 1].plot(thr_grid, f1s, label="F1")
    axes[1, 1].plot(thr_grid, recs, label="Completeness (Recall)")
    axes[1, 1].plot(thr_grid, conts, label="Contamination (1 - Precision)")
    axes[1, 1].axvline(0.50, color="k", linestyle="--", linewidth=0.9, label="thr=0.50")
    axes[1, 1].axvline(thr_f1_lin, color="red", linestyle=":", linewidth=1.2, label=f"best F1={thr_f1_lin:.2f}")
    axes[1, 1].axvline(thr_bayes, color="tab:green", linestyle="-.", linewidth=1.0, label=f"Bayes={thr_bayes:.2f}")
    axes[1, 1].set_title(f"Threshold Trade-off ({best_lin}, OOF)")
    axes[1, 1].set_xlabel("Probability Threshold")
    axes[1, 1].set_ylabel("Metric Value")
    axes[1, 1].legend(fontsize=7.5)
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "real_pulsar_report_adam.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure to: {out_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
