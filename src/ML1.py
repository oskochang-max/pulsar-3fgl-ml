# src/ML1.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_split(
    csv_path: str | None = None,
    target_col: str = "target_class",
    seed: int = 42,
):
    if csv_path is None:
        # 烟雾测试：模拟脉冲星约 9% 正例的不平衡表格数据
        X, y = make_classification(
            n_samples=5000,
            n_features=8,
            n_informative=6,
            n_redundant=1,
            weights=[0.91, 0.09],
            class_sep=1.2,
            random_state=seed,
        )
        y = y.astype(np.float64)
    else:
        df = pd.read_csv(csv_path)
        if target_col not in df.columns:
            raise ValueError(f"找不到目标列 '{target_col}'，可用列: {list(df.columns)}")
        y = df[target_col].to_numpy(dtype=np.float64)
        if not set(np.unique(y)).issubset({0.0, 1.0}):
            raise ValueError(f"二分类目标列须为 0/1，实际取值: {np.unique(y)}")
        X = df.drop(columns=[target_col]).to_numpy(dtype=np.float64)

    # 先切出 Test (20%)，再从剩余 80% 切出 Val (20%) 和 Train (60%)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=seed
    )

    # 仅在 Train 上 fit，防止数据泄露
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 计算增广矩阵条件数，量化特征缩放对梯度下降病态程度的改善
    cond_raw = float(np.linalg.cond(np.column_stack([X_train, np.ones(len(X_train))])))
    cond_scaled = float(np.linalg.cond(np.column_stack([X_train_s, np.ones(len(X_train_s))])))

    return X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, cond_raw, cond_scaled


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te, c_raw, c_sc = load_and_split()
    print("Train:", X_tr.shape, "Val:", X_va.shape, "Test:", X_te.shape)
    print("Pos count (tr/va/te):", int(y_tr.sum()), int(y_va.sum()), int(y_te.sum()))
    print(f"cond(raw)={c_raw:.2e} -> cond(scaled)={c_sc:.2e}")
