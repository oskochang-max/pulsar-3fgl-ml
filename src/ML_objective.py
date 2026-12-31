# src/ML_objective.py
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class L2LogisticObjective:
    """数值稳定的 L2 正则逻辑回归（不对截距项 b 正则化）。"""

    def __init__(self, X: np.ndarray, y: np.ndarray, l2: float = 1e-2):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.l2 = float(l2)
        self.n_samples, self.n_features = self.X.shape

    def loss(self, theta: np.ndarray, X: np.ndarray | None = None, y: np.ndarray | None = None) -> float:
        X = self.X if X is None else X
        y = self.y if y is None else y
        w, b = theta[:-1], theta[-1]
        z = X @ w + b
        data_loss = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 0.5 * self.l2 * float(w @ w)
        return float(data_loss + reg)

    def grad(self, theta: np.ndarray, X: np.ndarray | None = None, y: np.ndarray | None = None) -> np.ndarray:
        X = self.X if X is None else X
        y = self.y if y is None else y
        w, b = theta[:-1], theta[-1]
        err = sigmoid(X @ w + b) - y
        g = np.empty_like(theta, dtype=np.float64)
        g[:-1] = (X.T @ err) / X.shape[0] + self.l2 * w
        g[-1] = np.mean(err)
        return g

    def loss_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        return self.loss(theta), self.grad(theta)

    def solve_reference(self, tol: float = 1e-10) -> tuple[np.ndarray, float]:
        theta0 = np.zeros(self.n_features + 1, dtype=np.float64)
        res = minimize(
            self.loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": tol, "ftol": 0.0, "maxiter": 1000},
        )
        gnorm = float(np.linalg.norm(res.jac))
        if not res.success and gnorm > 1e-6:
            raise RuntimeError(f"参考解未收敛 (||g||={gnorm:.2e}): {res.message}")
        return res.x, float(res.fun)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from sklearn.metrics import average_precision_score
    from ML1 import load_and_split  # 通过 python src/ML_objective.py 或 pytest pythonpath 运行

    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="L2 Logistic Regression Objective & Gradcheck")
    parser.add_argument("--out-dir", type=Path, default=project_root / "results", help="Output directory for figure")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening GUI window")
    args = parser.parse_args()

    # 1. 加载 ML1 的标准化切分数据（60/20/20）
    X_tr, y_tr, X_va, y_va, _, _, _, _ = load_and_split()
    obj = L2LogisticObjective(X_tr, y_tr, l2=1e-2)

    # 2. 中心有限差分梯度核验（验证 grad() 与 loss() 完全一致）
    rng = np.random.default_rng(42)
    theta_chk = rng.normal(scale=0.3, size=obj.n_features + 1)
    eps = 1e-6
    num_g = np.zeros_like(theta_chk)
    for j in range(theta_chk.size):
        step = np.zeros_like(theta_chk)
        step[j] = eps
        num_g[j] = (obj.loss(theta_chk + step) - obj.loss(theta_chk - step)) / (2.0 * eps)
    ana_g = obj.grad(theta_chk)
    rel_err = float(
        np.linalg.norm(ana_g - num_g) / max(np.linalg.norm(ana_g) + np.linalg.norm(num_g), 1e-12)
    )

    # 3. 求参考最优解，并在验证集上计算纯 log-loss（不含训练 L2 项）与 PR-AUC
    theta0 = np.zeros(obj.n_features + 1, dtype=np.float64)
    j0 = obj.loss(theta0)
    g0_norm = float(np.linalg.norm(obj.grad(theta0)))
    theta_star, j_star = obj.solve_reference()
    g_star_norm = float(np.linalg.norm(obj.grad(theta_star)))

    z_va = X_va @ theta_star[:-1] + theta_star[-1]
    p_val = sigmoid(z_va)
    val_logloss = float(np.mean(np.logaddexp(0.0, z_va) - y_va * z_va))
    val_pr_auc = float(average_precision_score(y_va, p_val))
    preds = (p_val >= 0.5).astype(int)
    tp = int(((preds == 1) & (y_va == 1)).sum())
    fp = int(((preds == 1) & (y_va == 0)).sum())
    fn = int(((preds == 0) & (y_va == 1)).sum())
    tn = int(((preds == 0) & (y_va == 0)).sum())

    # 4. 终端量化输出（零额外依赖）
    print(f"Gradcheck rel_err : {rel_err:.2e}")
    print(f"Init  loss J0     : {j0:.6f} | ||g0|| = {g0_norm:.2e}")
    print(f"Final loss J*     : {j_star:.6f} | ||g*|| = {g_star_norm:.2e}")
    print(f"Val log-loss      : {val_logloss:.6f} | Val PR-AUC = {val_pr_auc:.4f}")
    print(f"Val prob mean     : neg(y=0)={p_val[y_va == 0].mean():.3f}, pos(y=1)={p_val[y_va == 1].mean():.3f}")
    print(f"Val CM (thr=0.5)  : TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"Bias b*           : {theta_star[-1]:.4f}")
    print("Weights w*        :", np.round(theta_star[:-1], 4))

    # 5. 绘图可视化（若已安装 matplotlib）
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[提示] 尚未安装 matplotlib，上面已输出全部数值；装好后再运行即可出图。")
    else:
        hist_loss = [j0]
        minimize(
            obj.loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-10, "ftol": 0.0, "maxiter": 1000},
            callback=lambda xk: hist_loss.append(obj.loss(xk)),
        )
        gaps = [max(v - j_star, 1e-16) for v in hist_loss]

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

        # 图 1：L-BFGS-B 收敛曲线
        axes[0].semilogy(range(len(gaps)), gaps, marker="o", markersize=3)
        axes[0].set_title("L-BFGS-B Convergence")
        axes[0].set_xlabel("Iteration")
        axes[0].set_ylabel("Loss Gap: J - J* (log scale)")
        axes[0].grid(True, alpha=0.3)

        # 图 2：学到的特征权重
        w_star = theta_star[:-1]
        feat_idx = np.arange(len(w_star))
        colors = ["tab:blue" if v >= 0 else "tab:orange" for v in w_star]
        axes[1].barh(feat_idx, w_star, color=colors)
        axes[1].axvline(0.0, color="k", linewidth=0.8)
        axes[1].set_yticks(feat_idx)
        axes[1].set_yticklabels([f"f{i}" for i in feat_idx])
        axes[1].set_title(f"Learned Weights (b* = {theta_star[-1]:.3f})")
        axes[1].set_xlabel("Weight Value")
        axes[1].grid(True, axis="x", alpha=0.3)

        # 图 3：验证集预测概率分布（两类分离度）
        bins = np.linspace(0.0, 1.0, 21)
        axes[2].hist(p_val[y_va == 0], bins=bins, density=True, alpha=0.55, label="y=0 (neg)")
        axes[2].hist(p_val[y_va == 1], bins=bins, density=True, alpha=0.55, label="y=1 (pos)")
        axes[2].axvline(0.5, color="k", linestyle="--", linewidth=1.0, label="thr=0.5")
        axes[2].set_title(f"Val Probabilities (PR-AUC={val_pr_auc:.3f})")
        axes[2].set_xlabel("Predicted Probability")
        axes[2].set_ylabel("Density")
        axes[2].legend(fontsize=8)
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / "objective_report.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nSaved figure to: {out_path}")
        if args.no_show:
            plt.close(fig)
        else:
            plt.show()
