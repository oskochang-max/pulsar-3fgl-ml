# src/ML_optimizer.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
from ML_objective import L2LogisticObjective, sigmoid


@dataclass
class RunResult:
    name: str
    theta: np.ndarray
    final_loss: float
    final_grad_norm: float
    converged: bool
    samples_seen: int
    epochs_run: int
    total_time_s: float
    samples_to_target: int | None
    time_to_target_s: float | None
    history: list[dict]


def run_optimizer(
    obj: L2LogisticObjective,
    name: str,
    batch_size: int | None,
    lr: float,
    max_epochs: int = 40,
    lr_decay: float = 0.0,
    momentum: float = 0.0,
    algo: str | None = None,            # None | "sgd" | "momentum" | "adam" | "adamw"
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float | None = None,  # 仅 adamw 使用；None 时默认取 obj.l2
    grad_tol: float = 1e-6,
    target_loss: float | None = None,
    seed: int = 0,
    record_history: bool = True,
) -> RunResult:
    if algo is None:
        algo_key = "momentum" if momentum > 0.0 else "sgd"
    else:
        algo_key = algo.lower()

    if algo_key not in {"sgd", "momentum", "adam", "adamw"}:
        raise ValueError(f"不支持的优化算法: {algo}")
    if algo_key == "sgd" and momentum != 0.0:
        raise ValueError("algo='sgd' 时请将 momentum 设为 0.0")
    if algo_key == "momentum" and momentum <= 0.0:
        raise ValueError("algo='momentum' 时要求 momentum > 0")
    if algo_key in {"adam", "adamw"}:
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps > 0.0):
            raise ValueError("Adam/AdamW 需满足 0 <= beta1, beta2 < 1 且 eps > 0")

    rng = np.random.default_rng(seed)
    n, d = obj.n_samples, obj.n_features
    bs = n if (batch_size is None or batch_size >= n) else int(batch_size)
    wd = obj.l2 if weight_decay is None else float(weight_decay)

    theta = np.zeros(d + 1, dtype=np.float64)
    velocity = np.zeros_like(theta)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    t_step = 0
    history: list[dict] = []

    samples_seen = 0
    samples_to_target: int | None = None
    time_to_target_s: float | None = None
    converged = False
    t0 = time.perf_counter()

    def _eval(epoch: int) -> tuple[float, float, float]:
        elapsed = time.perf_counter() - t0
        cur_loss, cur_grad = obj.loss_and_grad(theta)
        gnorm = float(np.linalg.norm(cur_grad))
        if record_history:
            history.append(
                {
                    "epoch": epoch,
                    "samples_seen": samples_seen,
                    "elapsed_s": elapsed,
                    "loss": cur_loss,
                    "grad_norm": gnorm,
                }
            )
        return elapsed, cur_loss, gnorm

    elapsed, cur_loss, gnorm = _eval(epoch=0)
    if target_loss is not None and cur_loss <= target_loss:
        samples_to_target, time_to_target_s = 0, elapsed
    epochs_run = 0

    for epoch in range(1, max_epochs + 1):
        perm = rng.permutation(n) if bs < n else None
        for start in range(0, n, bs):
            if perm is None:
                Xb, yb = obj.X, obj.y
                step_n = n
            else:
                idx = perm[start : start + bs]
                Xb, yb = obj.X[idx], obj.y[idx]
                step_n = idx.size

            g = obj.grad(theta, Xb, yb)
            t_step += 1
            lr_t = lr / (1.0 + lr_decay * (samples_seen / n))

            if algo_key == "adamw":
                # 剥离 obj.grad 中耦合的 L2 梯度（仅权重项），避免双重衰减
                g_eff = g.copy()
                g_eff[:-1] -= obj.l2 * theta[:-1]
            else:
                g_eff = g

            if algo_key == "sgd":
                theta -= lr_t * g_eff
            elif algo_key == "momentum":
                velocity = momentum * velocity + g_eff
                theta -= lr_t * velocity
            else:  # "adam" | "adamw"
                m = beta1 * m + (1.0 - beta1) * g_eff
                v = beta2 * v + (1.0 - beta2) * (g_eff * g_eff)
                m_hat = m / (1.0 - beta1 ** t_step)
                v_hat = v / (1.0 - beta2 ** t_step)
                if algo_key == "adamw":
                    # 解耦权重衰减仅作用于权重 w，不对截距 b 衰减
                    theta[:-1] *= 1.0 - lr_t * wd
                theta -= lr_t * m_hat / (np.sqrt(v_hat) + eps)

            samples_seen += step_n

        epochs_run = epoch
        elapsed, cur_loss, gnorm = _eval(epoch=epoch)

        if target_loss is not None and samples_to_target is None and cur_loss <= target_loss:
            samples_to_target = samples_seen
            time_to_target_s = elapsed

        if bs == n and gnorm <= grad_tol:
            converged = True
            break

    if bs < n and ((target_loss is not None and cur_loss <= target_loss) or gnorm <= grad_tol):
        converged = True

    return RunResult(
        name=name,
        theta=theta,
        final_loss=cur_loss,
        final_grad_norm=gnorm,
        converged=converged,
        samples_seen=samples_seen,
        epochs_run=epochs_run,
        total_time_s=time.perf_counter() - t0,
        samples_to_target=samples_to_target,
        time_to_target_s=time_to_target_s,
        history=history,
    )


def _mean_se(vals: list[float]) -> str:
    if not vals:
        return "N/A"
    arr = np.asarray(vals, dtype=np.float64)
    se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return f"{arr.mean():.3f} +/- {se:.3f}"


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score
    from ML1 import load_and_split

    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Synthetic Optimizer Benchmark (Adam baseline vs tuned)")
    parser.add_argument("--out-dir", type=Path, default=project_root / "results", help="Output directory for figure")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening GUI window")
    args = parser.parse_args()

    X_tr, y_tr, X_va, y_va, _, _, _, _ = load_and_split()
    obj = L2LogisticObjective(X_tr, y_tr, l2=1e-2)
    theta_star, j_star = obj.solve_reference()
    target_loss = j_star + 1e-3
    print("[RUN] ML_optimizer.py (Adam baseline vs tuned)")
    configs = [
        {"name": "Batch GD (full)",          "algo": "sgd",      "batch_size": None, "lr": 0.50, "lr_decay": 0.00, "momentum": 0.0, "max_epochs": 600},
        {"name": "SGD (bs=1)",               "algo": "sgd",      "batch_size": 1,    "lr": 0.05, "lr_decay": 0.50, "momentum": 0.0, "max_epochs": 20},
        {"name": "Mini-batch SGD (bs=64)",   "algo": "sgd",      "batch_size": 64,   "lr": 0.20, "lr_decay": 0.10, "momentum": 0.0, "max_epochs": 40},
        {"name": "MB-Momentum (bs=64)",      "algo": "momentum", "batch_size": 64,   "lr": 0.10, "lr_decay": 0.05, "momentum": 0.9, "max_epochs": 40},
        {"name": "MB-Adam (lr=0.05, d=0.1)", "algo": "adam",     "batch_size": 64,   "lr": 0.05, "lr_decay": 0.10, "momentum": 0.0, "max_epochs": 40},
        {"name": "MB-Adam (lr=0.02, d=0.5)", "algo": "adam",     "batch_size": 64,   "lr": 0.02, "lr_decay": 0.50, "momentum": 0.0, "max_epochs": 40},
    ]
    seeds = [0, 1, 2, 3, 4]

    # 预热一次，减少首次调用缓存抖动
    _ = run_optimizer(obj, "warmup", batch_size=64, lr=0.1, max_epochs=2, record_history=False)

    print(f"{'Method':<26} {'Hit':<6} {'Epochs->Target':<20} {'Time(ms)->Target':<20} {'Val PR-AUC':<18} {'||th-th*||'}")
    print("-" * 104)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for cfg in configs:
        ep_hits, t_hits_ms, pr_aucs, th_errs = [], [], [], []
        sample_hist = None

        for s in seeds:
            res = run_optimizer(obj, target_loss=target_loss, seed=s, **cfg)
            if sample_hist is None:
                sample_hist = res.history
            if res.samples_to_target is not None and res.time_to_target_s is not None:
                ep_hits.append(res.samples_to_target / obj.n_samples)
                t_hits_ms.append(res.time_to_target_s * 1000.0)
            p_val = sigmoid(X_va @ res.theta[:-1] + res.theta[-1])
            pr_aucs.append(float(average_precision_score(y_va, p_val)))
            th_errs.append(float(np.linalg.norm(res.theta - theta_star)))

        print(
            f"{cfg['name']:<26} {len(ep_hits)}/{len(seeds):<4} "
            f"{_mean_se(ep_hits):<20} {_mean_se(t_hits_ms):<20} "
            f"{_mean_se(pr_aucs):<18} {np.mean(th_errs):.2e}"
        )

        epochs = [h["epoch"] for h in sample_hist]
        times_ms = [max(h["elapsed_s"] * 1000.0, 1e-3) for h in sample_hist[1:]]
        gaps = [max(h["loss"] - j_star, 1e-16) for h in sample_hist]
        gaps_t = [max(h["loss"] - j_star, 1e-16) for h in sample_hist[1:]]
        axes[0].semilogy(epochs, gaps, label=cfg["name"])
        axes[1].loglog(times_ms, gaps_t, label=cfg["name"])

    for ax, xlabel in zip(axes, ["Equivalent Epochs (samples_seen / n_train)", "Wall-clock Time (ms, log scale)"]):
        ax.axhline(1e-3, color="k", linestyle="--", linewidth=0.9, label="target gap (1e-3)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Train Loss Gap: J - J* (log scale)")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_title("Convergence vs Data Passes")
    axes[1].set_title("Convergence vs Wall-Clock Time")
    axes[0].legend(fontsize=8)
    fig.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "optimizer_benchmark_adam_tuned.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure to: {out_path}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()
