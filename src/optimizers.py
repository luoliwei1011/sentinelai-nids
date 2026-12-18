# -*- coding: utf-8 -*-
"""群智能优化算法实现：PSO / GWO / WOA / SSA 及多策略改进 SSA（MISSA）。

MISSA 相对原始 SSA 的三项改进：
1) Tent 混沌映射 + 反向学习（OBL）初始化，提高初始种群多样性与覆盖度；
2) 非线性自适应权重 w(t) 调节发现者与跟随者的搜索步长，平衡全局探索与局部开发；
3) 自适应 t 分布变异 + 贪婪选择，前期重尾扰动跳出局部最优、后期高斯微调提升收敛精度。
"""
from __future__ import annotations

import time
from typing import Callable, Dict

import numpy as np


def _tent(rng: np.random.RandomState, pop: int, dim: int) -> np.ndarray:
    """Tent 混沌映射生成 pop×dim 的初始种群。"""
    n = pop * dim
    seq = np.empty(n)
    z = rng.uniform(0.05, 0.95)
    for k in range(n):
        z = 2.0 * z if z < 0.5 else 2.0 * (1.0 - z)
        if z <= 1e-8 or z >= 1 - 1e-8:
            z = rng.uniform(0.05, 0.95)
        seq[k] = z
    return seq.reshape(pop, dim)


def run_pso(eval_fn: Callable, dim: int, pop: int, iters: int, seed: int) -> Dict:
    rng = np.random.RandomState(seed)
    t0 = time.time()
    X = rng.uniform(0, 1, (pop, dim))
    V = rng.uniform(-0.2, 0.2, (pop, dim))
    fit = np.array([eval_fn(x) for x in X])
    pbest_x, pbest_f = X.copy(), fit.copy()
    g = int(np.argmin(fit))
    gbest_x, gbest_f = X[g].copy(), float(fit[g])
    hist = [gbest_f]
    for t in range(iters):
        w = 0.9 - 0.5 * t / iters
        r1, r2 = rng.rand(pop, dim), rng.rand(pop, dim)
        V = w * V + 1.5 * r1 * (pbest_x - X) + 1.5 * r2 * (gbest_x - X)
        V = np.clip(V, -0.2, 0.2)
        X = np.clip(X + V, 0, 1)
        fit = np.array([eval_fn(x) for x in X])
        improved = fit < pbest_f
        pbest_x[improved], pbest_f[improved] = X[improved], fit[improved]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f:
            gbest_f, gbest_x = float(pbest_f[g]), pbest_x[g].copy()
        hist.append(gbest_f)
    return {"history": hist, "best_x": gbest_x, "best_f": gbest_f, "time": time.time() - t0, "evals": (iters + 1) * pop}


def run_gwo(eval_fn: Callable, dim: int, pop: int, iters: int, seed: int) -> Dict:
    rng = np.random.RandomState(seed)
    t0 = time.time()
    X = rng.uniform(0, 1, (pop, dim))
    fit = np.array([eval_fn(x) for x in X])
    order = np.argsort(fit)
    Xa, Xb, Xd = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
    fa = float(fit[order[0]])
    hist = [fa]
    for t in range(iters):
        a = 2.0 - 2.0 * t / iters
        newX = np.zeros_like(X)
        for i in range(pop):
            A1, A2, A3 = 2 * a * rng.rand(dim) - a, 2 * a * rng.rand(dim) - a, 2 * a * rng.rand(dim) - a
            C1, C2, C3 = 2 * rng.rand(dim), 2 * rng.rand(dim), 2 * rng.rand(dim)
            X1 = Xa - A1 * np.abs(C1 * Xa - X[i])
            X2 = Xb - A2 * np.abs(C2 * Xb - X[i])
            X3 = Xd - A3 * np.abs(C3 * Xd - X[i])
            newX[i] = np.clip((X1 + X2 + X3) / 3.0, 0, 1)
        X = newX
        fit = np.array([eval_fn(x) for x in X])
        order = np.argsort(fit)
        for k in range(3):
            if fit[order[k]] < fa:
                if k == 0:
                    Xd, Xb, Xa, fa = Xb, Xa, X[order[k]].copy(), float(fit[order[k]])
                elif k == 1:
                    Xd, Xb = Xb, X[order[k]].copy()
                else:
                    Xd = X[order[k]].copy()
        hist.append(fa)
    return {"history": hist, "best_x": Xa, "best_f": fa, "time": time.time() - t0, "evals": (iters + 1) * pop}


def run_woa(eval_fn: Callable, dim: int, pop: int, iters: int, seed: int) -> Dict:
    rng = np.random.RandomState(seed)
    t0 = time.time()
    X = rng.uniform(0, 1, (pop, dim))
    fit = np.array([eval_fn(x) for x in X])
    g = int(np.argmin(fit))
    gbest_x, gbest_f = X[g].copy(), float(fit[g])
    hist = [gbest_f]
    b = 1.0
    for t in range(iters):
        a = 2.0 - 2.0 * t / iters
        for i in range(pop):
            A = 2 * a * rng.rand(dim) - a
            C = 2 * rng.rand(dim)
            p = rng.rand()
            l = rng.uniform(-1, 1)
            if p < 0.5:
                if np.mean(np.abs(A)) < 1:
                    D = np.abs(C * gbest_x - X[i])
                    new = gbest_x - A * D
                else:
                    j = rng.randint(pop)
                    D = np.abs(C * X[j] - X[i])
                    new = X[j] - A * D
            else:
                D = np.abs(gbest_x - X[i])
                new = D * np.exp(b * l) * np.cos(2 * np.pi * l) + gbest_x
            X[i] = np.clip(new, 0, 1)
        fit = np.array([eval_fn(x) for x in X])
        g = int(np.argmin(fit))
        if fit[g] < gbest_f:
            gbest_f, gbest_x = float(fit[g]), X[g].copy()
        hist.append(gbest_f)
    return {"history": hist, "best_x": gbest_x, "best_f": gbest_f, "time": time.time() - t0, "evals": (iters + 1) * pop}


def run_ssa(eval_fn: Callable, dim: int, pop: int, iters: int, seed: int, variant: str = "base") -> Dict:
    """麻雀搜索算法；variant ∈ {base, TO, AW, MISSA} 控制开启的改进策略。"""
    rng = np.random.RandomState(seed)
    t0 = time.time()
    use_tent = variant in ("TO", "AW", "MISSA")
    use_aw = variant in ("AW", "MISSA")
    use_mut = variant == "MISSA"
    n_eval = 0

    if use_tent:
        X = _tent(rng, pop, dim)
        X_opp = 1.0 - X
        fit = np.array([eval_fn(x) for x in X])
        fit_opp = np.array([eval_fn(x) for x in X_opp])
        n_eval += 2 * pop
        allX, allF = np.vstack([X, X_opp]), np.concatenate([fit, fit_opp])
        order = np.argsort(allF)[:pop]
        X, fit = allX[order].copy(), allF[order].copy()
    else:
        X = rng.uniform(0, 1, (pop, dim))
        fit = np.array([eval_fn(x) for x in X])
        n_eval += pop

    g = int(np.argmin(fit))
    best_x, best_f = X[g].copy(), float(fit[g])
    hist = [best_f]
    PD = max(1, int(0.2 * pop))   # 发现者数量
    SD = max(1, int(0.1 * pop))   # 警戒者数量
    ST = 0.8

    for t in range(iters):
        order = np.argsort(fit)
        X, fit = X[order], fit[order]
        if fit[0] < best_f:
            best_f, best_x = float(fit[0]), X[0].copy()
        worst_x, worst_f = X[-1].copy(), float(fit[-1])
        w = 1.0 - 0.6 * (t / iters) ** 2 if use_aw else 1.0
        R2 = rng.rand()
        newX = X.copy()

        # 发现者位置更新（use_aw 时以自适应权重 w 缩放更新幅度）
        for i in range(PD):
            if R2 < ST:
                alpha = rng.rand()
                target = X[i] * np.exp(-i / (alpha * iters + 1e-12))
                newX[i] = X[i] + w * (target - X[i])
            else:
                newX[i] = X[i] + w * rng.randn(dim)

        # 跟随者位置更新（use_aw 时按自适应权重 w 收缩趋向最优个体的步长）
        for i in range(PD, pop):
            if i >= pop // 2:
                newX[i] = rng.randn(dim) * np.exp((worst_x - X[i]) / ((i + 1) ** 2))
            else:
                A = rng.choice([-1.0, 1.0], size=(1, dim))
                A_pinv = A.T @ np.linalg.inv(A @ A.T + 1e-12)
                c = float(A_pinv.sum())  # A^+·L 为标量随机步长系数
                newX[i] = best_x + w * c * np.abs(X[i] - best_x)

        # 警戒者位置更新
        for _ in range(SD):
            idx = rng.randint(pop)
            if fit[idx] > best_f:
                newX[idx] = best_x + rng.randn() * np.abs(X[idx] - best_x)
            else:
                K = rng.uniform(-1, 1)
                newX[idx] = X[idx] + K * np.abs(X[idx] - worst_x) / ((fit[idx] - worst_f) + 1e-8)

        X = np.clip(newX, 0, 1)
        fit = np.array([eval_fn(x) for x in X])
        n_eval += pop

        # 自适应 t 分布变异 + 贪婪选择：以当前最优个体为基向量生成 10 个重尾扰动个体，依次贪婪替换种群中的最差个体
        if use_mut:
            df = 1 + t  # 自由度随迭代增大：前期近似柯西分布，后期近似高斯分布
            scale = 0.15 * (1.0 - 0.5 * t / iters)
            for _ in range(10):
                mask_d = rng.rand(dim) < 0.20  # 随机选择部分维度施加扰动
                if not mask_d.any():
                    mask_d[rng.randint(dim)] = True
                mut = np.clip(best_x + scale * rng.standard_t(df, size=dim) * mask_d, 0, 1)
                f_mut = eval_fn(mut)
                n_eval += 1
                wi = int(np.argmax(fit))
                if f_mut < fit[wi]:
                    X[wi], fit[wi] = mut, f_mut
                    if f_mut < best_f:
                        best_f, best_x = float(f_mut), mut.copy()

        if fit.min() < best_f:
            g = int(np.argmin(fit))
            best_f, best_x = float(fit[g]), X[g].copy()
        hist.append(best_f)

    return {"history": hist, "best_x": best_x, "best_f": best_f, "time": time.time() - t0, "evals": n_eval}


ALGORITHMS = {
    "PSO": lambda fn, dim, pop, iters, seed: run_pso(fn, dim, pop, iters, seed),
    "GWO": lambda fn, dim, pop, iters, seed: run_gwo(fn, dim, pop, iters, seed),
    "WOA": lambda fn, dim, pop, iters, seed: run_woa(fn, dim, pop, iters, seed),
    "SSA": lambda fn, dim, pop, iters, seed: run_ssa(fn, dim, pop, iters, seed, "base"),
    "SSA-TO": lambda fn, dim, pop, iters, seed: run_ssa(fn, dim, pop, iters, seed, "TO"),
    "SSA-AW": lambda fn, dim, pop, iters, seed: run_ssa(fn, dim, pop, iters, seed, "AW"),
    "MISSA": lambda fn, dim, pop, iters, seed: run_ssa(fn, dim, pop, iters, seed, "MISSA"),
}
