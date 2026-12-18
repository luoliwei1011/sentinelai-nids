# -*- coding: utf-8 -*-
"""优化问题定义：特征子集 + LightGBM 超参数的联合编码、解码与适应度评估。"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.data import RAW_FEATURES

# 个体编码：41 个特征位 + 6 个超参数 + 1 个类别权重位 = 48 维，全部归一化到 [0, 1]
N_FEAT = len(RAW_FEATURES)
DIM = N_FEAT + 7
MIN_FEATURES = 8
FITNESS_FRAC_PENALTY = 0.02

N_JOBS = int(os.environ.get("LGB_JOBS", "4"))
FIT_TREES = 70


def decode(x: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """将 [0,1]^DIM 的个体解码为 (特征掩码, LightGBM 参数字典)。"""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    mask = x[:N_FEAT] > 0.5
    if mask.sum() < MIN_FEATURES:  # 修复：至少保留 MIN_FEATURES 个特征
        order = np.argsort(-x[:N_FEAT])
        mask = np.zeros(N_FEAT, dtype=bool)
        mask[order[:MIN_FEATURES]] = True
    hp = x[N_FEAT:]
    params = {
        "num_leaves": int(round(8 + hp[0] * 56)),            # [8, 64]
        "min_child_samples": int(round(5 + hp[1] * 75)),      # [5, 80]
        "feature_fraction": float(0.5 + 0.5 * hp[2]),         # [0.5, 1.0]
        "bagging_fraction": float(0.6 + 0.4 * hp[3]),         # [0.6, 1.0]
        "lambda_l2": float(10 ** (-3 + 4 * hp[4])),           # [1e-3, 10]
        "learning_rate": float(0.02 + 0.18 * hp[5]),          # [0.02, 0.20]
        "class_weight": "balanced" if hp[6] > 0.5 else None,
    }
    return mask, params


def encode(mask: np.ndarray, params: Dict) -> np.ndarray:
    """decode 的逆过程（用于保存最优个体）。"""
    x = np.zeros(DIM)
    x[:N_FEAT] = mask.astype(float)
    hp = np.zeros(7)
    hp[0] = (params["num_leaves"] - 8) / 56
    hp[1] = (params["min_child_samples"] - 5) / 75
    hp[2] = (params["feature_fraction"] - 0.5) / 0.5
    hp[3] = (params["bagging_fraction"] - 0.6) / 0.4
    hp[4] = (np.log10(params["lambda_l2"]) + 3) / 4
    hp[5] = (params["learning_rate"] - 0.02) / 0.18
    hp[6] = 1.0 if params.get("class_weight") == "balanced" else 0.0
    x[N_FEAT:] = np.clip(hp, 0, 1)
    return x


def mask_to_columns(mask: np.ndarray, raw_groups: List[List[int]]) -> np.ndarray:
    cols = []
    for keep, g in zip(mask, raw_groups):
        if keep:
            cols.extend(g)
    return np.array(cols, dtype=np.int64)


def make_fitness_data(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """类别感知的适应度子集：保留全部 U2R，上采样 R2L/Probe，控制 Normal/DoS 规模。"""
    rng = np.random.RandomState(seed)
    quota = {0: 10498, 1: 7000, 2: 1850, 3: 600, 4: 52}
    idx = []
    for c, q in quota.items():
        pool = np.where(y == c)[0]
        take = min(q, len(pool))
        idx.append(rng.choice(pool, take, replace=False))
    idx = np.concatenate(idx)
    rng.shuffle(idx)
    return X[idx], y[idx]


class Fitness:
    """适应度函数：固定分层留出集上的宏平均 F1 与特征规模惩罚，带缓存。

    留出集由类别感知子集（保留全部 U2R，控制 Normal/DoS 规模）按类别分层
    划分为 10,000 训练 / 10,000 验证，所有算法在同一划分上评估以保证公平。
    缓存键由解码后的特征掩码与超参数组成，解码结果相同的个体直接命中缓存。
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, raw_groups: List[List[int]], n_jobs: int = N_JOBS):
        self.X = X
        self.y = y
        self.raw_groups = raw_groups
        self.n_jobs = n_jobs
        self.cache: Dict[str, float] = {}
        self.n_eval = 0
        self.n_fit = 0
        rng = np.random.RandomState(7)
        tr, va = [], []
        for c in np.unique(y):
            pool = np.where(y == c)[0].copy()
            rng.shuffle(pool)
            h = len(pool) // 2
            tr.extend(pool[:h].tolist())
            va.extend(pool[h:].tolist())
        self.folds = [(np.array(tr), np.array(va))]

    def __call__(self, x: np.ndarray) -> float:
        mask, params = decode(x)
        key = repr((mask.tobytes(), tuple(sorted(params.items()))))
        if key in self.cache:
            return self.cache[key]
        cols = mask_to_columns(mask, self.raw_groups)
        Xs = self.X[:, cols]
        scores = []
        for tr, va in self.folds:
            clf = lgb.LGBMClassifier(
                n_estimators=FIT_TREES, max_bin=63, n_jobs=self.n_jobs, verbose=-1,
                force_col_wise=True, random_state=0, bagging_freq=1, **params,
            )
            clf.fit(Xs[tr], self.y[tr])
            pred = clf.predict(Xs[va])
            scores.append(f1_score(self.y[va], pred, average="macro"))
            self.n_fit += 1
        val = 1.0 - float(np.mean(scores)) + FITNESS_FRAC_PENALTY * (mask.sum() / N_FEAT)
        self.cache[key] = val
        self.n_eval += 1
        return val
