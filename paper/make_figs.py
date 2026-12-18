# -*- coding: utf-8 -*-
"""根据实验结果绘制论文插图（matplotlib，300 dpi）。"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "paper_assets", "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5
plt.rcParams["axes.edgecolor"] = "#94a3b8"
plt.rcParams["axes.linewidth"] = 0.8

ALGO_COLOR = {"PSO": "#f59e0b", "GWO": "#10b981", "WOA": "#ec4899", "SSA": "#3b82f6", "MISSA": "#06b6d4"}
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_exp():
    with open(os.path.join(BASE, "results", "experiments.json"), encoding="utf-8") as f:
        return json.load(f)


def fig_convergence(exp):
    conv = exp["convergence"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for a in ["PSO", "GWO", "WOA", "SSA", "MISSA"]:
        y = conv[a]
        x = list(range(len(y)))
        lw = 2.8 if a == "MISSA" else 1.7
        ax.plot(x, y, label=a, color=ALGO_COLOR[a], linewidth=lw, marker="o" if a == "MISSA" else None,
                markersize=3.5, markevery=3, zorder=5 if a == "MISSA" else 3)
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("最优适应度")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax.legend(frameon=False, ncol=5, loc="upper right", fontsize=9.5)
    ax.set_xlim(0, len(conv["MISSA"]) - 1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig-convergence.png"), dpi=300)
    plt.close(fig)


def fig_classifiers(exp):
    comp = exp["classifier_comparison"]
    names = [c["name"].replace("（默认）", "\n(默认)") for c in comp]
    acc = [c["accuracy"] * 100 for c in comp]
    f1 = [c["macro_f1"] * 100 for c in comp]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    w = 0.36
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy", color="#2563eb")
    b2 = ax.bar(x + w / 2, f1, w, label="Macro-F1", color="#a78bfa")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("指标 / %")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig-classifiers.png"), dpi=300)
    plt.close(fig)


def fig_confusion(exp):
    cm = np.array(exp["confusion_matrix"], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True) * 100
    cmap = LinearSegmentedColormap.from_list("blue", ["#f1f7ff", "#93c5fd", "#2563eb", "#1e3a8a"])
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            v = int(cm[i, j])
            color = "white" if cmn[i, j] > 55 else "#0f172a"
            ax.text(j, i, f"{v:,}\n({cmn[i, j]:.1f}%)", ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("行归一化比例 / %", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig-confusion.png"), dpi=300)
    plt.close(fig)


def fig_importance(exp):
    gain = exp["feature_importance"][:12][::-1]
    shap = exp["shap_global"][:12][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.0))
    ax = axes[0]
    ax.barh([d["name"] for d in gain], [d["ratio"] * 100 for d in gain], color="#2563eb", height=0.62)
    for i, d in enumerate(gain):
        ax.text(d["ratio"] * 100 + 0.3, i, f"{d['ratio'] * 100:.1f}", va="center", fontsize=8)
    ax.set_title("(a) 增益重要度", fontsize=10.5)
    ax.set_xlabel("重要度占比 / %")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5); ax.set_axisbelow(True)

    ax = axes[1]
    ax.barh([d["name"] for d in shap], [d["value"] * 100 for d in shap], color="#7c3aed", height=0.62)
    for i, d in enumerate(shap):
        ax.text(d["value"] * 100 + 0.3, i, f"{d['value'] * 100:.1f}", va="center", fontsize=8)
    ax.set_title("(b) 全局 SHAP 重要性", fontsize=10.5)
    ax.set_xlabel("平均 |SHAP| 占比 / %")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig-importance.png"), dpi=300)
    plt.close(fig)


def fig_shap_case():
    """选取一条被正确识别且置信度最高的 R2L 测试样本，绘制 TreeSHAP 贡献。"""
    import sys
    sys.path.insert(0, BASE)
    from src.data import load_dataset, RAW_FEATURES
    bundle = joblib.load(os.path.join(BASE, "models", "missa_lightgbm.joblib"))
    Xtr, ytr, Xte, yte, enc, _ = load_dataset()
    clf = bundle["model"]
    cols = bundle["selected_cols"]
    proba = clf.predict_proba(Xte[:, cols])
    pred = proba.argmax(axis=1)
    idx_r2l = np.where((yte == 3) & (pred == 3))[0]
    best = idx_r2l[np.argmax(proba[idx_r2l, 3])]
    contrib = np.asarray(clf.predict(Xte[best:best + 1, cols], pred_contrib=True))
    vec = contrib[0, 3, :-1] if contrib.ndim == 3 else contrib[0, :-1]
    raw_val = {}
    ci = 0
    for f in RAW_FEATURES:
        if f not in bundle["selected_raw"]:
            continue
        n = len(enc["raw_groups"][RAW_FEATURES.index(f)])
        raw_val[f] = float(np.sum(vec[ci:ci + n]))
        ci += n
    items = sorted(raw_val.items(), key=lambda kv: -abs(kv[1]))[:8][::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#ef4444" if v > 0 else "#3b82f6" for v in vals]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.barh(names, vals, color=colors, height=0.6)
    ax.axvline(0, color="#334155", linewidth=0.8)
    for i, v in enumerate(vals):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_xlabel("SHAP 值（对 R2L 判定类别的贡献）")
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5); ax.set_axisbelow(True)
    lim = max(abs(min(vals)), abs(max(vals))) * 1.35
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig-shap-case.png"), dpi=300)
    plt.close(fig)
    print("R2L sample idx", int(best), "conf", float(proba[best, 3]))


if __name__ == "__main__":
    exp = load_exp()
    fig_convergence(exp)
    fig_classifiers(exp)
    fig_confusion(exp)
    fig_importance(exp)
    fig_shap_case()
    print("figs done")
