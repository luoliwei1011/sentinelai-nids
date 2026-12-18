# -*- coding: utf-8 -*-
"""最终模型训练、基线对比、消融实验与可解释性分析。

输出：
  models/missa_lightgbm.joblib   最终模型与预处理配置
  results/experiments.json       前端与论文所需的全部实验结果
"""
from __future__ import annotations

import json
import os
import time

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data import BASE_DIR, CLASS_NAMES, RAW_FEATURES, load_dataset
from src.problem import decode, encode, mask_to_columns

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

N_JOBS = int(os.environ.get("LGB_JOBS", "12"))


def make_lgb(params, n_estimators, seed=0):
    return lgb.LGBMClassifier(
        n_estimators=n_estimators, max_bin=63, n_jobs=N_JOBS, verbose=-1,
        force_col_wise=True, random_state=seed, bagging_freq=1, **params,
    )


def eval_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_p, per_r, per_f1, per_s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    # 二分类视角（攻击 / 正常）的误报率与漏报率
    y_true_bin = (y_true > 0).astype(int)
    y_pred_bin = (y_pred > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "fpr": float(fp / (fp + tn)), "fnr": float(fn / (fn + tp)),
        "per_class": [
            {"class": CLASS_NAMES[i], "precision": float(per_p[i]), "recall": float(per_r[i]),
             "f1": float(per_f1[i]), "support": int(per_s[i])}
            for i in range(len(CLASS_NAMES))
        ],
        "confusion_matrix": cm.astype(int).tolist(),
    }


def fit_final(X, y, params, seed=0, max_rounds=600):
    """先用 90/10 划分早停确定树的数量，再在全量训练集上重训最终模型。"""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    # 分层 10% 验证集
    val_idx = []
    for c in np.unique(y):
        pool = idx[y == c]
        val_idx.append(rng.choice(pool, max(1, int(0.1 * len(pool))), replace=False))
    val_idx = np.concatenate(val_idx)
    tr_mask = np.ones(len(y), dtype=bool)
    tr_mask[val_idx] = False
    t0 = time.time()
    m = make_lgb(params, max_rounds, seed)
    m.fit(X[tr_mask], y[tr_mask], eval_set=[(X[val_idx], y[val_idx])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iter = int(m.best_iteration_ or max_rounds)
    clf = make_lgb(params, best_iter, seed)
    clf.fit(X, y)
    return clf, best_iter, time.time() - t0


def infer_latency_ms(model, X, n=2000):
    Xs = X[:n]
    fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
    fn(Xs[:50])
    t0 = time.time()
    fn(Xs)
    return (time.time() - t0) * 1000 / len(Xs)


def aggregate_runs(runs):
    """按算法聚合多次运行结果：均值收敛曲线、最优适应度统计。"""
    algos = ["PSO", "GWO", "WOA", "SSA", "MISSA", "SSA-TO", "SSA-AW"]
    comp, curves = [], {}
    for a in algos:
        rs = [v for v in runs.values() if v["algo"] == a]
        if not rs:
            continue
        rs.sort(key=lambda r: r["seed"])
        bests = np.array([r["best_f"] for r in rs])
        curves[a] = np.mean(np.array([r["history"] for r in rs]), axis=0).tolist()
        comp.append({
            "algo": a, "runs": len(rs), "mean": float(bests.mean()), "std": float(bests.std(ddof=1)) if len(bests) > 1 else 0.0,
            "best": float(bests.min()), "time": float(np.mean([r["time"] for r in rs])),
            "evals": int(np.mean([r["evals"] for r in rs])), "bests": bests.tolist(),
        })
    return comp, curves


def main():
    Xtr, ytr, Xte, yte, enc, stats = load_dataset()
    runs = json.load(open(os.path.join(RESULTS_DIR, "opt_runs.json"), encoding="utf-8"))
    comp, curves = aggregate_runs(runs)

    # ---- 最优个体 ----
    missa_runs = sorted([r for r in runs.values() if r["algo"] == "MISSA"], key=lambda r: r["best_f"])
    best_run = missa_runs[0]
    best_x = np.array(best_run["best_x"])
    mask, params = decode(best_x)
    sel_raw = [f for f, m in zip(RAW_FEATURES, mask) if m]
    sel_cols = mask_to_columns(mask, enc["raw_groups"])
    print("best MISSA run seed=%d fitness=%.4f, selected raw features=%d, encoded cols=%d" % (best_run["seed"], best_run["best_f"], len(sel_raw), len(sel_cols)))
    print("params:", params)

    # ---- 最终模型 ----
    Xtr_s, Xte_s = Xtr[:, sel_cols], Xte[:, sel_cols]
    clf, best_iter, train_time = fit_final(Xtr_s, ytr, params, seed=0)
    pred = clf.predict(Xte_s)
    final_metrics = eval_metrics(yte, pred)
    final_metrics.update({"train_time": train_time, "best_iter": best_iter, "infer_ms": infer_latency_ms(clf, Xte_s)})
    print("MISSA-LightGBM test: acc=%.4f macroF1=%.4f fpr=%.4f fnr=%.4f" % (final_metrics["accuracy"], final_metrics["macro_f1"], final_metrics["fpr"], final_metrics["fnr"]))

    # ---- 基线模型 ----
    baselines = []
    # 决策树
    t0 = time.time()
    dt = DecisionTreeClassifier(random_state=0)
    dt.fit(Xtr, ytr)
    p = dt.predict(Xte)
    m = eval_metrics(yte, p); m.update({"name": "决策树", "train_time": time.time() - t0, "infer_ms": infer_latency_ms(dt, Xte)})
    baselines.append(m); print("DT", m["accuracy"], m["macro_f1"])
    # 朴素贝叶斯（对连续特征做标准化，避免大尺度特征主导高斯似然）
    t0 = time.time()
    scaler = StandardScaler().fit(Xtr)
    nb = GaussianNB()
    nb.fit(scaler.transform(Xtr), ytr)
    p = nb.predict(scaler.transform(Xte))
    m = eval_metrics(yte, p); m.update({"name": "朴素贝叶斯", "train_time": time.time() - t0, "infer_ms": infer_latency_ms(nb, scaler.transform(Xte))})
    baselines.append(m); print("NB", m["accuracy"], m["macro_f1"])
    # SVM（受二次复杂度限制，在 1.2 万条分层子样本上训练，并使用标准化特征）
    rng = np.random.RandomState(0)
    sub = []
    for c in np.unique(ytr):
        pool = np.where(ytr == c)[0]
        sub.append(rng.choice(pool, max(1, int(12000 * len(pool) / len(ytr))), replace=False))
    sub = np.concatenate(sub)
    t0 = time.time()
    scaler_svm = StandardScaler().fit(Xtr[sub])
    svm = SVC(C=10, gamma="scale", cache_size=600, random_state=0)
    svm.fit(scaler_svm.transform(Xtr[sub]), ytr[sub])
    Xte_svm = scaler_svm.transform(Xte)
    p = svm.predict(Xte_svm)
    m = eval_metrics(yte, p); m.update({"name": "SVM", "train_time": time.time() - t0, "infer_ms": infer_latency_ms(svm, Xte_svm), "note": "1.2 万条分层子样本训练"})
    baselines.append(m); print("SVM", m["accuracy"], m["macro_f1"])
    # 随机森林
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=0)
    rf.fit(Xtr, ytr)
    p = rf.predict(Xte)
    m = eval_metrics(yte, p); m.update({"name": "随机森林", "train_time": time.time() - t0, "infer_ms": infer_latency_ms(rf, Xte)})
    baselines.append(m); print("RF", m["accuracy"], m["macro_f1"])
    # LightGBM 默认参数、全特征
    t0 = time.time()
    base_params = {"num_leaves": 31, "min_child_samples": 20, "feature_fraction": 1.0, "bagging_fraction": 1.0,
                   "lambda_l2": 0.0, "learning_rate": 0.1, "class_weight": None}
    base_clf, base_iter, _ = fit_final(Xtr, ytr, base_params, seed=0)
    p = base_clf.predict(Xte)
    m = eval_metrics(yte, p); m.update({"name": "LightGBM（默认）", "train_time": time.time() - t0, "infer_ms": infer_latency_ms(base_clf, Xte), "best_iter": base_iter})
    baselines.append(m); print("LGB default", m["accuracy"], m["macro_f1"])

    final_entry = {k: v for k, v in final_metrics.items()}
    final_entry.update({"name": "MISSA-LightGBM"})
    classifier_comparison = baselines + [final_entry]

    # ---- 消融实验：各算法版本最优个体 → 最终模型 → 测试集 ----
    ablation = []
    desc = {
        "SSA": "原始麻雀搜索算法",
        "SSA-TO": "Tent 混沌映射 + 反向学习初始化",
        "SSA-AW": "TO + 非线性自适应权重",
        "MISSA": "TO + AW + 自适应 t 分布变异",
    }
    for a in ["SSA", "SSA-TO", "SSA-AW", "MISSA"]:
        rs = sorted([r for r in runs.values() if r["algo"] == a], key=lambda r: r["best_f"])
        r = rs[0]
        x = np.array(r["best_x"])
        mk, pr = decode(x)
        cols = mask_to_columns(mk, enc["raw_groups"])
        m_ab, it_ab, _ = fit_final(Xtr[:, cols], ytr, pr, seed=0)
        ev = eval_metrics(yte, m_ab.predict(Xte[:, cols]))
        ablation.append({
            "variant": a, "desc": desc[a], "fitness": float(r["best_f"]), "accuracy": ev["accuracy"],
            "macro_f1": ev["macro_f1"], "n_selected": int(mk.sum()), "n_cols": int(len(cols)),
            "params": pr, "best_iter": it_ab,
        })
        print("ablation", a, "acc=%.4f f1=%.4f nfeat=%d" % (ev["accuracy"], ev["macro_f1"], mk.sum()))

    # ---- 特征重要度（增益）与全局 SHAP ----
    booster = clf.booster_
    gains = booster.feature_importance(importance_type="gain")
    raw_imp = {f: 0.0 for f in sel_raw}
    col_i = 0
    for f, g in zip(RAW_FEATURES, enc["raw_groups"]):
        if not mask[list(RAW_FEATURES).index(f)]:
            continue
        n = len(g)
        raw_imp[f] = float(np.sum(gains[col_i:col_i + n]))
        col_i += n
    imp_sorted = sorted(raw_imp.items(), key=lambda kv: -kv[1])
    total_gain = sum(v for _, v in imp_sorted) or 1.0
    feature_importance = [{"name": k, "importance": round(v, 2), "ratio": round(v / total_gain, 4)} for k, v in imp_sorted]

    # 全局 SHAP：测试集抽样 1000 条，按原始特征聚合 |SHAP|
    rng = np.random.RandomState(1)
    sidx = rng.choice(len(yte), 1000, replace=False)
    contrib = clf.predict(Xte_s[sidx], pred_contrib=True)
    contrib = np.asarray(contrib)
    if contrib.ndim == 3:  # (n, classes, features+1)
        contrib = contrib[:, :, :-1].mean(axis=1)
    else:
        contrib = contrib[:, :-1]
    abs_mean = np.abs(contrib).mean(axis=0)
    raw_shap = {f: 0.0 for f in sel_raw}
    col_i = 0
    for f in RAW_FEATURES:
        if f not in raw_shap:
            continue
        n = len(enc["raw_groups"][RAW_FEATURES.index(f)])
        raw_shap[f] = float(abs_mean[col_i:col_i + n].sum())
        col_i += n
    shap_sorted = sorted(raw_shap.items(), key=lambda kv: -kv[1])
    shap_total = sum(v for _, v in shap_sorted) or 1.0
    shap_global = [{"name": k, "value": round(v / shap_total, 4)} for k, v in shap_sorted]

    # ---- 保存 ----
    exp = {
        "dataset": stats,
        "model": {
            "name": "MISSA-LightGBM",
            **{k: v for k, v in final_metrics.items() if k != "per_class"},
            "per_class": final_metrics["per_class"],
            "params": params,
            "best_iter": best_iter,
            "selected_raw_features": sel_raw,
            "n_selected_raw": len(sel_raw),
            "n_selected_cols": int(len(sel_cols)),
            "best_fitness": float(best_run["best_f"]),
            "opt_seed": int(best_run["seed"]),
        },
        "classifier_comparison": classifier_comparison,
        "optimizer_comparison": comp,
        "convergence": curves,
        "ablation": ablation,
        "feature_importance": feature_importance,
        "shap_global": shap_global,
        "confusion_matrix": final_metrics["confusion_matrix"],
        "class_names": CLASS_NAMES,
        "all_raw_features": RAW_FEATURES,
        "encoder": {"categories": enc["categories"], "feature_names": enc["feature_names"], "raw_groups": enc["raw_groups"]},
    }
    with open(os.path.join(RESULTS_DIR, "experiments.json"), "w", encoding="utf-8") as f:
        json.dump(exp, f, ensure_ascii=False, indent=2)

    bundle = {
        "model": clf, "selected_raw": sel_raw, "selected_cols": sel_cols.tolist(),
        "encoder": enc, "params": params, "class_names": CLASS_NAMES, "raw_features": RAW_FEATURES,
        "metrics": {k: v for k, v in final_metrics.items() if k not in ("per_class", "confusion_matrix")},
    }
    joblib.dump(bundle, os.path.join(MODELS_DIR, "missa_lightgbm.joblib"))
    print("saved experiments.json & model bundle")
    print(json.dumps({k: exp["model"][k] for k in ["accuracy", "macro_f1", "fpr", "fnr", "best_iter", "infer_ms", "train_time", "n_selected_raw", "n_selected_cols"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
