# -*- coding: utf-8 -*-
"""NSL-KDD 数据加载与预处理。

将 41 维原始特征编码为 122 维数值特征（3 个类别型特征独热编码），
攻击标签按 DoS / Probe / R2L / U2R 四大类归并为 5 分类任务。
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

RAW_FEATURES: List[str] = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerr_rate", "srv_rerr_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerr_rate", "dst_host_srv_rerr_rate",
]
CAT_FEATURES: List[str] = ["protocol_type", "service", "flag"]

CLASS_NAMES: List[str] = ["Normal", "DoS", "Probe", "R2L", "U2R"]

ATTACK_TO_CLASS: Dict[str, str] = {}
for _a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
           "udpstorm", "processtable", "mailbomb"]:
    ATTACK_TO_CLASS[_a] = "DoS"
for _a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]:
    ATTACK_TO_CLASS[_a] = "Probe"
for _a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
           "warezclient", "warezmaster", "xlock", "xsnoop", "snmpguess",
           "snmpgetattack", "httptunnel", "named", "sendmail"]:
    ATTACK_TO_CLASS[_a] = "R2L"
for _a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "ps", "xterm", "sqlattack"]:
    ATTACK_TO_CLASS[_a] = "U2R"


def _read_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=RAW_FEATURES + ["label", "difficulty"])
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"] != ""].reset_index(drop=True)
    df["cls"] = df["label"].map(lambda x: "Normal" if x == "normal" else ATTACK_TO_CLASS.get(x, "R2L"))
    df["y"] = df["cls"].map({c: i for i, c in enumerate(CLASS_NAMES)}).astype(np.int8)
    return df


def build_encoder(train_df: pd.DataFrame) -> Dict:
    """基于训练集构建独热编码器（类别字典 + 原始特征到编码列的映射）。"""
    categories = {c: sorted(train_df[c].astype(str).unique().tolist()) for c in CAT_FEATURES}
    feature_names: List[str] = []
    raw_groups: List[List[int]] = []
    col = 0
    for f in RAW_FEATURES:
        if f in categories:
            idxs = []
            for v in categories[f]:
                feature_names.append(f"{f}={v}")
                idxs.append(col)
                col += 1
            raw_groups.append(idxs)
        else:
            feature_names.append(f)
            raw_groups.append([col])
            col += 1
    return {"categories": categories, "feature_names": feature_names, "raw_groups": raw_groups}


def transform(df: pd.DataFrame, encoder: Dict) -> np.ndarray:
    """将原始 DataFrame 编码为 122 维 float32 矩阵。"""
    n = len(df)
    out = np.zeros((n, len(encoder["feature_names"])), dtype=np.float32)
    raw_groups = encoder["raw_groups"]
    col = 0
    for f, idxs in zip(RAW_FEATURES, raw_groups):
        if f in encoder["categories"]:
            cats = encoder["categories"][f]
            vals = df[f].astype(str).values
            for j, v in enumerate(cats):
                out[:, col + j] = (vals == v).astype(np.float32)
            col += len(cats)
        else:
            out[:, col] = pd.to_numeric(df[f], errors="coerce").fillna(0).values.astype(np.float32)
            col += 1
    return out


def load_dataset(force: bool = False):
    """加载并缓存处理后的数据，返回 (X_train, y_train, X_test, y_test, encoder, stats)。"""
    cache = os.path.join(DATA_DIR, "processed.joblib")
    if os.path.exists(cache) and not force:
        return joblib.load(cache)
    train_df = _read_file(os.path.join(DATA_DIR, "KDDTrain+.txt"))
    test_df = _read_file(os.path.join(DATA_DIR, "KDDTest+.txt"))
    encoder = build_encoder(train_df)
    X_train = transform(train_df, encoder)
    X_test = transform(test_df, encoder)
    y_train = train_df["y"].values.astype(np.int64)
    y_test = test_df["y"].values.astype(np.int64)

    def _dist(y):
        return {CLASS_NAMES[i]: int((y == i).sum()) for i in range(len(CLASS_NAMES))}

    stats = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_raw_features": len(RAW_FEATURES),
        "n_encoded_features": len(encoder["feature_names"]),
        "train_dist": _dist(y_train),
        "test_dist": _dist(y_test),
        "train_attack_labels": int((y_train > 0).sum()),
        "test_attack_labels": int((y_test > 0).sum()),
        "n_attack_types": int(train_df.loc[train_df["label"] != "normal", "label"].nunique()),
        "test_n_attack_types": int(test_df.loc[test_df["label"] != "normal", "label"].nunique()),
    }
    payload = (X_train, y_train, X_test, y_test, encoder, stats)
    joblib.dump(payload, cache)
    with open(os.path.join(DATA_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return payload


if __name__ == "__main__":
    Xtr, ytr, Xte, yte, enc, stats = load_dataset(force=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("X_train", Xtr.shape, Xtr.dtype, "X_test", Xte.shape)
