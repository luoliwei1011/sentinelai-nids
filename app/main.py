# -*- coding: utf-8 -*-
"""SentinelAI 后端服务（FastAPI）。

提供：总览数据、单条流量检测（含 TreeSHAP 解释）、样本填充、批量检测与结果导出。
启动：python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import io
import json
import os
import time
import uuid

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.data import ATTACK_TO_CLASS, BASE_DIR, CLASS_NAMES, RAW_FEATURES, _read_file, transform

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "app", "static")
DATA_DIR = os.path.join(BASE_DIR, "data")

app = FastAPI(title="SentinelAI · 智能网络入侵检测平台", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

BUNDLE = None
EXPERIMENTS = None
TEST_DF = None
BATCH_STORE = {}

RISK_TEXT = {
    "Normal": ("低风险", "未发现明显攻击特征，建议保持常规监测。"),
    "DoS": ("高风险", "疑似拒绝服务攻击：建议核查目的主机连接数与 SYN/REJ 错误率，必要时启用限流与黑洞路由。"),
    "Probe": ("中风险", "疑似扫描探测行为：建议核查源地址的端口/主机扫描记录，并联动防火墙封禁。"),
    "R2L": ("高风险", "疑似远程未授权访问：建议排查登录失败次数、敏感文件访问与 guest 登录行为，核查账号安全。"),
    "U2R": ("极高危", "疑似权限提升攻击：建议立即隔离主机，排查 root shell、su 尝试与文件创建等提权痕迹。"),
}


def _load():
    global BUNDLE, EXPERIMENTS, TEST_DF
    if BUNDLE is None:
        BUNDLE = joblib.load(os.path.join(MODELS_DIR, "missa_lightgbm.joblib"))
    if EXPERIMENTS is None:
        with open(os.path.join(RESULTS_DIR, "experiments.json"), encoding="utf-8") as f:
            EXPERIMENTS = json.load(f)
    if TEST_DF is None:
        TEST_DF = _read_file(os.path.join(DATA_DIR, "KDDTest+.txt"))


@app.on_event("startup")
def _startup():
    try:
        _load()
    except Exception as e:  # 允许在模型尚未训练时启动静态页面
        print("[warn] model not loaded:", e)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": BUNDLE is not None}


@app.get("/api/overview")
def overview():
    _load()
    exp = dict(EXPERIMENTS)
    exp["categories"] = BUNDLE["encoder"]["categories"]
    gh_file = os.path.join(RESULTS_DIR, "meta.json")
    if os.path.exists(gh_file):
        exp.update(json.load(open(gh_file, encoding="utf-8")))
    return JSONResponse(exp)


@app.get("/api/samples")
def samples(label: str = "Normal"):
    """从 KDDTest+ 中随机取一条指定类别的原始样本，用于前端演示填充。"""
    _load()
    rng = np.random.RandomState(int(time.time() * 1000) % (2 ** 31))
    pool = TEST_DF[TEST_DF["cls"] == label]
    if len(pool) == 0:
        pool = TEST_DF
    row = pool.iloc[int(rng.randint(len(pool)))]
    feats = {}
    for f in RAW_FEATURES:
        v = row[f]
        if f in ("protocol_type", "service", "flag"):
            feats[f] = str(v)
        else:
            fv = float(v)
            feats[f] = int(fv) if fv.is_integer() else fv
    return {"sample": {"features": feats, "true_label": str(row["cls"]), "attack_name": str(row["label"])}}


def _raw_to_encoded(features: dict) -> np.ndarray:
    enc = BUNDLE["encoder"]
    df = pd.DataFrame([{f: features.get(f, 0) for f in RAW_FEATURES}])
    return transform(df, enc)


def _predict_encoded(X_enc: np.ndarray):
    clf = BUNDLE["model"]
    cols = BUNDLE["selected_cols"]
    Xs = X_enc[:, cols]
    proba = clf.predict_proba(Xs)
    pred = proba.argmax(axis=1)
    return pred, proba, Xs


@app.post("/api/predict")
def predict(payload: dict = Body(...)):
    _load()
    feats = payload.get("features", {})
    try:
        X_enc = _raw_to_encoded(feats)
        pred, proba, Xs = _predict_encoded(X_enc)
    except Exception as e:
        return JSONResponse({"error": f"特征解析失败：{e}"}, status_code=400)
    p = int(pred[0])
    label = CLASS_NAMES[p]
    risk, advice = RISK_TEXT[label]

    # TreeSHAP：按原始特征聚合贡献
    contrib = np.asarray(BUNDLE["model"].predict(Xs, pred_contrib=True))
    if contrib.ndim == 3:
        vec = contrib[0, p, :-1]
    else:
        vec = contrib[0, :-1]
    enc = BUNDLE["encoder"]
    sel_raw = BUNDLE["selected_raw"]
    raw_groups = enc["raw_groups"]
    raw_val = {f: 0.0 for f in sel_raw}
    ci = 0
    for f in RAW_FEATURES:
        if f not in raw_val:
            continue
        n = len(raw_groups[RAW_FEATURES.index(f)])
        raw_val[f] = float(np.sum(vec[ci:ci + n]))
        ci += n
    contribs = sorted(raw_val.items(), key=lambda kv: -abs(kv[1]))[:10]
    return {
        "pred": p, "label": label,
        "proba": [float(x) for x in proba[0]],
        "confidence": float(proba[0][p]),
        "risk": risk, "advice": advice,
        "contributions": [{"name": k, "value": round(v, 5)} for k, v in contribs],
    }


def _batch_predict(df: pd.DataFrame, with_label: bool = False):
    enc = BUNDLE["encoder"]
    X_enc = transform(df, enc)
    pred, proba, _ = _predict_encoded(X_enc)
    rows = []
    for i in range(len(df)):
        p = int(pred[i])
        r = {"id": i + 1, "pred": CLASS_NAMES[p], "confidence": round(float(proba[i][p]), 4),
             "risk": RISK_TEXT[CLASS_NAMES[p]][0]}
        if with_label and "cls" in df.columns:
            r["true_label"] = str(df["cls"].iloc[i])
        rows.append(r)
    counts = {c: int(sum(1 for r in rows if r["pred"] == c)) for c in CLASS_NAMES}
    attack_count = int(sum(1 for r in rows if r["pred"] != "Normal"))
    high_risk = int(sum(1 for r in rows if r["pred"] in ("R2L", "U2R")))
    return {
        "total": len(rows), "counts": counts, "attack_count": attack_count,
        "attack_ratio": attack_count / max(1, len(rows)), "high_risk_count": high_risk, "rows": rows,
    }


@app.post("/api/batch")
def batch_test(payload: dict = Body(...)):
    _load()
    n = int(payload.get("use_test", 300))
    df = TEST_DF.sample(n=min(n, len(TEST_DF)), random_state=int(payload.get("seed", 42))).reset_index(drop=True)
    res = _batch_predict(df, with_label=True)
    bid = uuid.uuid4().hex[:10]
    BATCH_STORE[bid] = res
    res["download_id"] = bid
    return res


@app.post("/api/batch/file")
async def batch_file(file: UploadFile = File(...)):
    _load()
    try:
        raw = await file.read()
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        return JSONResponse({"error": f"CSV 解析失败：{e}"}, status_code=400)
    df.columns = [c.strip() for c in df.columns]
    missing = [f for f in RAW_FEATURES if f not in df.columns]
    if missing:
        return JSONResponse({"error": "CSV 缺少必要字段：" + ", ".join(missing[:8]) + (" 等" if len(missing) > 8 else "")}, status_code=400)
    if len(df) > 20000:
        df = df.head(20000)
    df = df[RAW_FEATURES].copy()
    for f in ("protocol_type", "service", "flag"):
        df[f] = df[f].astype(str)
    res = _batch_predict(df, with_label=False)
    bid = uuid.uuid4().hex[:10]
    BATCH_STORE[bid] = res
    res["download_id"] = bid
    return res


@app.get("/api/batch/download/{bid}")
def batch_download(bid: str):
    res = BATCH_STORE.get(bid)
    if not res:
        return JSONResponse({"error": "结果已过期"}, status_code=404)
    out = pd.DataFrame(res["rows"]).rename(columns={"id": "序号", "pred": "预测类别", "confidence": "置信度", "risk": "风险等级", "true_label": "真实标签"})
    buf = io.StringIO()
    out.to_csv(buf, index=False, encoding="utf-8-sig")
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=sentinelai_batch_{bid}.csv"})
