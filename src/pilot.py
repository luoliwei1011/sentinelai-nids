# -*- coding: utf-8 -*-
"""小规模预实验：快速比较各算法在适应度函数上的表现，用于确定最终实验配置。

用法：python -m src.pilot [--workers 12] [--pop 12] [--iters 15] [--seeds 3]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_FILE = os.path.join(BASE_DIR, "results", "pilot.json")

_G = {}


def _init_worker(n_jobs: int):
    from src.data import load_dataset
    from src.problem import Fitness, make_fitness_data
    Xtr, ytr, _, _, enc, _ = load_dataset()
    Xf, yf = make_fitness_data(Xtr, ytr)
    _G["f"] = Fitness(Xf, yf, enc["raw_groups"], n_jobs=n_jobs)


def _run_one(task):
    from src.problem import DIM
    from src.optimizers import ALGORITHMS
    name, seed, pop, iters = task
    res = ALGORITHMS[name](_G["f"], DIM, pop, iters, seed)
    return name, seed, float(res["best_f"]), float(res["time"]), int(res["evals"]), res["history"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--start-seed", type=int, default=1, help="起始随机种子，便于续跑已有预实验")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=str, default=OUT_FILE)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tasks = []
    for name in ["PSO", "GWO", "WOA", "SSA", "SSA-TO", "SSA-AW", "MISSA"]:
        for seed in range(args.start_seed, args.start_seed + args.seeds):
            tasks.append((name, seed, args.pop, args.iters))
    print(f"pilot runs={len(tasks)} pop={args.pop} iters={args.iters}", flush=True)
    out = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.jobs,)) as ex:
        futs = {ex.submit(_run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            name, seed, bf, tm, ev, hist = fut.result()
            out[f"{name}_s{seed}"] = {"algo": name, "seed": seed, "best_f": bf, "time": tm,
                                      "evals": ev, "history": [float(h) for h in hist]}
            print(f"[{time.time()-t0:6.1f}s] {name} s{seed} best_f={bf:.4f} t={tm:.0f}s evals={ev}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print("PILOT DONE", flush=True)


if __name__ == "__main__":
    main()
