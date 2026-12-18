# -*- coding: utf-8 -*-
"""群智能优化实验：多算法对比 + 消融实验，结果写入 results/opt_runs.json。

用法：python -m src.optimize [--workers 6] [--pop 20] [--iters 30]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RUNS_FILE = os.path.join(RESULTS_DIR, "opt_runs.json")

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
    res["best_x"] = np.asarray(res["best_x"]).tolist()
    res["history"] = [float(h) for h in res["history"]]
    return name, seed, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=3, help="LightGBM threads per worker")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = {}
    if os.path.exists(RUNS_FILE):
        with open(RUNS_FILE, "r", encoding="utf-8") as f:
            done = json.load(f)

    tasks = []
    for name in ["PSO", "GWO", "WOA", "SSA", "MISSA"]:
        for seed in range(1, 6):
            tasks.append((name, seed, args.pop, args.iters))
    for name in ["SSA-TO", "SSA-AW"]:
        for seed in range(1, 4):
            tasks.append((name, seed, args.pop, args.iters))
    tasks = [t for t in tasks if f"{t[0]}_s{t[1]}" not in done]
    print(f"total runs={len(tasks)} (already done: {len(done)})", flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.jobs,)) as ex:
        futs = {ex.submit(_run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            name, seed, res = fut.result()
            done[f"{name}_s{seed}"] = {
                "algo": name, "seed": seed, "pop": args.pop, "iters": args.iters,
                "history": res["history"], "best_f": float(res["best_f"]),
                "best_x": res["best_x"], "time": float(res["time"]), "evals": int(res["evals"]),
            }
            with open(RUNS_FILE, "w", encoding="utf-8") as f:
                json.dump(done, f, ensure_ascii=False)
            print(f"[{time.time()-t0:6.1f}s] {name} seed={seed} best_f={res['best_f']:.4f} "
                  f"time={res['time']:.0f}s evals={res['evals']}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
