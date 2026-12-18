# -*- coding: utf-8 -*-
"""并行吞吐基准：python -m src.bench <workers> <n_evals>"""
import os
import sys
import time

import numpy as np


def work(seed):
    from src.data import load_dataset
    from src.problem import DIM, Fitness, make_fitness_data
    Xtr, ytr, _, _, enc, _ = load_dataset()
    Xf, yf = make_fitness_data(Xtr, ytr)
    f = Fitness(Xf, yf, enc["raw_groups"], n_jobs=int(os.environ.get("LGB_JOBS", "1")))
    rng = np.random.RandomState(seed)
    t = time.time()
    for _ in range(10):
        f(rng.rand(DIM))
    return time.time() - t


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    w = int(sys.argv[1])
    t = time.time()
    with ProcessPoolExecutor(max_workers=w) as ex:
        r = list(ex.map(work, range(w)))
    wall = time.time() - t
    print("workers=%d jobs=%s wall=%.1fs per_task=%.1fs throughput=%.2f evals/s" % (
        w, os.environ.get("LGB_JOBS", "1"), wall, float(np.mean(r)), w * 10 / wall), flush=True)
