# -*- coding: utf-8 -*-
"""一键复现实验流程：数据下载 → 预处理 → MISSA 联合优化 → 训练评估 → 论文插图。

用法：python reproduce.py [--fast]
  --fast  使用较小的种群与迭代次数快速跑通流程（结果仅用于功能验证）
"""
import argparse
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, env=None):
    print("\n>>>", " ".join(cmd), flush=True)
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.check_call(cmd, cwd=BASE, env=e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    py = sys.executable
    run([py, "src/download_data.py"])
    run([py, "src/data.py"])
    pop, iters, workers = (8, 5, 4) if args.fast else (20, 30, 7)
    run([py, "-u", "-m", "src.optimize", "--workers", str(workers), "--pop", str(pop), "--iters", str(iters), "--jobs", "2"],
        env={"LGB_JOBS": "2"})
    run([py, "src/train_eval.py"], env={"LGB_JOBS": "12"})
    run([py, "paper/make_figs.py"])
    print("\n全部流程完成。启动系统：python -m uvicorn app.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
