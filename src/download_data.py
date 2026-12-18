# -*- coding: utf-8 -*-
"""下载 NSL-KDD 数据集到 data/ 目录（优先 jsDelivr CDN，失败时回退 GitHub Raw）。"""
import os
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

FILES = ["KDDTrain+.txt", "KDDTest+.txt"]
MIRRORS = [
    "https://cdn.jsdelivr.net/gh/defcom17/NSL_KDD@master/{}",
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/{}",
]

for name in FILES:
    dst = os.path.join(DATA, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        print("exists:", dst)
        continue
    ok = False
    for m in MIRRORS:
        try:
            print("downloading", m.format(name))
            urllib.request.urlretrieve(m.format(name), dst)
            ok = True
            break
        except Exception as e:
            print("  failed:", e)
    if not ok:
        raise SystemExit("下载失败，请手动下载 " + name + " 放入 data/ 目录")
print("data ready")
