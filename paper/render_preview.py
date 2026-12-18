# -*- coding: utf-8 -*-
"""把 PDF 逐页渲染为 PNG，便于检查排版效果。用法：python paper/render_preview.py paper/xxx.pdf"""
import os
import sys

import pymupdf

pdf = sys.argv[1]
out = os.path.join(os.path.dirname(pdf), "preview")
os.makedirs(out, exist_ok=True)
for f in os.listdir(out):
    if f.endswith(".png"):
        os.remove(os.path.join(out, f))
doc = pymupdf.open(pdf)
for i, page in enumerate(doc):
    pix = page.get_pixmap(dpi=110)
    pix.save(os.path.join(out, f"p{i + 1}.png"))
print("pages:", len(doc), "->", out)
