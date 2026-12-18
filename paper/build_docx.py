# -*- coding: utf-8 -*-
"""生成课程论文 docx：复制模板封面 → 填写封面 → 清空示例正文 → 写入论文正文、公式、图表。

基于 python-docx 实现（纯本地 OOXML 操作，不依赖外部编辑器服务）。
用法：python paper/build_docx.py [输出路径]
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.content import blocks  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(BASE, "paper")
FORMULA_DIR = os.path.join(PAPER_DIR, "formulas")
TEMPLATE = r"C:\Users\37869\Desktop\2 期末课程论文模版(2).docx"
DEFAULT_OUT = os.path.join(PAPER_DIR, "课程论文.docx")

os.makedirs(FORMULA_DIR, exist_ok=True)

CN_BODY = "宋体"
CN_HEAD = "黑体"
EN_BODY = "Times New Roman"


# ------------------------------------------------------------------ 公式渲染
def _render_line(latex, fontsize=11.5):
    """渲染单行 LaTeX 公式为 RGBA 图片。"""
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${latex}$", fontsize=fontsize, color="black", va="bottom", ha="left")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def _brace_img(width, height):
    """用 Times 字体的左花括号字形拉伸为指定高度。"""
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\times.ttf", 320)
    tmp = Image.new("RGBA", (800, 1200), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    d.text((100, 100), "{", font=font, fill=(0, 0, 0, 255))
    bb = tmp.getbbox()
    g = tmp.crop(bb)
    return g.resize((max(1, width), max(1, height)), Image.LANCZOS)


def _render(latex_lines, path, fontsize=11.5, brace=False):
    imgs = [_render_line(ln, fontsize) for ln in latex_lines]
    if len(imgs) == 1 and not brace:
        imgs[0].save(path)
        return
    gap = int(0.30 * max(im.height for im in imgs))
    total_h = sum(im.height for im in imgs) + gap * (len(imgs) - 1)
    max_w = max(im.width for im in imgs)
    brace_w = int(total_h * 0.30) if brace else 0
    pad = int(total_h * 0.10) if brace else 0
    canvas = Image.new("RGBA", (brace_w + pad + max_w, total_h), (255, 255, 255, 0))
    if brace:
        b = _brace_img(brace_w, int(total_h * 1.04))
        canvas.alpha_composite(b, (0, max(0, (total_h - b.height) // 2)))
    y = 0
    for im in imgs:
        canvas.alpha_composite(im, (brace_w + pad, y))
        y += im.height + gap
    canvas.save(path)


def formula_png(latex, idx):
    """latex 可以是字符串（单行）或字符串列表（多行分段函数，自动加左花括号）。"""
    path = os.path.join(FORMULA_DIR, f"f{idx}.png")
    if isinstance(latex, (list, tuple)):
        _render(list(latex), path, brace=True)
    else:
        _render([latex], path)
    return path


# ------------------------------------------------------------------ 段落/文字工具
def set_font(run, size=12, cn=CN_BODY, en=EN_BODY, bold=False, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)
    rFonts.set(qn("w:eastAsia"), cn)
    rFonts.set(qn("w:cs"), en)


def add_para(doc, text="", size=12, cn=CN_BODY, en=EN_BODY, bold=False, align=None,
             first_indent=None, line=1.5, before=0, after=0, left_indent=None, hanging=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    if first_indent is not None:
        pf.first_line_indent = Pt(first_indent)
    if left_indent is not None:
        pf.left_indent = Pt(left_indent)
    if hanging is not None:
        pf.first_line_indent = Pt(-hanging)
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if text:
        r = p.add_run(text)
        set_font(r, size=size, cn=cn, en=en, bold=bold)
    return p


def add_label_para(doc, label, text, size=10.5, cn=CN_BODY, en=EN_BODY, label_cn=CN_HEAD, line=1.4, before=0, after=0, align=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.line_spacing = line
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    r1 = p.add_run(label)
    set_font(r1, size=size, cn=label_cn, en=en, bold=True)
    r2 = p.add_run(text)
    set_font(r2, size=size, cn=cn, en=en, bold=False)
    return p


def add_formula(doc, path, number):
    im = Image.open(path)
    w_px, h_px = im.size
    h_cm = h_px / 300 * 2.54
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing = 1.0
    pf.space_before = Pt(4)
    pf.space_after = Pt(4)
    r = p.add_run()
    r.add_picture(path, height=Cm(min(h_cm, 2.2)))
    r2 = p.add_run(f"      ({number})")
    set_font(r2, size=11)
    return p


def add_figure(doc, path, caption, width_cm):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.line_spacing = 1.0
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)
    r = p.add_run()
    r.add_picture(path, width=Cm(width_cm))
    add_para(doc, caption, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, before=0, after=8)


def _set_cell_border(cell, **kwargs):
    """设置单元格边框，kwargs 形如 top={"val": "single", "sz": 8, "color": "000000"}。"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            for k, v in spec.items():
                el.set(qn(f"w:{k}"), str(v))


def apply_three_line(table):
    """三线表：顶线、底线较粗，表头下细线，其余无边框。"""
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        if edge in ("top", "bottom"):
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "12")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
        borders.append(el)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)
    # 表头行下细线
    hdr = table.rows[0]
    for cell in hdr.cells:
        _set_cell_border(cell, bottom={"val": "single", "sz": 6, "space": 0, "color": "000000"})


def add_table(doc, caption, headers, rows, widths_cm, font_size=9.5, aligns=None):
    cp = add_para(doc, caption, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, before=6, after=3)
    cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    try:
        t.style = "Table Grid"
    except KeyError:
        pass
    data = [headers] + rows
    nrow = len(data)
    for i, row in enumerate(data):
        trPr = t.rows[i]._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(val)
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                if i < nrow - 1:
                    p.paragraph_format.keep_with_next = True
                if aligns and j < len(aligns):
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if aligns[j] == "l" else WD_ALIGN_PARAGRAPH.CENTER
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    set_font(r, size=font_size, bold=(i == 0))
    try:
        apply_three_line(t)
    except Exception as e:
        print("three line warn:", e)
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for col, w in zip(t.columns, widths_cm):
        col.width = Cm(w)
    for row in t.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)
    # 表后留白
    add_para(doc, "", size=6, line=1.0, after=4)
    return t


def _add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    set_font(run, size=9)


# ------------------------------------------------------------------ 封面
def _delete_para(p):
    el = p._element
    el.getparent().remove(el)


def _find_para(doc, prefix, limit=20):
    for p in doc.paragraphs[:limit]:
        if p.text.strip().startswith(prefix):
            return p
    raise ValueError("cover paragraph not found: " + prefix)


def fill_cover(doc, title, github="https://github.com/luoliwei1011/sentinelai-nids", journal="《信息网络安全》（北大核心）"):
    paras = list(doc.paragraphs)
    # 标题
    p3 = paras[3]
    p3.runs[0].text = title
    for r in p3.runs[1:]:
        r.text = ""
    # 删除“（模版格式）”
    for p in list(doc.paragraphs[:8]):
        if "模版格式" in p.text:
            _delete_para(p)
            break
    # 专业 / 姓名 / 学号：保留原下划线空位，供学生填写
    # Github 网址
    p = _find_para(doc, "Github网址")
    p.runs[1].text = github
    for r in p.runs[2:]:
        r.text = ""
    for r in p.runs[:1]:
        r.font.size = Pt(12)
    p.runs[1].font.size = Pt(10.5)
    # 拟投期刊
    p = _find_para(doc, "拟投期刊")
    p.runs[1].text = journal
    for r in p.runs[2:]:
        r.text = ""
    # 提交日期
    p = _find_para(doc, "提交日期")
    rs = p.runs
    rs[1].text = "2026"; rs[2].text = ""; rs[3].text = ""; rs[4].text = ""
    rs[6].text = "12"; rs[7].text = ""; rs[8].text = ""
    rs[10].text = "18"; rs[11].text = ""; rs[12].text = ""; rs[13].text = ""
    # 删除提示语及示例正文（保留前 16 段：P0~P15）
    while len(doc.paragraphs) > 16:
        _delete_para(doc.paragraphs[-1])
    doc.add_page_break()


# ------------------------------------------------------------------ 主体
def build(out_path):
    with open(os.path.join(BASE, "results", "experiments.json"), encoding="utf-8") as f:
        exp = json.load(f)
    shutil.copyfile(TEMPLATE, out_path)
    doc = Document(out_path)
    fill_cover(doc, "基于多策略改进麻雀搜索算法与LightGBM的网络入侵检测方法")

    # 页脚页码
    try:
        _add_page_number_footer(doc.sections[0])
    except Exception as e:
        print("page number warn:", e)

    fcount = 0
    for blk in blocks(exp):
        kind = blk[0]
        if kind == "title":
            add_para(doc, blk[1], size=20, cn=CN_HEAD, en="Arial", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.35, before=2, after=8)
        elif kind == "authors":
            add_para(doc, blk[1], size=12, cn="楷体", align=WD_ALIGN_PARAGRAPH.CENTER, line=1.3, after=2)
        elif kind == "affil":
            add_para(doc, blk[1], size=9, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.25, after=8)
        elif kind == "abstract":
            add_label_para(doc, blk[1], blk[2], size=10.5, line=1.45, after=4, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        elif kind == "keywords":
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.4
            p.paragraph_format.space_after = Pt(2)
            label, rest = blk[1].split("：", 1)
            r1 = p.add_run(label + "："); set_font(r1, size=10.5, cn=CN_HEAD, bold=True)
            r2 = p.add_run(rest); set_font(r2, size=10.5)
        elif kind == "clc":
            add_para(doc, blk[1], size=10.5, line=1.4, after=8)
        elif kind == "entitle":
            add_para(doc, blk[1], size=14, en="Times New Roman", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.3, before=8, after=4)
        elif kind == "enauthors":
            add_para(doc, blk[1], size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.3, after=2)
        elif kind == "enaffil":
            add_para(doc, blk[1], size=9, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.25, after=6)
        elif kind == "enabstract":
            add_label_para(doc, blk[1], blk[2], size=10, en="Times New Roman", label_cn="Times New Roman", line=1.4, after=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        elif kind == "enkeywords":
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.35
            p.paragraph_format.space_after = Pt(10)
            label, rest = blk[1].split(":", 1)
            r1 = p.add_run(label + ":"); set_font(r1, size=10, en="Times New Roman", bold=True)
            r2 = p.add_run(rest); set_font(r2, size=10, en="Times New Roman")
        elif kind == "h1":
            hp = add_para(doc, blk[1], size=14, cn=CN_HEAD, en="Arial", bold=True, line=1.35, before=12, after=4)
            hp.paragraph_format.keep_with_next = True
        elif kind == "h2":
            hp = add_para(doc, blk[1], size=12, cn=CN_HEAD, en="Arial", bold=True, line=1.35, before=7, after=2)
            hp.paragraph_format.keep_with_next = True
        elif kind == "p":
            add_para(doc, blk[1], size=12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=24, line=1.5, after=0)
        elif kind == "formula":
            fcount += 1
            path = formula_png(blk[1], fcount)
            add_formula(doc, path, blk[2])
        elif kind == "figure":
            add_figure(doc, os.path.join(BASE, blk[1]), blk[2], blk[3])
        elif kind == "table":
            add_table(doc, blk[1], blk[2], blk[3], blk[4], blk[5] if len(blk) > 5 else 9.5)
        elif kind == "refs":
            for i, ref in enumerate(blk[1], 1):
                add_para(doc, f"[{i}]　{ref}", size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                         left_indent=24, hanging=24, line=1.18, after=1)
        elif kind == "pagebreak":
            doc.add_page_break()
        else:
            raise ValueError("unknown block: " + kind)

    doc.save(out_path)
    print("saved:", out_path, "formulas:", fcount)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    build(out)
