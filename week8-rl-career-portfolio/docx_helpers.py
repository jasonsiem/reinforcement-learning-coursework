"""Shared python-docx helpers and Word COM PDF export for the Week 8 documents."""
import os
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

ACCENT = RGBColor(0x1F, 0x4E, 0x8C)
GREY = RGBColor(0x55, 0x55, 0x55)
HL = {"new": WD_COLOR_INDEX.YELLOW, "rev": WD_COLOR_INDEX.GRAY_25, None: None}


def new_doc(margin_in=0.9, font="Calibri", size=10.5):
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(margin_in)
        s.top_margin = s.bottom_margin = Inches(margin_in * 0.8)
    st = doc.styles["Normal"]
    st.font.name = font
    st.element.rPr.rFonts.set(qn("w:eastAsia"), font)
    st.font.size = Pt(size)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.08
    for name, sz in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11)):
        h = doc.styles[name]
        h.font.name = font
        rf = h.element.rPr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            h.element.rPr.append(rf)
        for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(k), font)
        for k in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            if rf.get(qn(k)) is not None:
                del rf.attrib[qn(k)]
        h.font.size = Pt(sz)
        h.font.color.rgb = ACCENT
        h.font.bold = True
        h.paragraph_format.space_before = Pt(10 if name != "Heading 1" else 14)
        h.paragraph_format.space_after = Pt(4)
        h.paragraph_format.keep_with_next = True
    return doc


def add_runs(par, chunks, size=None, color=None):
    """chunks: str | list of (text, tag) or (text, tag, style) where style in {'b','i','bi'}."""
    if isinstance(chunks, str):
        chunks = [(chunks, None)]
    for ch in chunks:
        text, tag = ch[0], ch[1]
        style = ch[2] if len(ch) > 2 else ""
        r = par.add_run(text)
        r.bold = "b" in style or None
        r.italic = "i" in style or None
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if tag and HL.get(tag):
            r.font.highlight_color = HL[tag]
    return par


def para(doc_or_cell, chunks="", style=None, size=None, align=None, after=None, before=None, color=None):
    p = doc_or_cell.add_paragraph(style=style) if style else doc_or_cell.add_paragraph()
    add_runs(p, chunks, size=size, color=color)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if before is not None:
        p.paragraph_format.space_before = Pt(before)
    return p


def bullet(doc_or_cell, chunks, size=None, after=1, level=0):
    p = doc_or_cell.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    add_runs(p, chunks, size=size)
    p.paragraph_format.space_after = Pt(after)
    return p


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def bottom_border(par, color="1F4E8C", sz=8):
    pPr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "1")
    b.set(qn("w:color"), color)
    bdr.append(b)
    pPr.append(bdr)


def table(doc, header, rows, widths=None, size=9, header_fill="1F4E8C", zebra="F2F5FA", bold_first_col=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        add_runs(c.paragraphs[0], [(h, None, "b")], size=size, color=RGBColor(0xFF, 0xFF, 0xFF))
        shade(c, header_fill)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            chunks = v if isinstance(v, list) else [(str(v), None, "b" if (bold_first_col and i == 0) else "")]
            add_runs(cells[i].paragraphs[0], chunks, size=size)
            if zebra and ri % 2 == 1:
                shade(cells[i], zebra)
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def code_block(doc, code, caption=None, size=8):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    trPr = t.rows[0]._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit")
    cs.set(qn("w:val"), "true")
    trPr.append(cs)
    shade(c, "F4F4F4")
    c.text = ""
    lines = code.strip("\n").split("\n")
    p = c.paragraphs[0]
    for i, line in enumerate(lines):
        r = p.add_run(line)
        r.font.name = "Consolas"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        r.font.size = Pt(size)
        if i < len(lines) - 1:
            r.add_break()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = bool(caption)
    if caption:
        cp = para(doc, [(caption, None, "i")], size=8.5, color=GREY, after=8)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(doc, path, width_in, caption):
    doc.add_picture(path, width=Inches(width_in))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    para(doc, [(caption, None, "i")], size=8.5, color=GREY, align="center", after=8)


def page_break(doc):
    doc.add_page_break()


def to_pdf(docx_paths):
    """Export with Word over COM (one Word instance for all files)."""
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    out = []
    try:
        for p in docx_paths:
            p = os.path.abspath(p)
            pdf = os.path.splitext(p)[0] + ".pdf"
            d = word.Documents.Open(p, ReadOnly=True)
            d.SaveAs2(pdf, FileFormat=17)
            d.Close(False)
            out.append(pdf)
    finally:
        word.Quit()
    return out
