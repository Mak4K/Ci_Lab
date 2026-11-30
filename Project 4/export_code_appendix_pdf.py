"""
Script: export_code_appendix_pdf.py
Ένωση όλων των .py αρχείων ενός φακέλου σε ένα ενιαίο PDF:
- Πλήρης υποστήριξη ελληνικών (Windows / macOS / Linux fonts).
- Φυσική αριθμητική ταξινόμηση (1, 2, ..., 10).
- Κάθε script ξεκινά σε νέα σελίδα.
- Αυτόματο σπάσιμο μακριών γραμμών (τίποτα δεν κόβεται).

Usage:
    python export_code_appendix_pdf.py [source_dir] [output.pdf]
"""

import os
import sys
import glob
import re
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

LEFT_MARGIN = 1.2 * cm
RIGHT_MARGIN = 1.2 * cm
CODE_FONT_SIZE = 7

# Candidate font files per role (first existing one wins)
FONT_CANDIDATES = {
    "title": [
        "C:/Windows/Fonts/arialbd.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    ],
    "code": [
        "C:/Windows/Fonts/consola.ttf",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    ],
}
FALLBACKS = {"title": "Helvetica-Bold", "code": "Courier"}


def natural_sort_key(filepath):
    """Ταξινομεί αριθμητικά τα ονόματα αρχείων (π.χ. 1, 2, 10 αντί για 1, 10, 2)."""
    filename = os.path.basename(filepath)
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", filename)]


def register_fonts():
    """Επιστρέφει {role: fontName}. Κάθε γραμματοσειρά αναζητείται ξεχωριστά."""
    resolved = {}
    for role, paths in FONT_CANDIDATES.items():
        resolved[role] = FALLBACKS[role]
        for path in paths:
            if os.path.exists(path):
                name = f"Custom_{role}"
                try:
                    pdfmetrics.registerFont(TTFont(name, path))
                    resolved[role] = name
                    break
                except Exception as e:
                    print(f"Προειδοποίηση: αποτυχία φόρτωσης {path}: {e}")
    if FALLBACKS["code"] == resolved["code"] or FALLBACKS["title"] == resolved["title"]:
        print("Προειδοποίηση: δεν βρέθηκε Unicode γραμματοσειρά - "
              "τα ελληνικά μπορεί να εμφανιστούν λάθος.")
    return resolved


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_code(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", "    ")
    return _CONTROL_CHARS.sub("", text)


def wrap_code(text, max_chars):
    """Σπάει μακριές γραμμές διατηρώντας την εσοχή· οι συνέχειες παίρνουν +4 κενά."""
    out = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            out.append(line)
            continue
        indent = len(line) - len(line.lstrip(" "))
        indent = min(indent, max_chars // 2)  # αποφυγή ατέρμονου loop
        cont_indent = " " * min(indent + 4, max_chars // 2)
        out.append(line[:max_chars])
        rest = line[max_chars:]
        width = max_chars - len(cont_indent)
        while rest:
            out.append(cont_indent + rest[:width])
            rest = rest[width:]
    return "\n".join(out)


def build_simple_pdf(source_dir=None, output_pdf="Project2_Code_Appendix.pdf"):
    if source_dir is None:
        source_dir = os.path.dirname(os.path.abspath(__file__))

    fonts = register_fonts()
    title_font, code_font = fonts["title"], fonts["code"]

    this_script = os.path.abspath(__file__)
    out_abs = os.path.abspath(output_pdf)

    py_files = sorted(glob.glob(os.path.join(source_dir, "*.py")), key=natural_sort_key)
    py_files = [f for f in py_files if os.path.abspath(f) != this_script]

    if not py_files:
        print(f"Δεν βρέθηκαν αρχεία .py στο φάκελο: {source_dir}")
        return

    doc = SimpleDocTemplate(
        out_abs,
        pagesize=A4,
        leftMargin=LEFT_MARGIN,
        rightMargin=RIGHT_MARGIN,
        topMargin=1.5 * cm,
        bottomMargin=1.8 * cm,
    )

    styles = getSampleStyleSheet()

    file_title_style = ParagraphStyle(
        "FileTitle",
        parent=styles["Normal"],
        fontName=title_font,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=10,
        spaceAfter=6,
        keepWithNext=True,
    )

    code_style = ParagraphStyle(
        "CodeStyle",
        parent=styles["Normal"],
        fontName=code_font,
        fontSize=CODE_FONT_SIZE,
        leading=9,
        textColor=colors.HexColor("#1E293B"),
    )

    # Μέγιστος αριθμός χαρακτήρων ανά γραμμή (monospace)
    usable_width = A4[0] - LEFT_MARGIN - RIGHT_MARGIN - 2
    char_w = pdfmetrics.stringWidth("M", code_font, CODE_FONT_SIZE)
    max_chars = max(20, int(usable_width // char_w))

    total = len(py_files)
    story = []

    for idx, filepath in enumerate(py_files):
        filename = os.path.basename(filepath)

        story.append(Paragraph(f"[{idx + 1}/{total}] {escape(filename)}", file_title_style))
        story.append(Spacer(1, 4))

        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            code_text = clean_code(f.read())

        if not code_text.strip():
            code_text = "# (κενό αρχείο)"

        story.append(Preformatted(wrap_code(code_text, max_chars), code_style))

        if idx < total - 1:
            story.append(PageBreak())

    doc.build(story)
    print(f"\nΈτοιμο! Το αρχείο δημιουργήθηκε επιτυχώς: {out_abs}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else "Project4_Code_Appendix.pdf"
    build_simple_pdf(src, out)