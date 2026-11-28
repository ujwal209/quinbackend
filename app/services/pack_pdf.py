"""Generate the printable PDF for a saved AI pack."""
from io import BytesIO
import os
from pathlib import Path
from threading import Lock
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer

LOGO_PATH = Path(__file__).resolve().parents[1] / "assets" / "quin-wordmark.png"
MATH_LOCK = Lock()
if os.getenv("VERCEL") == "1":
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/quin-matplotlib")


def math_expression(tex: str) -> str:
    return "$" + tex.strip().strip("$").strip() + "$"


def validate_formula(tex: str):
    from matplotlib.mathtext import MathTextParser

    with MATH_LOCK:
        MathTextParser("path").parse(math_expression(tex))


def formula_image(tex: str):
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image

    buffer = BytesIO()
    dpi = 180
    with MATH_LOCK:
        math_to_image(math_expression(tex), buffer, prop=FontProperties(size=16), dpi=dpi, format="png", color="#102442")
    buffer.seek(0)
    equation = Image(buffer)
    scale = min(72 / dpi, 478 / equation.imageWidth, 110 / equation.imageHeight)
    equation.drawWidth = equation.imageWidth * scale
    equation.drawHeight = equation.imageHeight * scale
    equation.hAlign = "LEFT"
    return equation


def render_pack_pdf(title: str, overview: str, sections: list[dict], label: str = "AI-ready pack") -> bytes:
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, leftMargin=48, rightMargin=48,
                            topMargin=80, bottomMargin=48, title=title, author="Quin")
    navy = colors.HexColor("#102442")
    blue = colors.HexColor("#1451C1")
    muted = colors.HexColor("#465A75")
    styles = {
        "label": ParagraphStyle("label", fontName="Helvetica-Bold", fontSize=10, textColor=blue, spaceAfter=10),
        "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=27, leading=31, textColor=navy, spaceAfter=13),
        "document": ParagraphStyle("document", fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=navy, spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "heading": ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=15, leading=19, textColor=navy, spaceBefore=13, spaceAfter=6, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=16, textColor=navy, spaceAfter=8),
        "source": ParagraphStyle("source", fontName="Helvetica", fontSize=9, leading=13, textColor=muted, spaceAfter=6),
    }

    def paragraph(value, style):
        text = str(value).translate(str.maketrans("‐‑–—", "----"))
        return Paragraph(escape(text).replace("\n", "<br/>"), styles[style])

    story = [paragraph(title, "title"),
             paragraph(overview, "body"), Spacer(1, 7)]
    current_document = None
    for section in sections:
        number = section.get("document_number")
        if number is not None and number != current_document:
            if current_document is not None:
                story.append(PageBreak())
            current_document = number
            story.extend([paragraph(f"DOCUMENT {number}", "label"),
                          paragraph(section["document_title"], "document")])
        story.append(paragraph(section["heading"], "heading"))
        if section.get("latex"):
            story.extend([formula_image(section["latex"]), Spacer(1, 7)])
        story.append(paragraph(section["summary"], "body"))
        if section.get("sources"):
            story.append(paragraph("Sources: " + "; ".join(section["sources"]), "source"))

    logo = ImageReader(str(LOGO_PATH))
    logo_width, logo_height = logo.getSize()

    def page_chrome(canvas, document):
        width, height = A4
        canvas.drawImage(logo, 48, height - 57, width=70, height=70 * logo_height / logo_width, mask="auto")
        canvas.setFont("Helvetica-Bold", 10)
        canvas.setFillColor(blue)
        canvas.drawRightString(width - 48, height - 44, label.upper())
        canvas.setStrokeColor(colors.HexColor("#DAE4F2"))
        canvas.line(48, 36, width - 48, 36)
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(muted)
        canvas.drawString(48, 22, "Quin  /  " + label)
        canvas.drawRightString(width - 48, 22, str(document.page))

    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
    return output.getvalue()
