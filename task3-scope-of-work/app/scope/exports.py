"""Render the same approved proposal text into each downloadable document."""

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from fastapi import Response
from reportlab.lib.styles import getSampleStyleSheet  # type: ignore[import-untyped]
from reportlab.platypus import Paragraph, SimpleDocTemplate  # type: ignore[import-untyped]


def document_response(markdown: str, format: str, filename: str) -> Response:
    lines = [line for line in markdown.splitlines() if line.strip()]
    buf = BytesIO()
    if format == "docx":
        doc = Document()
        for line in lines:
            doc.add_paragraph(line)
        doc.save(buf)
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        styles = getSampleStyleSheet()
        SimpleDocTemplate(buf).build(
            [Paragraph(escape(line), styles["BodyText"]) for line in lines]
        )
        mime = "application/pdf"
    name = Path(filename).with_suffix("." + format).name
    return Response(
        buf.getvalue(),
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
