"""Turn files into chunks: text, tables, and described diagrams."""
import base64, io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import PictureItem, TableItem, TextItem
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CFG

splitter = RecursiveCharacterTextSplitter(chunk_size=CFG.chunk_size,
                                          chunk_overlap=CFG.chunk_overlap)
PROMPT = """Describe this figure for a search index. State its type (flowchart, UML,
architecture, chart, other). Transcribe all visible labels. List every connection as
'A -> B (label)'. For charts, give axes and values. Only report what you can see.
OpenCV estimate of box-like shapes: {boxes}."""

def analyze_image(img: Image.Image) -> str | None:
    """OpenCV filters and enhances the image, then a vision model reads it."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    if min(h, w) < 100 or edges.mean() < 1:   # icons, blank areas
        return None
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sum(1 for c in contours if cv2.contourArea(c) > 0.002 * h * w
                and len(cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)) == 4)
    enhanced = cv2.createCLAHE(clipLimit=2.0).apply(gray)   # boost faint lines
    scale = min(1600 / max(h, w), 2.0)
    enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale)
    buf = io.BytesIO()
    Image.fromarray(enhanced).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    msg = HumanMessage(content=[{"type": "text", "text": PROMPT.format(boxes=boxes)},
                                {"type": "image_url", "image_url": url}])
    return ChatOllama(model=CFG.vision_model, temperature=0).invoke([msg]).content

def split_table(md: str) -> list[str]:
    """Split long markdown tables by rows, repeating the header in each part."""
    lines = md.strip().splitlines()
    header, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for row in rows:
        if cur and len("\n".join(header + cur + [row])) > CFG.chunk_size:
            parts.append("\n".join(header + cur))
            cur = []
        cur.append(row)
    parts.append("\n".join(header + cur))
    return parts

def parse_file(path: str, source: str) -> list[dict]:
    chunks: list[dict] = []
    def add(text, page, kind):
        chunks.append({"text": text, "source": source, "page": page, "type": kind})

    suffix = Path(path).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg"}:
        if desc := analyze_image(Image.open(path)):
            for part in splitter.split_text(desc):
                add(part, 1, "figure")
        return chunks
    if suffix in {".txt", ".md"}:
        for part in splitter.split_text(Path(path).read_text(errors="ignore")):
            add(part, 1, "text")
        return chunks

    opts = PdfPipelineOptions(generate_picture_images=True, images_scale=2.0)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    doc = converter.convert(path).document
    pages: dict[int, list[str]] = {}
    for item, _ in doc.iterate_items():
        page = item.prov[0].page_no if item.prov else 1
        if isinstance(item, TableItem):
            for part in split_table(item.export_to_markdown(doc=doc)):
                add(f"Table {item.caption_text(doc)}\n{part}", page, "table")
        elif isinstance(item, PictureItem):
            img = item.get_image(doc)
            if img and (desc := analyze_image(img)):
                for part in splitter.split_text(desc):
                    add(f"Figure {item.caption_text(doc)}\n{part}", page, "figure")
        elif isinstance(item, TextItem):
            pages.setdefault(page, []).append(item.text)
    for page, texts in pages.items():
        for part in splitter.split_text("\n".join(texts)):
            add(part, page, "text")
    return chunks
