"""
Shared document-ingestion helpers — text extraction and chunking.
Used by both the /ingest API endpoint (app.py) and the bulk CLI (ingest.py)
so the two paths can never drift apart.
"""
import io
import os

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

# Minimum average characters-per-page we expect from a real text-based PDF.
# A scanned/image-based PDF typically extracts to near-zero text via pypdf
# (no underlying text layer), so falling below this triggers an OCR fallback.
MIN_CHARS_PER_PAGE = 20

# Path to the Tesseract OCR engine binary. Override via env var if installed
# somewhere other than the default Windows install location.
TESSERACT_CMD = os.getenv(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def _ocr_extract_pdf(content: bytes) -> str:
    """Render each PDF page as an image and OCR it — fallback for scanned/
    image-based PDFs that pypdf can't pull real text out of."""
    import fitz  # PyMuPDF
    import pytesseract
    from PIL import Image

    if os.path.exists(TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

    doc = fitz.open(stream=content, filetype="pdf")
    page_texts = []
    for page in doc:
        # 200 DPI balances OCR accuracy against speed — higher is more
        # accurate but noticeably slower per page.
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        page_texts.append(pytesseract.image_to_string(img))
    doc.close()
    return "\n".join(page_texts)


def extract_text(ext: str, content: bytes) -> str:
    """Pull plain text out of a supported file type given its extension and raw bytes."""
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)

        n_pages = len(reader.pages)
        avg_chars_per_page = len(text.strip()) / n_pages if n_pages else 0
        if avg_chars_per_page < MIN_CHARS_PER_PAGE:
            print(
                f"[ingestion] Normal PDF text extraction yielded almost "
                f"nothing ({avg_chars_per_page:.1f} chars/page) — falling "
                f"back to OCR. This is slower; expect it to take a while "
                f"for multi-page documents."
            )
            ocr_text = _ocr_extract_pdf(content)
            # Only use the OCR result if it actually found more — guards
            # against OCR itself failing silently and returning nothing.
            if len(ocr_text.strip()) > len(text.strip()):
                text = ocr_text

        return text
    if ext == ".docx":
        from docx import Document
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs)
    return content.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping word-count chunks.

    `step` is clamped to at least 1 — if overlap >= size the naive
    `size - overlap` step would never advance `start`, looping forever.
    """
    words = text.split()
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        c = " ".join(words[start : start + size])
        if c.strip():
            chunks.append(c)
    return chunks
 