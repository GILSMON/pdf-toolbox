import os
import io
import zipfile
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
import pdfplumber
import camelot
from PyPDF2 import PdfReader, PdfWriter
import logging
import time


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger(__name__)

# -------------------------
# HELPER for logging context
# -------------------------
def log_pdf_info(task: str, pdf_path: str):
    """Log useful PDF info: task, filename, size, page count."""
    try:
        file_size = os.path.getsize(pdf_path) / 1024  # KB
        with fitz.open(pdf_path) as doc:
            page_count = len(doc)
        logger.info(
            f"[TASK: {task}] File: {os.path.basename(pdf_path)} | "
            f"Pages: {page_count} | Size: {file_size:.2f} KB | Path: {pdf_path}"
        )
    except Exception as e:
        logger.warning(f"[TASK: {task}] Could not log PDF info for {pdf_path}: {e}")


# -------------------------
# BASIC PDF TOOLS
# -------------------------

def split_pdf_pages(pdf_path: str, start_page: int, end_page: int) -> io.BytesIO:
    """Split selected pages into separate PDFs and return a ZIP (in-memory)."""
    log_pdf_info("split_pdf_pages", pdf_path)
    reader = PdfReader(pdf_path)
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zipf:
        for i in range(start_page, end_page + 1):
            writer = PdfWriter()
            writer.add_page(reader.pages[i - 1])
            pdf_bytes = io.BytesIO()
            writer.write(pdf_bytes)
            pdf_bytes.seek(0)
            zipf.writestr(f"page_{i}.pdf", pdf_bytes.read())
    zip_buffer.seek(0)
    return zip_buffer


def merge_pdfs(files_or_paths) -> io.BytesIO:
    """Merge multiple PDFs. Returns merged PDF as BytesIO."""
    logger.info(f"[TASK: merge_pdfs] Merging {len(files_or_paths)} files")
    writer = PdfWriter()
    for f in files_or_paths:
        reader = PdfReader(f) if hasattr(f, "read") else PdfReader(str(f))
        for page in reader.pages:
            writer.add_page(page)
    out = io.BytesIO()
    writer.write(out)
    out.seek(0)
    return out


def extract_page_range(pdf_path: str, start_page: int, end_page: int) -> io.BytesIO:
    """Extract a page range (1-indexed, inclusive)."""
    log_pdf_info("extract_page_range", pdf_path)
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    for i in range(start_page, end_page + 1):
        writer.add_page(reader.pages[i - 1])
    out = io.BytesIO()
    writer.write(out)
    out.seek(0)
    return out


def remove_first_last_pages(pdf_path: str, remove_first: bool, remove_last: bool) -> io.BytesIO:
    """Remove first and/or last page."""
    log_pdf_info("remove_first_last_pages", pdf_path)
    reader = PdfReader(pdf_path)
    writer = PdfWriter()
    total = len(reader.pages)
    for i in range(total):
        if (remove_first and i == 0) or (remove_last and i == total - 1):
            continue
        writer.add_page(reader.pages[i])
    out = io.BytesIO()
    writer.write(out)
    out.seek(0)
    return out


# -------------------------
# ADVANCED UTILITIES
# -------------------------

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts text from a PDF file with detailed logging."""
    start_time = time.time()

    # 1. Start log
    logger.info(f"Started processing file: {file_path}")

    try:
        reader = PdfReader(file_path)
        num_pages = len(reader.pages)

        # 2. Total pages log
        logger.debug(f"Total pages detected in {file_path}: {num_pages}")

        all_text = []
        for i, page in enumerate(reader.pages):
            try:
                # 3. Page extraction start
                logger.debug(f"Extracting text from page {i+1}/{num_pages}")

                text = page.extract_text() or ""

                # 4. Empty page warning
                if not text.strip():
                    logger.warning(f"Page {i+1} in {file_path} has no extractable text.")
                else:
                    # 5. Characters extracted per page
                    logger.debug(f"Extracted {len(text)} characters from page {i+1}.")

                all_text.append(text)

            except Exception as e:
                # 6. Error log per page
                logger.error(
                    f"Error while processing page {i+1} in {file_path}: {str(e)}",
                    exc_info=True
                )

        full_text = "\n".join(all_text)

        # 7. Final summary log
        logger.info(
            f"Finished processing {file_path} | "
            f"Pages: {num_pages}, Total characters: {len(full_text)} | "
            f"Time taken: {time.time() - start_time:.2f}s"
        )
        return full_text

    except Exception as e:
        logger.error(f"Failed to process {file_path}: {str(e)}", exc_info=True)
        return ""

def keyword_highlight_pdf(pdf_path: str, keyword: str, output_path: str = "highlighted.pdf") -> str:
    """Highlight occurrences of a keyword."""
    log_pdf_info("keyword_highlight_pdf", pdf_path)
    doc = fitz.open(pdf_path)
    total_hits = 0
    for page in doc:
        matches = page.search_for(keyword, quads=False)
        total_hits += len(matches)
        for rect in matches:
            page.add_highlight_annot(rect)
    doc.save(output_path, garbage=4, deflate=True)
    logger.info(f"Highlighted {total_hits} matches of '{keyword}' in {os.path.basename(pdf_path)}")
    return output_path


def extract_images(pdf_path: str, output_folder: str = "extracted_images") -> list[str]:
    """Extract embedded images."""
    log_pdf_info("extract_images", pdf_path)
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)
    image_paths = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]
            image_filename = os.path.join(
                output_folder, f"page_{page_num+1}_img_{img_index+1}.{image_ext}"
            )
            with open(image_filename, "wb") as f:
                f.write(image_bytes)
            image_paths.append(image_filename)
    logger.info(f"Extracted {len(image_paths)} images from {os.path.basename(pdf_path)}")
    return image_paths


def extract_tables(pdf_path: str):
    """Extract tables via Camelot (fallback pdfplumber)."""
    log_pdf_info("extract_tables", pdf_path)
    try:
        tables = camelot.read_pdf(pdf_path, pages="all")
        if tables.n > 0:
            logger.info(f"Extracted {tables.n} tables using Camelot")
            return [t.df for t in tables]
    except Exception:
        pass
    results = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_tables = page.extract_tables()
            results.extend(page_tables or [])
    logger.info(f"Extracted {len(results)} tables using pdfplumber")
    return results


def ocr_pdf(pdf_path: str, lang: str = "eng") -> str:
    """OCR image-only pages."""
    log_pdf_info("ocr_pdf", pdf_path)
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap()
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text += pytesseract.image_to_string(img, lang=lang) + "\n"
    return text


def reorder_pages(pdf_path: str, new_order: list[int], output_path: str = "reordered.pdf") -> str:
    """Reorder pages by index."""
    log_pdf_info("reorder_pages", pdf_path)
    src = fitz.open(pdf_path)
    dst = fitz.open()
    for i in new_order:
        dst.insert_pdf(src, from_page=i, to_page=i)
    dst.save(output_path)
    return output_path


def rotate_pages(pdf_path: str, pages_to_rotate: list[int], angle: int, output_path: str = "rotated.pdf") -> str:
    """Rotate selected pages."""
    log_pdf_info("rotate_pages", pdf_path)
    doc = fitz.open(pdf_path)
    for p in pages_to_rotate:
        doc[p].set_rotation(angle)
    doc.save(output_path)
    return output_path


def add_watermark(pdf_path: str, watermark_text: str, output_path: str = "watermarked.pdf") -> str:
    """Add diagonal watermark to all pages."""
    log_pdf_info("add_watermark", pdf_path)
    doc = fitz.open(pdf_path)
    for page in doc:
        rect = page.rect
        page.insert_text(
            (rect.width * 0.25, rect.height * 0.5),
            watermark_text,
            fontsize=30,
            rotate=0,
            color=(0.59, 0.59, 0.59)
        )
    doc.save(output_path)
    return output_path


def extract_metadata(pdf_path: str) -> dict:
    """Return PDF metadata."""
    log_pdf_info("extract_metadata", pdf_path)
    with fitz.open(pdf_path) as doc:
        return doc.metadata or {}