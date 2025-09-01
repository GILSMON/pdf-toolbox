import logging
import os
import time
import fitz
from pdf2docx import Converter
import pypandoc

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("utils.pdf_export")


def get_file_info(pdf_path: str):
    """Get file size (MB) and number of pages."""
    size_mb = os.path.getsize(pdf_path) / (1024 * 1024)
    with fitz.open(pdf_path) as doc:
        num_pages = len(doc)
    return num_pages, size_mb


def export_to_word(pdf_path: str, output_path: str = "output.docx") -> str:
    start_time = time.time()
    num_pages, size_mb = get_file_info(pdf_path)

    cv = Converter(pdf_path)
    cv.convert(output_path, start=0, end=None)
    cv.close()

    elapsed = round(time.time() - start_time, 2)
    logger.info(
        f"[WORD EXPORT] File: {pdf_path}, Pages: {num_pages}, Size: {size_mb:.2f} MB → {output_path} (Time: {elapsed}s)"
    )
    return output_path


def export_to_text(pdf_path: str, output_path: str = "output.txt") -> str:
    start_time = time.time()
    num_pages, size_mb = get_file_info(pdf_path)

    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    elapsed = round(time.time() - start_time, 2)
    logger.info(
        f"[TEXT EXPORT] File: {pdf_path}, Pages: {num_pages}, Size: {size_mb:.2f} MB → {output_path} (Time: {elapsed}s)"
    )
    return output_path


def export_text_to_markdown(text: str, output_path: str = "output.md", source_file: str = "N/A") -> str:
    start_time = time.time()

    pypandoc.convert_text(text, "md", format="md", outputfile=output_path, extra_args=["--standalone"])

    elapsed = round(time.time() - start_time, 2)
    logger.info(
        f"[MARKDOWN EXPORT] Source: {source_file}, Length: {len(text)} chars → {output_path} (Time: {elapsed}s)"
    )
    return output_path