
from pathlib import Path
from pypdf import PdfReader


def load_txt(file_path):
    """Extract text from a TXT document."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return path.read_text(encoding="utf-8")


def load_pdf(file_path):
    """Extract text from a PDF document."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def load_document(file_path):
    """Load a PDF or TXT document."""
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".txt":
        return load_txt(path)

    elif extension == ".pdf":
        return load_pdf(path)

    else:
        raise ValueError("Only PDF and TXT files are supported.")
