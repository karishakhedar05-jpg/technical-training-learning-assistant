
import re

def chunk_text(text):
    """
    Split text into meaningful sections using numbered headings.
    """

    sections = re.split(r'(?=\b\d+\.\s)', text)

    chunks = []

    for section in sections:
        section = section.strip()

        if section:
            chunks.append(section)

    return chunks
