from pypdf import PdfReader


def load_pdf(file_path: str) -> str:
    """Extract all text from a PDF, page by page, and return it as one string."""
    reader = PdfReader(file_path)
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        full_text += text + "\n"
    return full_text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """
    Split text into overlapping chunks of roughly `chunk_size` characters,
    with `overlap` characters shared between consecutive chunks so context
    isn't lost at the boundaries.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap  # step forward, but overlap with the previous chunk

    return [c for c in chunks if c]  # drop any empty chunks


if __name__ == "__main__":
    # Quick test: load and chunk DELORA.pdf, then print a summary
    file_path = "docs/DELORA.pdf"

    print(f"Loading {file_path}...")
    raw_text = load_pdf(file_path)
    print(f"Extracted {len(raw_text)} characters of text.\n")

    chunks = chunk_text(raw_text)
    print(f"Split into {len(chunks)} chunks.\n")

    print("--- Preview of first chunk ---")
    print(chunks[0])
    print("\n--- Preview of second chunk (note the overlap at the start) ---")
    print(chunks[1] if len(chunks) > 1 else "(only one chunk)")