import re


def clean_text(text):
    """Remove unnecessary whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def create_chunks(pages, chunk_size=150, overlap=30):
    """Split document text into overlapping chunks."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []

    for page in pages:
        words = clean_text(page["text"]).split()
        step = chunk_size - overlap

        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + chunk_size])

            chunks.append({
                "page": page["page"],
                "text": chunk
            })

            if i + chunk_size >= len(words):
                break

    return chunks
