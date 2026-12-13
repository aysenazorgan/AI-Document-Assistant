from pypdf import PdfReader


def extract_text(pdf_file):
    """Extract text and page numbers from a PDF document."""
    reader = PdfReader(pdf_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            pages.append({
                "page": page_number,
                "text": text.strip()
            })

    return pages
