# AI Document Assistant

A Python application that helps users explore text-based PDF documents with AI-powered semantic search. Upload a PDF, enter a question, and retrieve relevant passages with page numbers and similarity scores.

## Features

- PDF text extraction with page references
- Text cleaning and overlapping chunks
- Semantic embeddings using Sentence Transformers (`all-MiniLM-L6-v2`)
- Cosine similarity ranking with NumPy
- Interactive Streamlit interface

## Getting started

Use Python 3.10 or later (3.11 or 3.12 recommended). Open a terminal in the project directory and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL displayed in the terminal. The embedding model is downloaded on first use; no paid API or API key is required.

## Example

1. Upload a text-based PDF about computer networks.
2. Enter a question such as `How does subnetting work?`
3. Review the most relevant passages and their original page numbers.

## Project structure

| File | Purpose |
| --- | --- |
| `pdf_reader.py` | Extract PDF text and page numbers |
| `text_processor.py` | Clean text and create overlapping chunks |
| `embedding_model.py` | Encode documents and queries |
| `search_engine.py` | Rank passages by semantic similarity |
| `app.py` | Streamlit user interface |
| `test_document_assistant.py` | Unit tests for extraction, chunking and search |
| `requirements.txt` | Python dependencies |

## Tests

```bash
python -m unittest -v test_document_assistant
```

The tests use a small in-memory PDF and deterministic mock embeddings, so they do not need to download the AI model.

## Limitations

This prototype retrieves passages rather than generating answers. It does not perform OCR on scanned PDFs. The embedding model is primarily designed for English text. Similarity scores are not probabilities of correctness. Run locally for private documents; avoid uploading sensitive documents to a shared deployment.
