import unittest
from io import BytesIO

import numpy as np
from pypdf import PdfWriter

from pdf_reader import extract_text
from text_processor import clean_text, create_chunks
from search_engine import SemanticSearch


class MockEmbeddingModel:
    def encode_documents(self, chunks):
        return np.array([[1.0, 0.0], [0.0, 1.0]])

    def encode_query(self, query):
        return np.array([1.0, 0.0])


class DocumentAssistantTests(unittest.TestCase):
    def test_blank_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        pdf = BytesIO()
        writer.write(pdf)
        pdf.seek(0)
        self.assertEqual(extract_text(pdf), [])

    def test_clean_text(self):
        self.assertEqual(clean_text('  hello\n world  '), 'hello world')

    def test_overlapping_chunks(self):
        pages = [{'page': 3, 'text': 'one two three four five'}]
        chunks = create_chunks(pages, chunk_size=3, overlap=1)
        self.assertEqual(chunks, [
            {'page': 3, 'text': 'one two three'},
            {'page': 3, 'text': 'three four five'},
        ])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            create_chunks([], chunk_size=3, overlap=3)

    def test_search_ranking(self):
        engine = SemanticSearch(MockEmbeddingModel())
        engine.index_documents([
            {'page': 2, 'text': 'Networks and subnetting'},
            {'page': 4, 'text': 'Music and art'},
        ])
        results = engine.search('What is subnetting?', top_k=1)
        self.assertEqual(results[0]['page'], 2)
        self.assertAlmostEqual(results[0]['score'], 1.0)
        self.assertEqual(engine.search('   '), [])

    def test_empty_index(self):
        engine = SemanticSearch(MockEmbeddingModel())
        engine.index_documents([])
        self.assertEqual(engine.search('question'), [])


if __name__ == '__main__':
    unittest.main()
