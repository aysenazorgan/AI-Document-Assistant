import numpy as np


class SemanticSearch:
    """Find relevant document sections using semantic similarity."""

    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.chunks = []
        self.embeddings = None

    def index_documents(self, chunks):
        self.chunks = chunks
        self.embeddings = (
            self.embedding_model.encode_documents(chunks)
            if chunks else None
        )

    def search(self, query, top_k=5):
        if self.embeddings is None or not query.strip():
            return []

        query_embedding = self.embedding_model.encode_query(query)

        scores = np.dot(self.embeddings, query_embedding)
        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in indices:
            results.append({
                "page": self.chunks[index]["page"],
                "text": self.chunks[index]["text"],
                "score": float(scores[index])
            })

        return results
