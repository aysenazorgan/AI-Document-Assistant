from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Generate semantic embeddings for document text."""

    def __init__(self):
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    def encode_documents(self, chunks):
        texts = [chunk["text"] for chunk in chunks]

        return self.model.encode(
            texts,
            normalize_embeddings=True
        )

    def encode_query(self, query):
        return self.model.encode(
            [query],
            normalize_embeddings=True
        )[0]
