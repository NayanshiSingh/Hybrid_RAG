from models import SearchResult, VectorRecord, Chunk
from pinecone import Pinecone
from config import config
from pinecone import ServerlessSpec
from typing import List, Any



class VectorStore:

    def __init__(self):

        # connect to pinecone
        self.pc = Pinecone(api_key=config.pinecone_api_key)

        # create index if needed
        self._create_index_if_not_exists()

        # connect to index
        self.index = self.pc.Index(config.index_name)


    def _create_index_if_not_exists(self):
        """
        Create a Pinecone index if it does not already exist.
        """

        if not self.pc.has_index(config.index_name):

            self.pc.create_index(
                name=config.index_name,
                dimension=config.index_dimension,
                metric=config.metric,
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1",
                ),
            )

    # Common Unicode → ASCII replacements (covers smart quotes, dashes, ellipsis, etc.)
    _UNICODE_REPLACEMENTS = {
        '\u2013': '-',   # en-dash
        '\u2014': '--',  # em-dash
        '\u2018': "'",   # left single quotation mark
        '\u2019': "'",   # right single quotation mark
        '\u201c': '"',   # left double quotation mark
        '\u201d': '"',   # right double quotation mark
        '\u2026': '...', # horizontal ellipsis
        '\u00a0': ' ',   # non-breaking space
    }

    def _sanitize_text(self, text: str) -> str:
        """Replace non-Latin-1 Unicode characters with ASCII equivalents."""
        for char, replacement in self._UNICODE_REPLACEMENTS.items():
            text = text.replace(char, replacement)
        # Fallback: drop any remaining non-Latin-1 characters
        return text.encode('latin-1', errors='replace').decode('latin-1')

    def _sanitize_metadata(self, metadata: dict) -> dict:
        """Recursively sanitize all string values in a metadata dict."""
        return {
            k: self._sanitize_text(v) if isinstance(v, str) else v
            for k, v in metadata.items()
        }

    def upsert(self, vectors: List[VectorRecord]):
        """
        Upsert a list of vectors into the Pinecone index.
        """
        # Convert VectorRecord instances to the format expected by Pinecone
        pinecone_vectors = [
            {
                "id": vector.id,
                "values": vector.values.tolist() if hasattr(vector.values, "tolist") else list(vector.values),
                "metadata": self._sanitize_metadata(vector.metadata.model_dump()),
            }
            for vector in vectors
        ]

        # Upsert the vectors into the index
        try:
            self.index.upsert(vectors=pinecone_vectors)
        except Exception as e:
            print(f"Error upserting vectors: {e}")
            raise e

    def search(self, query_vector: List[float], top_k: int = None):
        """
        Query the Pinecone index for the top_k most similar vectors to the query_vector.
        """

        if top_k is None:
            top_k = config.top_k

        # Perform the query
        try:
            response = self.index.query(
                vector=query_vector.tolist() if hasattr(query_vector, "tolist") else list(query_vector),
                top_k=top_k,
                include_metadata=True,
            )
        except Exception as e:
            print(f"Error querying Pinecone index: {e}")
            raise e

        # Convert the response to a list of VectorRecord instances
        results = [
            SearchResult(
                chunk = Chunk(**match.metadata),
                score=match.score
            )
            for match in response.matches
        ]

        return results
    
    def delete(self, ids: List[str]):
        try:
            self.index.delete(ids=ids)
        except Exception as e:
            print(f"Error deleting vectors: {e}")
            raise e