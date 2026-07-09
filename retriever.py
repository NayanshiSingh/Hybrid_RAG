from typing import List

from config import config
from models import Chunk, SearchResult
from embedding import EmbeddingModel
from vector_store import VectorStore


class Retriever:
    """
    Responsible for retrieving the most relevant chunks
    for a user query.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def _create_search_result(self, chunk: Chunk, score: float) -> SearchResult:   
        """
        Create a search result dictionary from a chunk and its score.
        """
        return SearchResult(
            chunk=chunk,
            score=score
        )

    def embed_query(self, query: str) -> list[float]:
        """
        Convert a user query into an embedding.
        """
        return self.embedding_model.encode(query)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> List[SearchResult]:
        """
        Retrieve the top-k most relevant chunks.
        """

        if top_k is None:
            top_k = config.top_k

        query_embedding = self.embed_query(query)

        chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        search_results = [self._create_search_result(chunk, score) for chunk, score in chunks]

        return search_results