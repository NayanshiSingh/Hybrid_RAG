from models import SearchResult, VectorRecord, Chunk
from pinecone import Pinecone
from config import config
from pinecone import ServerlessSpec
from typing import List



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

    def upsert(self, vectors: List[VectorRecord]):
        """
        Upsert a list of vectors into the Pinecone index.
        """
        # Convert VectorRecord instances to the format expected by Pinecone
        pinecone_vectors = [
            {
                "id": vector.id,
                "values": vector.values,
                "metadata": vector.metadata.model_dump(),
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
                vector=query_vector,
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