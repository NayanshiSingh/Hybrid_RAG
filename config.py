import os
from dotenv import load_dotenv

# Load variables from .env into the environment
load_dotenv()


class Config:
    """Application configuration."""

    def __init__(self):
        # ==========================
        # API Keys
        # ==========================
        self.gemini_api_key = self._get_env("GEMINI_API_KEY")
        self.pinecone_api_key = self._get_env("PINECONE_API_KEY")

        # ==========================
        # Embedding Model
        # ==========================
        self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"

        # ==========================
        # Gemini
        # ==========================
        self.llm_model = "gemini-2.5-flash"

        # ==========================
        # Chunking
        # ==========================
        self.chunk_size = 500
        self.chunk_overlap = 100

        # ==========================
        # Retrieval
        # ==========================
        self.top_k = 5

        # ==========================
        # Pinecone
        # ==========================
        self.index_name = "learn-rag"

        # Dimension of your embedding model
        self.index_dimension = 384

        # cosine | dotproduct | euclidean
        self.metric = "cosine"

    def _get_env(self, key: str) -> str:
        """
        Return an environment variable or raise an error
        if it is not set.
        """
        value = os.getenv(key)

        if value is None:
            raise ValueError(f"Missing environment variable: {key}")

        # strip surrounding whitespace and optional quotes
        value = value.strip().strip('"').strip("'")

        if not value:
            raise ValueError(f"Empty environment variable: {key}")

        return value


# Create one shared configuration object
config = Config()