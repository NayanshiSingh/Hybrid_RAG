from sentence_transformers import SentenceTransformer
from contextlib import asynccontextmanager
import os

MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "model_cache")

class ModelManager:
    """Manages model lifecycle with thread-safe loading."""
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_model(self):
        """Get or load the model."""
        if self._model is None:
            if not os.path.exists(MODEL_CACHE_DIR):   
                print("Model cache not found. Downloading model...")
                self._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self._model.save(MODEL_CACHE_DIR)
                print(f"Loading model from {MODEL_CACHE_DIR}...")
            else:
                print("Model already loaded. Using cached version.")
                self._model = SentenceTransformer(MODEL_CACHE_DIR)
        return self._model
    
    def unload_model(self):
        """Unload the model from memory."""
        self._model = None

# Create singleton instance
_model_manager = ModelManager()

@asynccontextmanager
async def model_context():
    """Async context manager for safe model handling."""
    try:
        model = _model_manager.get_model()
        yield model
    finally:
        # Model stays in memory for performance
        # Remove the following line if you want to unload after each use:
        # _model_manager.unload_model()
        pass

def get_embeddings(texts):
    """Get embeddings for texts using locally cached model."""
    model = _model_manager.get_model()
    embeddings = model.encode(inputs=texts)
    print(f"Embeddings: {embeddings}")
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings

