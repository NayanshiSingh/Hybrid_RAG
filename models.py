from pydantic import BaseModel

class Chunk(BaseModel):
    id: str
    text: str
    source: str
    chunk_number: int
    start: int
    end: int


class VectorRecord(BaseModel):
    id: str
    values: list[float]
    metadata: Chunk

class SearchResult(BaseModel):
    chunk: Chunk
    score: float



