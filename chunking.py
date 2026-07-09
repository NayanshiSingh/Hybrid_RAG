import re

from models import Chunk

class Chunker:
    def __init__(self, chunk_size: int = 1000):
          self.chunk_size = chunk_size
    
    def _sanitize_source(self, source: str) -> str:
        """
        Convert a filename into a clean identifier.

        Example:
        "Lecture 1.pdf" -> "lecture_1"
        """
        source = source.split("/")[-1]          # remove path if present
        source = source.rsplit(".", 1)[0]       # remove extension
        source = source.lower()
        source = re.sub(r"[^a-z0-9]+", "_", source)
        return source.strip("_")
    

    def _create_chunk(
        self,
        text: str,
        source: str,
        chunk_number: int,
        start_char: int,
        end_char: int,
    ) -> Chunk:
        """
        Create a Chunk object.
        """
        clean_source = self._sanitize_source(source)

        return Chunk(
            id=f"{clean_source}_chunk_{chunk_number}",
            text=text,
            source=source,
            chunk_number=chunk_number,
            start=start_char,
            end=end_char,
        )
    


    def fixed(self, text: str, source: str = "unknown") -> list[Chunk]:
        """
        Fixed-size chunking.
        """
        chunks = []

        for chunk_number, start in enumerate(
            range(0, len(text), self.chunk_size)
        ):
            end = min(start + self.chunk_size, len(text))

            chunks.append(
                self._create_chunk(
                    text=text[start:end],
                    source=source,
                    chunk_number=chunk_number,
                    start=start,
                    end=end,
                )
            )

        return chunks
    
    def overlap(
        self,
        text: str,
        overlap_size: int = 100,
        source: str = "unknown",
    ) -> list[Chunk]:
        """
        Fixed-size chunking with overlap.
        """

        if overlap_size >= self.chunk_size:
            raise ValueError(
                "overlap_size must be smaller than chunk_size."
            )

        chunks = []

        start = 0
        chunk_number = 0

        while start < len(text):

            end = min(start + self.chunk_size, len(text))

            chunks.append(
                self._create_chunk(
                    text=text[start:end],
                    source=source,
                    chunk_number=chunk_number,
                    start=start,
                    end=end,
                )
            )

            start += self.chunk_size - overlap_size
            chunk_number += 1

        return chunks
    

    
