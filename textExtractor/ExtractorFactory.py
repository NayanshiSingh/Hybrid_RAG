from .DocxAdapter import DocxAdapter
from .PDFAdapter import PDFAdapter
from .TxtAdapter import TxtAdapter
from .iTextExtractor import TextExtractor
from os.path import splitext


class ExtractorFactory:
    """Helper class to automatically resolve the correct adapter by file extension."""
    
    @staticmethod
    def get_extractor(file_path: str) -> TextExtractor:
        # Extract extension and convert to lowercase (e.g., '.pdf')
        _, ext = splitext(file_path)
        ext = ext.lower()

        if ext == ".txt":
            return TxtAdapter()
        elif ext == ".pdf":
            return PDFAdapter()
        elif ext == ".docx":
            return DocxAdapter()
        else:
            raise ValueError(f"Unsupported file extension: {ext}")