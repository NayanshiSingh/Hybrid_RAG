from docx import Document
from textExtractor.iTextExtractor import TextExtractor


class DocxAdapter(TextExtractor):
    def extract_text(self, file_path: str) -> str:
        try:
            # Initialize python-docx document
            doc = Document(file_path)
            # Read paragraphs and combine them with newlines
            return "\n".join([paragraph.text for paragraph in doc.paragraphs])
        except Exception as e:
            return f"Error extracting DOCX: {str(e)}"


