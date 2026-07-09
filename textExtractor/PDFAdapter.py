from pypdf import PdfReader

from .iTextExtractor import TextExtractor


class PDFAdapter(TextExtractor):
    def extract_text(self, file_path: str) -> str:
        try:
            # Initialize the pypdf reader
            reader = PdfReader(file_path)
            text_inside = []

            # Extract text from every page sequentially
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_inside.append(page_text)

            return "\n".join(text_inside)
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"
