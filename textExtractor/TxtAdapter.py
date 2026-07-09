from .iTextExtractor import TextExtractor


class TxtAdapter(TextExtractor):
    def extract_text(self, file_path: str) -> str:
        try:
            # Safely read standard plain text files
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except FileNotFoundError:
            return f"Error: The file '{file_path}' was not found."
        except UnicodeDecodeError:
            # Fallback if the text file uses a different encoding
            with open(file_path, "r", encoding="latin-1") as file:
                return file.read()
        except Exception as e:
            return f"Error reading TXT file: {str(e)}"