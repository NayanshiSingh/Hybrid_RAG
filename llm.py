from google import genai

from config import config
from models import SearchResult


class LLM:
    """
    Wrapper around Gemini.
    Responsible only for generating answers.
    """

    def __init__(self):
        self.client = genai.Client(api_key=config.gemini_api_key)
        self.model = config.llm_model

    def _build_context(self, search_results: list[SearchResult]) -> str:
        """
        Convert retrieved chunks into context for the LLM.
        """

        context = []

        for result in search_results:
            context.append(result.chunk.text)

        return "\n\n".join(context)

    def _build_prompt(
        self,
        question: str,
        search_results: list[SearchResult],
    ) -> str:

        context = self._build_context(search_results)

        return f"""
                    You are a helpful AI assistant.

                    Answer ONLY using the provided context.

                    If the answer is not present in the context,
                    say that you don't know.

                    ------------------------
                    Context

                    {context}

                    ------------------------

                    Question:

                    {question}
                """

    def generate(
        self,
        question: str,
        search_results: list[SearchResult],
    ) -> str:

        prompt = self._build_prompt(
            question,
            search_results,
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        return response.text