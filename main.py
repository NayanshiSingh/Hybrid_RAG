from textExtractor import ExtractorFactory
from chunking import Chunker
from embedding import EmbeddingModel
from retriever import Retriever
from vector_store import VectorStore
from llm import LLM

from models import VectorRecord


def ingest_document(path: str):

    print("Loading document...")

    extractor = ExtractorFactory.get_extractor(path)

    text = extractor.extract_text(path)

    chunker = Chunker()

    chunks = chunker.overlap(
        text=text,
        source=path,
    )

    embedding_model = EmbeddingModel()

    embeddings = embedding_model.encode(
        [chunk.text for chunk in chunks]
    )

    records = []

    for chunk, embedding in zip(chunks, embeddings):

        records.append(
            VectorRecord(
                id=chunk.id,
                values=embedding,
                metadata=chunk,
            )
        )

    vector_store = VectorStore()

    vector_store.upsert(records)

    print(f"Stored {len(records)} chunks.")


def ask_question(question: str):

    embedding_model = EmbeddingModel()

    vector_store = VectorStore()

    retriever = Retriever(
        embedding_model,
        vector_store,
    )

    llm = LLM()

    search_results = retriever.retrieve(question)

    answer = llm.generate(
        question,
        search_results,
    )

    return answer


if __name__ == "__main__":

    print("========= LOCAL RAG =========")

    while True:

        print("\n1. Ingest document")
        print("2. Ask question")
        print("3. Exit")

        choice = input("> ")

        if choice == "1":

            path = input("Document path: ")

            ingest_document(path)

        elif choice == "2":

            question = input("Question: ")

            answer = ask_question(question)

            print("\nAnswer\n")

            print(answer)

        elif choice == "3":

            break

        else:

            print("Invalid choice.")