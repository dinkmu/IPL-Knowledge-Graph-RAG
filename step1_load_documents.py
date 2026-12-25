"""Step 1: load every team file and split it into chunks."""
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_FOLDER = Path(__file__).parent / "data"


def load_and_split():
    # 1. Load: every .txt file in the data folder becomes a Document
    documents = []
    for path in sorted(DATA_FOLDER.glob("*.txt")):
        documents.extend(TextLoader(str(path), encoding="utf-8").load())

    # 2. Split: each team file is short, so it stays as one chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    return documents, chunks


if __name__ == "__main__":
    documents, chunks = load_and_split()

    print(f"Loaded {len(documents)} documents, split into {len(chunks)} chunks\n")

    for number, chunk in enumerate(chunks, start=1):
        print(f"--- Chunk {number}: {Path(chunk.metadata['source']).name} ---")
        print(chunk.page_content, "\n")
