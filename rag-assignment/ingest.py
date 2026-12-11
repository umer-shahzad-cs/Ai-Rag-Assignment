import os
from pathlib import Path

from dotenv import load_dotenv
from astrapy import DataAPIClient
from sentence_transformers import SentenceTransformer

load_dotenv()

DATA_DIR = Path("data")
COLLECTION = "course_docs"
CHUNK_WORDS = 150
OVERLAP_WORDS = 20

client = DataAPIClient(os.environ["ASTRA_DB_APPLICATION_TOKEN"])
db = client.get_database_by_api_endpoint(os.environ["ASTRA_DB_API_ENDPOINT"])
collection = db.get_collection(COLLECTION)
model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def main():
    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        raise SystemExit("No .txt files found in data/")

    for path in files:
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        vectors = model.encode(chunks).tolist()

        # Idempotent: clear this file's old chunks, then insert with stable IDs.
        collection.delete_many({"source": path.name})
        docs = [
            {
                "_id": f"{path.name}-{i}",
                "text": chunk,
                "source": path.name,
                "$vector": vec,
            }
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        collection.insert_many(docs)
        print(f"{path.name}: stored {len(docs)} chunks")


if __name__ == "__main__":
    main()
