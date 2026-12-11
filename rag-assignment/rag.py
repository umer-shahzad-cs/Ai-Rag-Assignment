import os
import sys

from dotenv import load_dotenv

load_dotenv()

COLLECTION = "course_docs"
GROQ_MODEL = "openai/gpt-oss-120b"
NOT_FOUND = "I don't have that information in the provided documents."

# Heavy objects are created on first use, so importing this module is cheap.
_model = None
_collection = None
_groq = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def get_collection():
    global _collection
    if _collection is None:
        from astrapy import DataAPIClient
        client = DataAPIClient(os.environ["ASTRA_DB_APPLICATION_TOKEN"])
        db = client.get_database_by_api_endpoint(os.environ["ASTRA_DB_API_ENDPOINT"])
        _collection = db.get_collection(COLLECTION)
    return _collection


def get_groq():
    global _groq
    if _groq is None:
        from groq import Groq
        _groq = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _groq


def retrieve(question, k=3):
    """Embed the question and return the k nearest chunks from Astra DB."""
    vector = get_model().encode(question).tolist()
    return list(
        get_collection().find(
            sort={"$vector": vector},
            limit=k,
            projection={"text": 1, "source": 1},
            include_similarity=True,
        )
    )


def build_messages(question, chunks):
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    system = (
        "You answer questions using ONLY the context provided by the user. "
        "Do not use outside knowledge. If the context does not contain the answer, "
        f'reply exactly: "{NOT_FOUND}" '
        "Keep answers short and clear."
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def generate_answer(question):
    """Full RAG step: retrieve, prompt Groq, return answer and source filenames."""
    chunks = retrieve(question)
    response = get_groq().chat.completions.create(
        model=GROQ_MODEL,
        messages=build_messages(question, chunks),
        temperature=0.2,
    )
    answer = (response.choices[0].message.content or "").strip()

    if not answer or answer.startswith(NOT_FOUND):
        return {"answer": answer or NOT_FOUND, "sources": []}

    sources = list(dict.fromkeys(c["source"] for c in chunks))
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    questions = sys.argv[1:] or ["What are the library opening hours?"]
    for q in questions:
        result = generate_answer(q)
        print(f"\nQuestion: {q}")
        print(f"Answer: {result['answer']}")
        print(f"Sources: {', '.join(result['sources']) or 'none'}")
        print("-" * 70)
