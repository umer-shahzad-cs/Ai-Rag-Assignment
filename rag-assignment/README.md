# RAG Chatbot: Assignment 04

Flask web app that answers questions from stored documents.

Flow: HTML page -> Flask `/ask` -> question embedding (all-MiniLM-L6-v2) -> Astra DB top 3 chunks -> Groq `openai/gpt-oss-120b` -> answer and sources shown on the page.

## Files
| File | Purpose |
|---|---|
| `app.py` | Flask routes: `GET /` and `POST /ask` |
| `rag.py` | Retrieval (Assignment 03) plus answer generation with Groq |
| `ingest.py` | Loads, chunks, embeds and stores `data/*.txt` in Astra DB |
| `templates/index.html` | Chatbot frontend |

## Run locally
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in the Astra endpoint, Astra token and Groq API key.
3. `python ingest.py` (only needed once, or after changing files in `data/`)
4. `python app.py` and open http://127.0.0.1:5000

## API
`POST /ask` with `{"question": "What are the library rules?"}` returns `{"answer": "...", "sources": ["library_rules.txt"]}`.
Empty questions return HTTP 400. API failures return HTTP 500 with an error message.

## Behaviour
The model is instructed to answer only from the retrieved context. If the context does not contain the answer, it replies "I don't have that information in the provided documents." and no sources are shown.

## Deployment (PythonAnywhere)
See the deployment section of the submission document for the result and error evidence.

Never commit `.env`. Real keys are not included in this repository.
