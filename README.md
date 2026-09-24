# RAG Document Assistant — Ask Questions From Your Documents

Upload a PDF, TXT or DOCX file and ask questions about it. The assistant retrieves the most relevant passages with semantic search, then an LLM answers **using only those passages**, with the file and page shown for every answer. If the answer isn't in your documents, it says so instead of guessing.

> Built with Python, Flask, LangChain, FAISS and Hugging Face embeddings. The frontend is pure HTML + CSS + Jinja (no JavaScript).

![screenshot](docs/screenshot.png)

## Why RAG?

LLMs don't know what's in your private documents, and when they don't know something they tend to make it up. **Retrieval-Augmented Generation** fixes both problems: it searches your documents first, then gives the model only the relevant passages and tells it to answer from them. The result is answers that are specific, current, and traceable to a page.

## Features

- **Document upload**: PDF, TXT, DOCX with type, size and duplicate checks (SHA-256)
- **PDF processing**: page-level extraction so answers can cite page numbers
- **Text cleaning**: fixes hyphenated line breaks, whitespace and null bytes from PDF extraction
- **Chunking**: recursive splitting (paragraph → line → sentence → word), configurable size and overlap
- **Embeddings**: `all-MiniLM-L6-v2` running locally, normalised for cosine similarity
- **Vector search**: FAISS index persisted to disk, survives restarts
- **Two retrieval modes**: similarity top-k, or MMR for relevant *and* diverse passages
- **Relevance threshold**: weak matches are dropped; if nothing passes, the LLM is never called
- **Grounded generation**: strict system prompt, temperature 0, labelled context blocks
- **Source citations**: file, page, similarity score and the exact passage (expandable)
- **Provider-agnostic LLM**: native Gemini, plus any OpenAI-compatible API (OpenAI, Groq, Hugging Face router)
- **Minimal Flask UI**: responsive, CSS-only animations, respects reduced-motion settings
- **Error handling**: friendly messages for every failure, no stack traces or keys in the browser

## Architecture

```text
User
 ↓
Flask Web App            (app.py: routes, validation, error messages)
 ↓
Document Loader          (rag/loader.py: PyPDFLoader / TextLoader / Docx2txtLoader + cleaning)
 ↓
Text Splitter            (rag/splitter.py: RecursiveCharacterTextSplitter)
 ↓
Embedding Model          (rag/embeddings.py: Hugging Face sentence-transformers)
 ↓
Vector Database          (rag/vectorstore.py: FAISS, inner product on unit vectors)
 ↓
Retriever                (rag/retriever.py: similarity or MMR + relevance threshold)
 ↓
Relevant Context
 ↓
LLM                      (rag/generator.py: grounded prompt via LangChain)
 ↓
Answer + Sources         (rag/pipeline.py: orchestration, de-duplicated citations)
```

### How a question is answered

1. The question is embedded with the same model used for the documents.
2. FAISS returns the closest chunks (`k=4` by default, or MMR from a pool of 20).
3. Chunks below the similarity threshold are discarded.
4. If nothing is left, the app answers *"I couldn't find this information in the uploaded documents."* without calling the LLM.
5. Otherwise the chunks are formatted as `[Source n: file, page p]` blocks and sent with the grounding prompt.
6. The answer is shown with one citation per (file, page), each expandable to the retrieved passage.

## Tech Stack

```text
Python · Flask · Jinja2 · LangChain · FAISS · Hugging Face Embeddings
OpenAI-compatible LLM (OpenAI / Gemini / Groq / HF) · HTML · CSS
```

## Project Structure

```text
rag-document-assistant/
├── app.py                  # Flask routes
├── config.py               # all settings, loaded from .env
├── requirements.txt
├── .env.example
├── README.md
├── .gitignore
├── data/
│   ├── uploads/            # uploaded files (git-ignored)
│   └── vectorstore/        # FAISS index (git-ignored)
├── rag/
│   ├── __init__.py
│   ├── errors.py           # typed, user-safe errors
│   ├── loader.py           # load + clean
│   ├── splitter.py         # chunking + chunk IDs
│   ├── embeddings.py       # embedding model
│   ├── vectorstore.py      # FAISS create / load / save / clear
│   ├── retriever.py        # similarity + MMR + threshold
│   ├── generator.py        # grounded prompt + LLM call
│   └── pipeline.py         # ingest() and ask()
├── templates/
│   ├── base.html
│   ├── index.html
│   └── result.html
└── static/
    └── style.css
```

## Installation

```bash
git clone https://github.com/<your-username>/rag-document-assistant.git
cd rag-document-assistant

python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure `.env`

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Open `.env` and set at least:

```env
LLM_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=
```

Using another provider? Set `LLM_BASE_URL` to its OpenAI-compatible endpoint:

| Provider | `LLM_BASE_URL` | Example `LLM_MODEL` |
|---|---|---|
| OpenAI | *(leave empty)* | `gpt-4o-mini` |
| Google Gemini (native SDK, supports new `AQ.` keys) | *(leave empty)* | `gemini-3.5-flash-lite` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Hugging Face | `https://router.huggingface.co/v1` | `meta-llama/Llama-3.1-8B-Instruct` |

The embedding model runs locally and downloads automatically on the first upload (~90 MB).

### Run

```bash
python app.py
```

Open http://127.0.0.1:5000

## Configuration

| Variable | Default | What it does |
|---|---|---|
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |
| `SEARCH_TYPE` | `similarity` | `similarity` or `mmr` |
| `RETRIEVAL_K` | `4` | Passages sent to the LLM |
| `MMR_FETCH_K` | `20` | Candidate pool for MMR |
| `MMR_LAMBDA` | `0.5` | MMR balance: 1 = relevance, 0 = diversity |
| `RELEVANCE_THRESHOLD` | `0.25` | Minimum cosine similarity for a passage to count |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |

## Design Notes

- **Why a relevance threshold?** Top-k search always returns *something*, even for unrelated questions. Filtering by similarity and skipping the LLM when nothing qualifies removes the most common source of hallucinated answers.
- **Why normalised embeddings + inner product?** On unit vectors, inner product equals cosine similarity, giving a readable 0–1 score that's shown next to each source.
- **Why no JavaScript?** A deliberate constraint: every interaction is a server-rendered form. Animations, the "file selected" state (`:has(input:valid)`) and expandable sources (`<details>`) are pure CSS/HTML.
- **Scope:** this is a single-user local app. For multi-user deployment, add per-user indexes, authentication and CSRF protection.

## Future Improvements

- Hybrid search (BM25 + vectors)
- Cross-encoder reranking
- Multi-document conversations and conversation memory
- Streaming responses
- OCR for scanned PDFs
- Authentication and per-user libraries
- Cloud deployment (Docker, Render, Hugging Face Spaces)
- Evaluation metrics (RAGAS: faithfulness, answer relevance, context precision)
- Agentic document research

## License

MIT
