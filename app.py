"""
RAG Document Assistant - Flask web app.

Routes
  GET  /        home: upload, library, question form, answer
  POST /upload  index a document
  POST /ask     answer a question from the indexed documents
  POST /clear   remove every document and the vector index
"""

import logging
import uuid
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config
from rag import (ConfigurationError, DocumentLoadError, DuplicateDocumentError,
                 EmbeddingError, GenerationError, RAGError, RAGPipeline)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rag-app")

app = Flask(__name__)
app.config.from_object(Config)
pipeline = RAGPipeline(Config)

MAX_QUESTION_CHARS = 1000


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def render_home(**context):
    context.setdefault("question", "")
    context.setdefault("result", None)
    context.setdefault("ask_error", None)
    return render_template(
        "index.html",
        documents=pipeline.documents(),
        search_type=Config.SEARCH_TYPE,
        top_k=Config.RETRIEVAL_K,
        max_mb=Config.MAX_UPLOAD_MB,
        **context,
    )


@app.get("/")
def index():
    return render_home()


@app.post("/upload")
def upload():
    file = request.files.get("document")
    if file is None or not file.filename:
        flash("Choose a file before uploading.", "error")
        return redirect(url_for("index"))

    original_name = Path(file.filename).name
    if not allowed_file(original_name):
        flash("That file type isn't supported. Upload a PDF, TXT or DOCX file.", "error")
        return redirect(url_for("index"))

    safe_name = secure_filename(original_name) or f"document.{original_name.rsplit('.', 1)[1].lower()}"
    stored_path = Config.UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file.save(stored_path)

    try:
        info = pipeline.ingest(stored_path, original_name)
    except (DocumentLoadError, DuplicateDocumentError, EmbeddingError) as exc:
        log.warning("Upload rejected: %s", exc, exc_info=isinstance(exc, EmbeddingError))
        stored_path.unlink(missing_ok=True)
        flash(str(exc), "error")
    except Exception as exc:
        log.exception("Unexpected error while processing %s", original_name)
        stored_path.unlink(missing_ok=True)
        detail = f" ({type(exc).__name__}: {exc})" if Config.DEBUG else " Set FLASK_DEBUG=1 in .env to see the reason."
        flash(f"Something went wrong while processing the document.{detail}", "error")
    else:
        pages = f"{info['pages']} pages, " if info["pages"] else ""
        flash(f"Document processed successfully: {info['name']} ({pages}{info['chunks']} chunks indexed).", "success")

    return redirect(url_for("index"))


@app.post("/ask")
def ask():
    question = (request.form.get("question") or "").strip()

    if not question:
        return render_home(ask_error="Type a question first.")
    if len(question) > MAX_QUESTION_CHARS:
        return render_home(question=question, ask_error=f"Keep questions under {MAX_QUESTION_CHARS} characters.")
    if not pipeline.has_documents():
        return render_home(question=question, ask_error="Upload a document first, then ask your question.")

    try:
        result = pipeline.ask(question)
    except (ConfigurationError, GenerationError, EmbeddingError) as exc:
        log.warning("Ask failed: %s", exc, exc_info=not isinstance(exc, ConfigurationError))
        return render_home(question=question, ask_error=str(exc))
    except RAGError as exc:
        return render_home(question=question, ask_error=str(exc))
    except Exception:
        log.exception("Unexpected error while answering")
        return render_home(question=question, ask_error="Something went wrong while answering. Try again.")

    return render_home(question=question, result=result)


@app.post("/clear")
def clear():
    try:
        pipeline.clear()
        flash("All documents removed.", "success")
    except Exception:
        log.exception("Clear failed")
        flash("Couldn't remove the documents. Try again.", "error")
    return redirect(url_for("index"))


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    flash(f"That file is larger than {Config.MAX_UPLOAD_MB} MB.", "error")
    return redirect(url_for("index"))


@app.errorhandler(404)
def not_found(_):
    return redirect(url_for("index"))


@app.errorhandler(500)
def server_error(_):
    # Never leak stack traces or keys to the browser; details stay in the server log.
    return render_home(ask_error="Something went wrong on the server. Try again."), 500


if __name__ == "__main__":
    if not Config.LLM_API_KEY:
        log.warning("LLM_API_KEY is not set. Uploads work, but questions will fail until you add it to .env.")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
