"""
Generation: the LLM writes an answer from the retrieved context only.

Grounding comes from three things working together:
  1. a strict system prompt (use only the context, admit when it's missing),
  2. temperature 0,
  3. numbered, labelled context blocks so the model can point at its sources.
"""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .errors import ConfigurationError, GenerationError
from .retriever import RetrievedChunk

NOT_FOUND = "I couldn't find this information in the uploaded documents."

SYSTEM_PROMPT = f"""You are a document question-answering assistant.

Answer the user's question using ONLY the provided document context.
Do not use outside knowledge.
If the answer cannot be found in the provided context, reply with exactly:
"{NOT_FOUND}"
Do not invent facts.
When possible, mention the relevant source and page, e.g. (Machine_Learning_Notes.pdf, page 12).

Style: concise and clear. Plain text only, no Markdown. Use short paragraphs, or lines
starting with "- " for lists."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Document context:\n\n{context}\n\n---\nQuestion: {question}"),
])


def location_label(metadata: dict) -> str:
    page = metadata.get("page")
    if page:
        return f"page {page}"
    return f"section {metadata.get('chunk_index', 0) + 1}"


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = c.document.metadata
        blocks.append(f"[Source {i}: {meta.get('source')}, {location_label(meta)}]\n{c.document.page_content}")
    return "\n\n".join(blocks)


def _use_native_gemini(cfg) -> bool:
    """Gemini's newer AQ.* API keys are rejected by its OpenAI-compatible endpoint,
    so any Gemini setup is routed to Google's native SDK instead."""
    provider = (getattr(cfg, "LLM_PROVIDER", "") or "").lower()
    if provider:
        return provider == "gemini"
    return "generativelanguage.googleapis.com" in (cfg.LLM_BASE_URL or "") or cfg.LLM_MODEL.startswith("gemini")


def _build_llm(cfg):
    api_key = (cfg.LLM_API_KEY or "").strip().strip('"').strip("'")
    if not api_key:
        raise ConfigurationError("No LLM API key found. Add LLM_API_KEY to your .env file and restart the app.")

    if _use_native_gemini(cfg):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ConfigurationError(
                "Gemini support isn't installed. Run: pip install langchain-google-genai"
            ) from exc

        return ChatGoogleGenerativeAI(
            model=cfg.LLM_MODEL,
            api_key=api_key,   # works with both AIza... and AQ.... keys
            temperature=cfg.LLM_TEMPERATURE,
            timeout=60,
            max_retries=1,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=cfg.LLM_MODEL,
        api_key=api_key,
        base_url=cfg.LLM_BASE_URL,   # None = OpenAI; set it for Groq / HF router / OpenRouter
        temperature=cfg.LLM_TEMPERATURE,
        timeout=60,
        max_retries=1,
    )


def _tidy(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)          # strip stray Markdown bold
    text = re.sub(r"^\s*[\*•]\s+", "- ", text, flags=re.M)  # normalise bullets
    return text.strip()


def generate_answer(question: str, chunks: list[RetrievedChunk], cfg) -> str:
    chain = PROMPT | _build_llm(cfg) | StrOutputParser()
    try:
        answer = chain.invoke({"context": format_context(chunks), "question": question})
    except Exception as exc:
        reason = str(exc).split("\n")[0][:200]
        raise GenerationError(
            f"The language model didn't respond ({type(exc).__name__}: {reason}). "
            "Check LLM_API_KEY, LLM_MODEL and your API quota."
        ) from exc
    return _tidy(answer) or NOT_FOUND
