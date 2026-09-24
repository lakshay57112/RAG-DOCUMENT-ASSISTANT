"""Typed errors so the web layer can show a friendly message for each failure mode."""


class RAGError(Exception):
    """Base class. `str(err)` is always safe to show to the user."""


class DocumentLoadError(RAGError):
    pass


class DuplicateDocumentError(RAGError):
    pass


class EmbeddingError(RAGError):
    pass


class ConfigurationError(RAGError):
    pass


class GenerationError(RAGError):
    pass
