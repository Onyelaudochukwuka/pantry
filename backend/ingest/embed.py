from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import settings


@lru_cache
def get_model() -> SentenceTransformer:
    try:
        # The copy on disk first, so a slow or missing network cannot hold up the start.
        return SentenceTransformer(settings.embed_model, local_files_only=True)
    except OSError:
        return SentenceTransformer(settings.embed_model)


def embed_documents(texts: list[str]) -> list[list[float]]:
    return get_model().encode_document(texts, normalize_embeddings=True).tolist()


def embed_query(text: str) -> list[float]:
    return (
        get_model()
        .encode_query(text, prompt=settings.embed_query_prefix, normalize_embeddings=True)
        .tolist()
    )
