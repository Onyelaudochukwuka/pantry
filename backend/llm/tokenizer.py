from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from config import settings


@lru_cache
def get_tokenizer() -> PreTrainedTokenizerBase:
    """The embedding model's own tokenizer, so counts match its 512 token limit."""
    try:
        return AutoTokenizer.from_pretrained(settings.embed_model, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(settings.embed_model)


def count_tokens(text: str) -> int:
    """Count tokens as the model sees them, including its two special tokens."""
    return len(get_tokenizer()(text, verbose=False)["input_ids"])


def last_tokens(text: str, limit: int) -> str:
    """The end of the text, at most `limit` tokens long, starting at a whole word."""
    offsets = get_tokenizer()(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )["offset_mapping"]
    if len(offsets) <= limit:
        return text
    start = offsets[-limit][0]
    if not text[start - 1].isspace():
        _, _, rest = text[start:].partition(" ")
        return rest
    return text[start:]
