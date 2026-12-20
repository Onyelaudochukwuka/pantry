import re
from collections import deque
from dataclasses import dataclass

from ingest.parse import RecipeFile
from llm.tokenizer import count_tokens, last_tokens

MIN_TOKENS = 300
MAX_TOKENS = 400
OVERLAP_TOKENS = 40
MAX_RECIPE_TOKENS = 450


@dataclass(frozen=True)
class TextChunk:
    section: str | None
    text: str
    token_count: int


@dataclass(frozen=True)
class Piece:
    heading: str | None
    text: str
    separator: str = "\n\n"


def split_guide(text: str) -> list[TextChunk]:
    """Pack paragraphs into chunks of 300 to 400 tokens. The last one may be shorter."""
    queue = deque(_paragraphs(text))
    chunks: list[TextChunk] = []
    current = ""
    headings: list[str | None] = []  # One per piece added since the last chunk closed.

    def close() -> None:
        section = " / ".join(dict.fromkeys(h for h in headings if h)) or None
        chunks.append(TextChunk(section, current, count_tokens(current)))

    while queue:
        piece = queue.popleft()
        joined = current + piece.separator + piece.text if current else piece.text
        if count_tokens(joined) <= MAX_TOKENS:
            current = joined
            headings.append(piece.heading)
            continue

        sentences = _sentences(piece)
        if len(sentences) > 1 and count_tokens(current) < MIN_TOKENS:
            queue.extendleft(reversed(sentences))
            continue
        if headings:
            close()
            current, headings = last_tokens(current, OVERLAP_TOKENS), []
        elif current:
            current = ""  # The overlap alone leaves no room for this sentence.
        else:
            queue.extendleft(reversed(_halves(piece)))
            continue
        queue.appendleft(piece)

    if headings:
        close()
    return chunks


def recipe_chunks(recipe: RecipeFile) -> list[TextChunk]:
    """One chunk per recipe, or ingredients and steps apart when it is too long."""
    names = "Ingredients: " + ", ".join(line.name for line in recipe.ingredients)
    steps = "Steps:\n" + "\n".join(recipe.steps)
    intro = "\n".join(part for part in (recipe.title, recipe.description) if part)

    whole = f"{intro}\n{names}\n{steps}"
    tokens = count_tokens(whole)
    if tokens <= MAX_RECIPE_TOKENS:
        return [TextChunk("recipe", whole, tokens)]
    return [
        TextChunk(section, chunk.text, chunk.token_count)
        for section, text in (
            ("ingredients", f"{intro}\n{names}"),
            ("steps", f"{recipe.title}\n{steps}"),
        )
        for chunk in split_guide(text)
    ]


def _paragraphs(text: str) -> list[Piece]:
    """Paragraphs, with each heading kept on top of the paragraph it introduces."""
    pieces: list[Piece] = []
    heading: str | None = None
    waiting = ""
    for block in re.split(r"\n\s*\n|(?<=\n)(?=#{1,6} )", text):
        block = block.strip()
        if not block:
            continue
        first, _, rest = block.partition("\n")
        if re.match(r"#{1,6} ", first):
            heading = first.lstrip("#").strip()
            waiting += first + "\n\n"
            block = rest.strip()
        if block:
            pieces.append(Piece(heading, waiting + block))
            waiting = ""
    if waiting:
        pieces.append(Piece(heading, waiting.strip()))
    return pieces


def _sentences(piece: Piece) -> list[Piece]:
    """Sentences and list items, each keeping the whitespace that came before it."""
    parts = re.split(r"((?<=[.!?])\s+|\n(?=[-*] ))", piece.text)
    separators = [piece.separator, *parts[1::2]]
    return [
        Piece(piece.heading, text, separator)
        for text, separator in zip(parts[::2], separators, strict=True)
        if text
    ]


def _halves(piece: Piece) -> list[Piece]:
    middle = len(piece.text) // 2
    space = piece.text.rfind(" ", 1, middle)
    cut = space if space > 0 else middle
    return [
        Piece(piece.heading, piece.text[:cut], piece.separator),
        Piece(piece.heading, piece.text[cut:].lstrip(), " "),
    ]
