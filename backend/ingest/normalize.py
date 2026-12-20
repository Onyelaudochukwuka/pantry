import re

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from models import Ingredient

# Canonical name to its other names, all lower-case and singular.
ALIASES: dict[str, list[str]] = {
    "spring onion": ["scallion", "green onion"],
    # Cuts share one row so that "I have chicken" covers them. raw_text keeps the cut.
    "chicken": ["chicken thigh", "chicken breast", "chicken drumstick", "chicken wing"],
    "plantain": ["ripe plantain", "green plantain", "unripe plantain"],
    "bell pepper": ["red bell pepper", "green bell pepper", "sweet pepper", "tatashe"],
    "scotch bonnet": ["scotch bonnet pepper", "ata rodo", "habanero"],
    "black-eyed bean": ["black-eyed pea", "cowpea"],
    "peanut": ["groundnut"],
    "prawn": ["shrimp"],
    "aubergine": ["eggplant"],
    "coriander leaf": ["cilantro", "fresh coriander"],
    "cooking oil": ["vegetable oil", "oil", "sunflower oil"],
    "stock": ["broth", "chicken stock", "vegetable stock"],
    "egusi": ["melon seed", "ground egusi"],
    "ugu": ["fluted pumpkin leaf"],
    "mushroom": ["button mushroom", "chestnut mushroom"],
    "potato": ["irish potato", "white potato"],
    "beef": ["stewing beef"],
    "soy sauce": ["soya sauce"],
    "maize": ["corn", "sweetcorn"],
    "long-grain rice": ["rice"],
    "fresh ginger": ["ginger"],
    "firm tofu": ["tofu"],
    "canned tuna": ["tuna"],
    "rolled oat": ["oat"],
    "red lentil": ["lentil"],
    "ground crayfish": ["crayfish"],
    "chicken gizzard": ["gizzard"],
}

# Longer names that contain another ingredient's name but are a different food.
DIFFERENT_FOODS = ("sweet potato", "rice noodle", "honeydew melon")
LONGEST_NAME = 4

IRREGULAR = {
    "leaves": "leaf",
    "loaves": "loaf",
    "halves": "half",
    "cookies": "cookie",
    "molasses": "molasses",
}


def singular(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if re.search(r"(o|ch|sh|ss|x)es$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def normalize_name(name: str) -> str:
    """Lower-case, trimmed, and singular in its last word."""
    *first, last = name.lower().split() or [""]
    return " ".join([*first, singular(last)])


def known_names(session: Session) -> dict[str, str]:
    """Every name and alias we know, pointing to its canonical name."""
    names = {name: name for name in DIFFERENT_FOODS}
    for ingredient in session.scalars(select(Ingredient)):
        for name in (ingredient.canonical_name, *ingredient.aliases):
            names[name] = ingredient.canonical_name
    return names


def split_words(text: str) -> list[str]:
    return re.findall(r"[\w'-]+", text.lower().replace("’", "'"))


def name_at(words: list[str], at: int, names: dict[str, str]) -> tuple[str, int] | None:
    """The longest known name that starts at this word, and how many words it takes."""
    for size in range(min(LONGEST_NAME, len(words) - at), 0, -1):
        name = normalize_name(" ".join(words[at : at + size]))
        if name in names:
            return name, size
    return None


def names_in(text: str, names: dict[str, str]) -> list[str]:
    """Known names in the text, as written but singular."""
    words = split_words(text)
    found = []
    at = 0
    while at < len(words):
        match = name_at(words, at, names)
        if match:
            found.append(match[0])
        at += match[1] if match else 1
    return found


def find_ingredient(session: Session, name: str) -> Ingredient | None:
    """Look an ingredient up by canonical name or alias."""
    name = normalize_name(name)
    return session.scalar(
        select(Ingredient)
        .where(or_(Ingredient.canonical_name == name, Ingredient.aliases.contains([name])))
        .limit(1)
    )


def get_or_create_ingredient(session: Session, name: str) -> tuple[Ingredient, bool]:
    """Return the ingredient, and whether it is new."""
    name = normalize_name(name)
    canonical = next((key for key, names in ALIASES.items() if name in names), name)
    ingredient = find_ingredient(session, canonical)
    created = ingredient is None
    if ingredient is None:
        ingredient = Ingredient(canonical_name=canonical)
        session.add(ingredient)
    if canonical in ALIASES:
        ingredient.aliases = ALIASES[canonical]
    session.flush()
    return ingredient, created
