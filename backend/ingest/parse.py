from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pypdf import PdfReader

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class StrictModel(BaseModel):
    # A misspelt field is an error, not a silently missing value.
    model_config = ConfigDict(extra="forbid")


class IngredientLine(StrictModel):
    name: Text
    quantity: Annotated[float, Field(gt=0)] | None = None
    unit: Text | None = None
    optional: bool = False

    @property
    def raw_text(self) -> str:
        quantity = f"{self.quantity:g}" if self.quantity else None
        return " ".join(part for part in (quantity, self.unit, self.name) if part)


class RecipeFile(StrictModel):
    title: Text
    origin: Text
    license: Text = "unknown"
    servings: Annotated[int, Field(gt=0)] | None = None
    duration_minutes: Annotated[int, Field(gt=0)] | None = None
    cuisine: Text | None = None
    description: Text | None = None
    ingredients: Annotated[list[IngredientLine], Field(min_length=2)]
    steps: Annotated[list[Text], Field(min_length=2)]


def read_recipe(path: Path) -> RecipeFile:
    return RecipeFile.model_validate_json(path.read_text(encoding="utf-8"))


def read_guide(path: Path) -> str:
    if path.suffix == ".pdf":
        text = "\n\n".join(page.extract_text() for page in PdfReader(path).pages)
    else:
        text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("no text found in the file")
    return text
