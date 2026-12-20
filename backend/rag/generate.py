from collections.abc import Generator
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from llm import client
from llm.client import Message, Reply

# A reply in this shape is asked for in prompt.OUTPUT_RULES. Keep the two in step.


class RecipeLine(BaseModel):
    name: Annotated[str, Field(min_length=1)]
    quantity: Annotated[float, Field(gt=0)] | None = None
    unit: str | None = None
    optional: bool = False


class Substitution(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    replace: str
    with_: Annotated[str, Field(alias="with")]
    source: str | None = None


class GeneratedRecipe(BaseModel):
    title: Annotated[str, Field(min_length=1)]
    servings: Annotated[int, Field(gt=0)] | None = None
    based_on: str | None = None
    ingredients: Annotated[list[RecipeLine], Field(min_length=1)]
    missing_ingredients: list[str] = []
    substitutions: list[Substitution] = []
    steps: Annotated[list[str], Field(min_length=1)]
    source_ids: list[str] = []
    adaptation_notes: str | None = None


def write_recipe(messages: list[Message]) -> Generator[str, None, Reply]:
    return client.stream_reply(messages)


def repair_messages(messages: list[Message], raw: str, errors: list[str]) -> list[Message]:
    listed = "\n".join(f"- {error}" for error in errors)
    return [
        *messages,
        {"role": "assistant", "content": raw or "(empty reply)"},
        {
            "role": "user",
            "content": f"That reply failed these checks:\n{listed}\n\n"
            "Fix only what they name, and reply with the whole corrected JSON object. "
            "Never fix a check by adding an ingredient the person does not have or want.",
        },
    ]
