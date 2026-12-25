"""Step 2 (IPL): use an LLM to pull entities out of each team file."""
import os
from collections import Counter
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from step1_load_documents import load_and_split

load_dotenv()

PROMPT = """Extract the entities from the text below.
Types:
- Team: an IPL team
- Person: a captain or coach
- Stadium: a home ground
- Owner: the company that owns a team
- Season: a year in which the title was won. List every year separately.

Write each name exactly as it appears in the text.

Text:
"""


class Entity(BaseModel):
    name: str = Field(description="Name of the entity, as written in the text")
    type: Literal["Team", "Person", "Stadium", "Owner", "Season"]


class EntityList(BaseModel):
    entities: list[Entity]


def build_extractor():
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return llm.with_structured_output(EntityList, method="json_schema", strict=True)


def extract_entities(chunks):
    extractor = build_extractor()
    found = {}  # (name, type) -> Entity, so repeats are stored once

    for number, chunk in enumerate(chunks, start=1):
        result = extractor.invoke(PROMPT + chunk.page_content)
        print(f"Chunk {number}: {[entity.name for entity in result.entities]}")
        for entity in result.entities:
            # Keep only names that really are in the text
            if entity.name in chunk.page_content:
                found[(entity.name.lower(), entity.type)] = entity

    return list(found.values())


if __name__ == "__main__":
    _, chunks = load_and_split()
    entities = extract_entities(chunks)

    print(f"\n{len(entities)} unique entities:")
    for entity in sorted(entities, key=lambda e: (e.type, e.name)):
        print(f"  {entity.type:<8} {entity.name}")

    print("\nCount by type:", dict(Counter(entity.type for entity in entities)))