"""Step 3 (IPL): find how the entities are connected."""
import json
import os
from collections import Counter
from pathlib import Path
from typing import Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from step1_load_documents import load_and_split
from step2_extract_entities import extract_entities

GRAPH_FILE = Path(__file__).parent / "graph.json"

# For each relation: which entity type it starts from and which it points to
RULES = {
    "CAPTAIN_OF": ("Person", "Team"),
    "COACH_OF": ("Person", "Team"),
    "OWNED_BY": ("Team", "Owner"),
    "HOME_GROUND": ("Team", "Stadium"),
    "WON": ("Team", "Season"),
}


class Relationship(BaseModel):
    source: str
    relation: Literal["CAPTAIN_OF", "COACH_OF", "OWNED_BY", "HOME_GROUND", "WON"]
    target: str


class RelationshipList(BaseModel):
    relationships: list[Relationship]


def map_relationships(chunks, entities):
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    mapper = llm.with_structured_output(
        RelationshipList, method="json_schema", strict=True
    )
    types = {entity.name: entity.type for entity in entities}
    found = set()

    for chunk in chunks:
        # Offer the model only the names that appear in this chunk
        names = [name for name in types if name in chunk.page_content]
        result = mapper.invoke(
            "Find every relationship stated in the text below.\n"
            f"Use only these entity names: {names}\n"
            "Read each one as 'source RELATION target':\n"
            "Person CAPTAIN_OF Team, Person COACH_OF Team, Team OWNED_BY Owner,\n"
            "Team HOME_GROUND Stadium, Team WON Season.\n"
            "Give one WON relationship for each year.\n\n" + chunk.page_content
        )
        for r in result.relationships:
            source, target = r.source, r.target
            expected = RULES[r.relation]
            if (types.get(source), types.get(target)) == expected[::-1]:
                source, target = target, source  # backwards, so turn it around
            # Both names must appear in this chunk, or the model made it up
            in_chunk = source in names and target in names
            if in_chunk and (types.get(source), types.get(target)) == expected:
                found.add((source, r.relation, target))

    return sorted(found)


if __name__ == "__main__":
    _, chunks = load_and_split()
    entities = extract_entities(chunks)
    relationships = map_relationships(chunks, entities)

    print(f"\n{len(relationships)} relationships:")
    for source, relation, target in relationships:
        print(f"  {source} --{relation}--> {target}")
    print("\nCount by relation:", dict(Counter(r for _, r, _ in relationships)))

    # Save the graph so step 4 can use it without calling the model again
    graph = {
        "entities": [entity.model_dump() for entity in entities],
        "relationships": [
            {"source": s, "relation": r, "target": t} for s, r, t in relationships
        ],
    }
    GRAPH_FILE.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"\nSaved to {GRAPH_FILE.name}")