"""Step 4 (IPL): store the graph in Neo4j, with an IPL tag on every node."""
import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

GRAPH_FILE = Path(__file__).parent / "graph.json"

load_dotenv()  # reads the NEO4J_... settings from .env


def store_graph(db, graph):
    # Remove the earlier IPL data only, so an old captain does not stay behind
    db.query("MATCH (n:IPL) DETACH DELETE n")

    # Nodes get two labels: IPL (the tag) and their type, such as Team
    for entity in graph["entities"]:
        db.query(
            f"MERGE (n:IPL {{name: $name}}) SET n:{entity['type']}",
            {"name": entity["name"]},
        )

    # Edges between the IPL nodes
    for rel in graph["relationships"]:
        db.query(
            "MATCH (a:IPL {name: $source}), (b:IPL {name: $target}) "
            f"MERGE (a)-[:{rel['relation']}]->(b)",
            {"source": rel["source"], "target": rel["target"]},
        )


if __name__ == "__main__":
    graph = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
    db = Neo4jGraph(refresh_schema=False)  # connects using the .env settings

    store_graph(db, graph)

    nodes = db.query("MATCH (n:IPL) RETURN count(n) AS total")[0]["total"]
    edges = db.query("MATCH (:IPL)-[r]->(:IPL) RETURN count(r) AS total")[0]["total"]
    print(f"Neo4j now holds {nodes} IPL nodes and {edges} IPL relationships")