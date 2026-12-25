"""Add past captains from past_captains.csv to the IPL graph in Neo4j."""
import csv
from pathlib import Path

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

CSV_FILE = Path(__file__).parent / "past_captains.csv"

load_dotenv()

if __name__ == "__main__":
    rows = list(csv.DictReader(CSV_FILE.open(encoding="utf-8")))
    for row in rows:
        row["team_matches"] = int(row["team_matches"] or 0)

    db = Neo4jGraph(refresh_schema=False)
    # UNWIND sends all rows in one query
    db.query(
        """
        UNWIND $rows AS row
        MERGE (t:IPL {name: row.team})   // also creates teams that no longer play
        SET t:Team
        MERGE (p:IPL {name: row.captain})
        SET p:Person
        MERGE (p)-[r:CAPTAINED {season: row.season}]->(t)
        SET r.accuracy = row.accuracy, r.team_matches = row.team_matches
        """,
        {"rows": rows},
    )
    total = db.query("MATCH (:IPL)-[r:CAPTAINED]->(:IPL) RETURN count(r) AS n")[0]["n"]
    print(f"Neo4j now holds {total} past captain records")
