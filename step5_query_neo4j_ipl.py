"""Step 5 (IPL): ask questions about the IPL graph in plain English (Neo4j)."""
import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI

load_dotenv()

# Instructions for step A: turn the question into Cypher
CYPHER_PROMPT = PromptTemplate.from_template("""Write one Cypher query that answers the question.

The IPL graph has exactly these patterns:
(:Person)-[:CAPTAIN_OF]->(:Team)
(:Person)-[:COACH_OF]->(:Team)
(:Team)-[:OWNED_BY]->(:Owner)
(:Team)-[:HOME_GROUND]->(:Stadium)
(:Team)-[:WON]->(:Season)
(:Person)-[:CAPTAINED]->(:Team)   past captains, one per season

CAPTAIN_OF means the CURRENT captain. CAPTAINED is history and has the properties
season (text, such as '2018'), accuracy ('season' or 'estimate') and team_matches.

Every node also has the label IPL and a property called name.
A Season name is a year written as text, for example (s:Season {{name: '2015'}}).

Database schema:
{schema}

Rules:
- Use only the IPL patterns above and keep the arrow directions.
- Match names loosely: WHERE toLower(t.name) CONTAINS toLower('mumbai')
- Write short team names in full: CSK is Chennai Super Kings, DC is Delhi Capitals,
  GT is Gujarat Titans, KKR is Kolkata Knight Riders, LSG is Lucknow Super Giants,
  MI is Mumbai Indians, PBKS is Punjab Kings, RR is Rajasthan Royals,
  RCB is Royal Challengers Bengaluru, SRH is Sunrisers Hyderabad.
- Return values with a clear alias, for example RETURN t.name AS champion
- For a captain in a past year use, for example:
  MATCH (p:Person)-[r:CAPTAINED {{season: '2018'}}]->(t:Team)
  WHERE toLower(t.name) CONTAINS toLower('chennai')
  RETURN p.name AS captain, r.accuracy AS accuracy ORDER BY r.team_matches DESC
- "Teams that never won" means current teams only:
  MATCH (t:Team)-[:HOME_GROUND]->() WHERE NOT (t)-[:WON]->() RETURN t.name AS team
- For the winner of a year AND its captain, copy this shape (change the year):
  MATCH (t:Team)-[:WON]->(:Season {{name: '2015'}})
  OPTIONAL MATCH (p:Person)-[r:CAPTAINED {{season: '2015'}}]->(t)
  RETURN t.name AS winning_team, p.name AS captain, r.accuracy AS accuracy
- Never use the same relationship twice in one pattern.
- Read data only: never create, change or delete anything.
- Reply with the query only.

Question: {question}""")

# Instructions for step B: turn the query results into a sentence
QA_PROMPT = PromptTemplate.from_template("""The results below come from a database query
that was written to answer the question. Treat them as the facts that answer it.
Include every result. Say "I don't know" only if the results are empty.

If a result has accuracy 'estimate', say it is an estimate based on captaincy years.

Question: {question}
Results: {context}
Answer:""")


def build_chain():
    db = Neo4jGraph()
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return GraphCypherQAChain.from_llm(
        llm=llm,
        graph=db,
        cypher_prompt=CYPHER_PROMPT,
        qa_prompt=QA_PROMPT,
        top_k=30,  # the default of 10 would cut off long lists of champions
        return_intermediate_steps=True,
        allow_dangerous_requests=True,  # the model's Cypher runs on your database
    )


if __name__ == "__main__":
    chain = build_chain()
    print("Ask about the IPL. Press Enter on an empty line to quit.")

    while question := input("\nQuestion: ").strip():
        try:
            response = chain.invoke({"query": question})
        except Exception as error:  # for example, the model wrote invalid Cypher
            print("Could not answer:", error)
            continue
        print("Cypher:", response["intermediate_steps"][0]["query"])
        print("Results:", response["intermediate_steps"][1]["context"])
        print("Answer:", response["result"])
