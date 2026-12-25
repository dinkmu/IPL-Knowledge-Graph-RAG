"""Step 5 (IPL): ask questions using the NetworkX graph."""
import csv
import os
import re
from pathlib import Path

import networkx as nx
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

GRAPHML_FILE = Path(__file__).parent / "graph_ipl.graphml"
CSV_FILE = Path(__file__).parent / "past_captains.csv"

load_dotenv()

SHORT_NAMES = {
    "csk": "Chennai Super Kings", "dc": "Delhi Capitals", "gt": "Gujarat Titans",
    "kkr": "Kolkata Knight Riders", "lsg": "Lucknow Super Giants",
    "mi": "Mumbai Indians", "pbks": "Punjab Kings", "rr": "Rajasthan Royals",
    "rcb": "Royal Challengers Bengaluru", "srh": "Sunrisers Hyderabad",
}

PROMPT = PromptTemplate.from_template("""Answer the question using only these facts.
Each fact reads as: source RELATION target.
A WON fact means the team won the IPL title in that year.
You may combine facts and count them.
HAS_NEVER_WON means the team has no title.
CAPTAIN_OF means the CURRENT captain. CAPTAINED ... IN a year is history.
If a fact you use says (estimate), tell the user it is an estimate.
If a season has more than one captain, name all of them.
If the facts do not answer the question, say "I don't know".

Facts:
{facts}

Question: {question}
Answer:""")


def add_past_captains(graph):
    """Add the history from the CSV file to the graph in memory."""
    for row in csv.DictReader(CSV_FILE.open(encoding="utf-8")):
        if row["captain"] not in graph:
            graph.add_node(row["captain"], type="Person")
        if row["team"] not in graph:  # a team that no longer plays
            graph.add_node(row["team"], type="Team")
        graph.add_edge(row["captain"], row["team"], relation="CAPTAINED",
                       season=row["season"], accuracy=row["accuracy"])


def find_names(graph, question):
    """Which nodes does the question mention?"""
    text = question.lower()
    words = set(re.findall(r"[a-z0-9]+", text))
    names = {full for short, full in SHORT_NAMES.items() if short in words}

    for name, info in graph.nodes(data=True):
        if name.lower() in text:
            names.add(name)
        # Also accept a person's last name, such as "Gill"
        elif info["type"] == "Person" and name.split()[-1].lower() in words:
            names.add(name)

    return [name for name in names if name in graph]


def retrieve_facts(graph, question):
    # Collect everything within 2 steps of the names (this allows multi-hop)
    nodes = set()
    names = find_names(graph, question)
    for name in names:
        nodes.update(nx.ego_graph(graph, name, radius=2, undirected=True).nodes)

    # No name found, for example "Which teams never won?": use the whole graph
    part = graph.subgraph(nodes) if nodes else graph

    # History is only needed for some questions, so filter it
    years = re.findall(r"\b20\d\d\b", question)
    asks_history = re.search(r"past|previous|former|history|all captains|led",
                             question.lower())
    asks_person = any(graph.nodes[name]["type"] == "Person" for name in names)

    facts = []
    captains = {}  # (team, season) -> everyone who captained that season
    for source, target, info in part.edges(data=True):
        if info["relation"] != "CAPTAINED":
            facts.append(f"{source} {info['relation']} {target}")
        elif info["season"] in years or (not years and (asks_history or asks_person)):
            captains.setdefault((target, info["season"]), []).append(
                (source, info["accuracy"]))

    # One line per team and season, so two captains don't look like a conflict
    for (team, season), people in captains.items():
        who = " and ".join(sorted(person for person, _ in people))
        note = " (estimate)" if any(a == "estimate" for _, a in people) else ""
        facts.append(f"{who} CAPTAINED {team} IN {season}{note}")

    # Small models are poor at noticing what is missing, so Python states it
    for name, info in part.nodes(data=True):
        relations = [rel for _, _, rel in graph.out_edges(name, data="relation")]
        current = "HOME_GROUND" in relations  # skip teams that no longer play
        asked_about = not names or name in names  # leave out unrelated teams
        if info["type"] == "Team" and current and asked_about and "WON" not in relations:
            facts.append(f"{name} HAS_NEVER_WON an IPL title")

    return sorted(facts)


if __name__ == "__main__":
    graph = nx.read_graphml(GRAPHML_FILE, force_multigraph=True)
    add_past_captains(graph)
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    chain = PROMPT | llm
    print("Ask about the IPL. Press Enter on an empty line to quit.")

    while question := input("\nQuestion: ").strip():
        facts = retrieve_facts(graph, question)
        print(f"Retrieved {len(facts)} facts")
        response = chain.invoke({"facts": "\n".join(facts), "question": question})
        print("Answer:", response.content)
