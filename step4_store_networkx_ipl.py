"""Step 4 (IPL): store the graph with NetworkX and draw it."""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

FOLDER = Path(__file__).parent
GRAPH_FILE = FOLDER / "graph.json"
GRAPHML_FILE = FOLDER / "graph_ipl.graphml"
IMAGE_FILE = FOLDER / "graph_ipl.png"

COLOURS = {
    "Team": "orange",
    "Person": "lightblue",
    "Stadium": "lightgreen",
    "Owner": "plum",
    "Season": "khaki",
}


def build_graph(data):
    graph = nx.MultiDiGraph()
    for entity in data["entities"]:
        graph.add_node(entity["name"], type=entity["type"])
    for rel in data["relationships"]:
        graph.add_edge(rel["source"], rel["target"], relation=rel["relation"])
    return graph


def team_layout(graph):
    """Put each team in its own cell of a grid, with its details around it."""
    position = {}
    teams = [n for n, info in graph.nodes(data=True) if info["type"] == "Team"]

    for index, team in enumerate(teams):
        row, column = divmod(index, 3)  # 3 teams in each row
        x, y = column * 3.6, -row * 2.8
        position[team] = (x, y)

        details = sorted(set(nx.all_neighbors(graph, team)))
        for number, name in enumerate(details):
            angle = 0.4 + 2 * math.pi * number / len(details)  # 0.4: avoid overlaps
            position[name] = (x + 1.35 * math.cos(angle), y + 1.05 * math.sin(angle))

    return position


def draw_graph(graph):
    plt.figure(figsize=(20, 20))
    position = team_layout(graph)

    colours = [COLOURS[graph.nodes[name]["type"]] for name in graph.nodes]
    nx.draw_networkx_nodes(graph, position, node_color=colours, node_size=700)
    nx.draw_networkx_edges(graph, position, edge_color="gray", node_size=700)
    nx.draw_networkx_labels(graph, position, font_size=8)
    nx.draw_networkx_edge_labels(
        nx.DiGraph(graph),
        position,
        edge_labels={(s, t): info["relation"]
                     for s, t, info in graph.edges(data=True)},
        font_size=6,
    )

    # A legend that explains the colours
    for kind, colour in COLOURS.items():
        plt.scatter([], [], c=colour, s=150, label=kind)
    plt.legend(fontsize=14, loc="lower right")

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(IMAGE_FILE, dpi=150)


if __name__ == "__main__":
    data = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
    graph = build_graph(data)

    print(f"NetworkX graph: {graph.number_of_nodes()} nodes and "
          f"{graph.number_of_edges()} relationships")

    nx.write_graphml(graph, GRAPHML_FILE)  # step 5 reads this file
    draw_graph(graph)
    print(f"Saved {GRAPHML_FILE.name} and {IMAGE_FILE.name}")