"""IPL Knowledge Graph: a web frontend built with Streamlit."""
import os
from pathlib import Path

import altair as alt
import networkx as nx
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

import step5_query_networkx_ipl as nxq

st.set_page_config(page_title="IPL Knowledge Graph", page_icon="🏏", layout="wide")

EXAMPLES = [
    "Who won the IPL in 2015?",
    "CSK captain in 2018?",
    "How many titles has Mumbai Indians won?",
    "Which teams have never won a title?",
]

REWRITE_PROMPT = PromptTemplate.from_template(
    """Rewrite the new question about the IPL so that it makes sense on its own.
Use the conversation to fill in the team, person or year it refers to.
Example: after "Who won in 2015?" answered "Mumbai Indians", the question
"who was the captain?" becomes "Who was the captain of Mumbai Indians in 2015?"
If the question already makes sense on its own, return it unchanged.
Do not answer it. Reply with the question only.

Conversation:
{history}

New question: {question}
Rewritten question:"""
)

# ---------- Images ----------
# The pictures are SVG drawings written as text, so there is nothing to download
IMAGE_DIR = Path(__file__).parent / "images"

TEAM_COLOURS = {
    "Chennai Super Kings": "#F2B705",
    "Delhi Capitals": "#17479E",
    "Gujarat Titans": "#1B2133",
    "Kolkata Knight Riders": "#3A225D",
    "Lucknow Super Giants": "#0B7FAB",
    "Mumbai Indians": "#045093",
    "Punjab Kings": "#C8102E",
    "Rajasthan Royals": "#D6247A",
    "Royal Challengers Bengaluru": "#B3121B",
    "Sunrisers Hyderabad": "#E8601C",
}


def banner_svg():
    lights = "".join(
        f'<rect x="{x - 3}" y="50" width="6" height="90" fill="#64748B"/>'
        f'<rect x="{x - 26}" y="28" width="52" height="24" rx="4" fill="#FEF9C3"/>'
        for x in (90, 1110)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 220">
<rect width="1200" height="220" rx="18" fill="#0B1F4D"/>
{lights}
<ellipse cx="600" cy="245" rx="640" ry="120" fill="#1E3A8A"/>
<ellipse cx="600" cy="262" rx="560" ry="112" fill="#15803D"/>
<rect x="560" y="162" width="80" height="58" fill="#D6B47C"/>
<g stroke="#FFFFFF" stroke-width="4"><path d="M588 150v24M600 150v24M612 150v24"/></g>
<circle cx="520" cy="178" r="11" fill="#DC2626"/>
<text x="600" y="82" text-anchor="middle" font-family="sans-serif" font-size="48"
 font-weight="bold" fill="#FFFFFF">IPL Knowledge Graph</text>
<text x="600" y="118" text-anchor="middle" font-family="sans-serif" font-size="20"
 fill="#FDBA74">Teams, champions and captains, 2008 to 2026</text>
</svg>"""


TROPHY_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 130">
<path d="M30 14h60v30c0 22-13 36-30 36S30 66 30 44z" fill="#F5B301"/>
<path d="M30 24H14c0 20 8 30 22 32M90 24h16c0 20-8 30-22 32" fill="none"
 stroke="#F5B301" stroke-width="7"/>
<path d="M54 78h12v22H54z" fill="#D99A00"/>
<rect x="36" y="98" width="48" height="12" rx="3" fill="#D99A00"/>
<rect x="28" y="110" width="64" height="14" rx="3" fill="#0B1F4D"/>
<path d="M60 26l5 11 12 1-9 8 3 12-11-6-11 6 3-12-9-8 12-1z" fill="#FFFFFF"/>
</svg>"""

BAT_BALL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 120">
<g transform="rotate(40 70 60)">
<rect x="64" y="4" width="12" height="36" rx="5" fill="#1D4ED8"/>
<rect x="56" y="36" width="28" height="78" rx="9" fill="#D6A866"/>
</g>
<circle cx="128" cy="84" r="20" fill="#DC2626"/>
<path d="M116 68q18 16 24 32" fill="none" stroke="#FFFFFF" stroke-width="3"
 stroke-dasharray="4 3"/>
</svg>"""


def team_image(team):
    """Your own images/<team name>.png if there is one, else a drawn badge."""
    own = IMAGE_DIR / f"{team}.png"
    if own.exists():
        return str(own)
    short = {"Punjab Kings": "PBKS", "Sunrisers Hyderabad": "SRH"}
    initials = short.get(team) or "".join(word[0] for word in team.split())
    colour = TEAM_COLOURS.get(team, "#475569")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 130">
<path d="M60 4l52 18v44c0 30-24 48-52 60C32 114 8 96 8 66V22z" fill="{colour}"
 stroke="#0F172A" stroke-width="4"/>
<text x="60" y="74" text-anchor="middle" font-family="sans-serif" font-size="32"
 font-weight="bold" fill="#FFFFFF">{initials}</text>
</svg>"""


# cache_resource: build these once, not on every click
@st.cache_resource
def load_graph():
    graph = nx.read_graphml(nxq.GRAPHML_FILE, force_multigraph=True)
    nxq.add_past_captains(graph)
    return graph


@st.cache_resource
def load_llm():
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)


@st.cache_resource
def load_neo4j_chain():
    from step5_query_neo4j_ipl import build_chain  # only needed for Neo4j
    return build_chain()


def make_standalone(question, messages):
    """Turn a follow-up question into a complete one, using the chat so far."""
    if not messages:
        return question
    # The last 3 questions and answers are enough, and keep the cost low
    history = "\n".join(f"{m['role']}: {m['text']}" for m in messages[-6:])
    chain = REWRITE_PROMPT | load_llm()
    return chain.invoke({"history": history, "question": question}).content.strip()


def answer(question, backend):
    """Return (answer text, how it was found)."""
    if backend == "Neo4j":
        response = load_neo4j_chain().invoke({"query": question})
        steps = response["intermediate_steps"]
        details = f"Cypher:\n{steps[0]['query']}\n\nResults:\n{steps[1]['context']}"
        return response["result"], details

    facts = nxq.retrieve_facts(load_graph(), question)
    chain = nxq.PROMPT | load_llm()
    response = chain.invoke({"facts": "\n".join(facts), "question": question})
    return response.content, "\n".join(facts)


def targets(graph, team, relation):
    return [t for _, t, r in graph.out_edges(team, data="relation") if r == relation]


def sources(graph, team, relation):
    return [s for s, _, r in graph.in_edges(team, data="relation") if r == relation]


def team_diagram(graph, team):
    """A small picture of one team, written in the DOT graph language."""
    lines = [
        "digraph {", 'rankdir=LR; bgcolor="transparent";',
        'node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#94A3B8"];',
        'edge [color="#64748B", fontsize=10];',
        f'"{team}" [fillcolor="#FDBA74"];',
    ]
    for relation in ("CAPTAIN_OF", "COACH_OF"):
        for name in sources(graph, team, relation):
            lines.append(f'"{name}" -> "{team}" [label="{relation}"];')
    for relation in ("HOME_GROUND", "OWNED_BY"):
        for name in targets(graph, team, relation):
            lines.append(f'"{team}" -> "{name}" [label="{relation}"];')
    return "\n".join(lines + ["}"])


if not nxq.GRAPHML_FILE.exists():
    st.error("graph_ipl.graphml is missing. Run: python step4_store_networkx_ipl.py")
    st.stop()

graph = load_graph()
winners = sorted(
    ((year, team) for team, year, r in graph.edges(data="relation") if r == "WON"),
    reverse=True,
)
teams = sorted(n for n, kind in graph.nodes(data="type") if kind == "Team")

# ---------- Sidebar ----------
with st.sidebar:
    st.image(BAT_BALL_SVG, width=160)
    st.header("⚙️ Settings")
    backend = st.radio("Graph storage", ["NetworkX", "Neo4j"])
    if st.button("Clear chat"):
        st.session_state.messages = []

# ---------- Header ----------
st.image(banner_svg(), width="stretch")

first, second, third = st.columns([1, 1, 3])  # wider for the team name
first.metric("Teams", len(teams), border=True)
second.metric("Seasons", len(winners), border=True)
if winners:
    third.metric(f"Champion {winners[0][0]}", winners[0][1], border=True)

chat_tab, team_tab, champions_tab = st.tabs(["💬 Ask", "🧢 Teams", "🏆 Champions"])

# ---------- Chat ----------
with chat_tab:
    messages = st.session_state.setdefault("messages", [])
    history = st.container(height=330)

    clicked = None
    columns = st.columns(2)
    for number, example in enumerate(EXAMPLES):
        if columns[number % 2].button(example, width="stretch"):
            clicked = example
    question = st.chat_input("Ask a question about the IPL") or clicked

    with history:
        if not messages and not question:
            st.info("Type a question below, or click an example.")
        for message in messages:
            with st.chat_message(message["role"]):
                st.write(message["text"])
                if message.get("details"):
                    with st.expander("How this was found"):
                        st.code(message["details"], language=None)

        if question:
            st.chat_message("user").write(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching the knowledge graph..."):
                    try:
                        full_question = make_standalone(question, messages)
                        text, details = answer(full_question, backend)
                        details = f"Question searched: {full_question}\n\n{details}"
                    except Exception as error:
                        text, details = f"Could not answer: {error}", ""
                st.write(text)
                if details:
                    with st.expander("How this was found"):
                        st.code(details, language=None)
            messages.append({"role": "user", "text": question})
            messages.append({"role": "assistant", "text": text, "details": details})

# ---------- Teams ----------
with team_tab:
    current = [t for t in teams if targets(graph, t, "HOME_GROUND")]
    # A row of badges, five to a line
    for start in range(0, len(current), 5):
        for column, name in zip(st.columns(5), current[start:start + 5]):
            column.image(team_image(name), width=70)
            column.caption(name)

    team = st.selectbox("Choose a team", current)
    years = sorted(targets(graph, team, "WON"))

    left, middle, right = st.columns(3)
    left.metric("Captain", ", ".join(sources(graph, team, "CAPTAIN_OF")), border=True)
    middle.metric("Coach", ", ".join(sources(graph, team, "COACH_OF")), border=True)
    right.metric("Titles", len(years), ", ".join(years) or None,
                 delta_color="off", delta_arrow="off", border=True)
    st.graphviz_chart(team_diagram(graph, team))

    st.subheader("Captains by season")
    captains = [
        {"Season": info["season"], "Captain": person, "Source": info["accuracy"]}
        for person, _, info in graph.in_edges(team, data=True)
        if info["relation"] == "CAPTAINED"
    ]
    captains.sort(key=lambda row: row["Season"], reverse=True)
    st.dataframe(captains, hide_index=True, width="stretch")

# ---------- Champions ----------
with champions_tab:
    if winners:
        year, name = winners[0]
        trophy, badge, words = st.columns([1, 1, 5], vertical_alignment="center")
        trophy.image(TROPHY_SVG, width=100)
        badge.image(team_image(name), width=90)
        words.subheader(f"{name}: champions {year}")

    left, right = st.columns(2)
    left.dataframe(
        [{"Season": year, "Champion": team} for year, team in winners],
        hide_index=True, width="stretch", height=700,
    )
    counts = {}
    for _, name in winners:
        counts[name] = counts.get(name, 0) + 1
    chart = alt.Chart(
        alt.Data(values=[{"Team": t, "Titles": n} for t, n in counts.items()])
    ).mark_bar(color="#1D4ED8").encode(
        x=alt.X("Titles:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Team:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
    )
    right.altair_chart(chart.properties(height=320), width="stretch")
