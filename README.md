# IPL Knowledge Graph RAG

An IPL knowledge graph that extracts teams, people, stadiums, owners, and seasons
from text, stores the relationships in NetworkX or Neo4j, and answers questions
through a Streamlit interface.

## Features

- Loads and chunks IPL team data from `data/`
- Extracts entities and relationships with OpenAI
- Stores the graph in NetworkX/GraphML or Neo4j
- Adds historical captain data from `past_captains.csv`
- Provides a conversational Streamlit app with NetworkX and Neo4j backends
- Includes Docker support for the Streamlit app

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` in this folder:

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini

# Required only when using Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

## Build the graph

Run these scripts in order:

```bash
python step1_load_documents.py
python step2_extract_entities.py
python step3_map_relationships.py
python step4_store_networkx_ipl.py
```

`step3_map_relationships.py` creates `graph.json`. The NetworkX step creates
`graph_ipl.graphml` and `graph_ipl.png`.

To use Neo4j instead:

```bash
python step4_store_neo4j_ipl.py
python add_past_captains_neo4j.py
```

## Run the app

```bash
streamlit run app_ipl.py
```

Open the URL shown by Streamlit. The app supports both NetworkX and Neo4j
backends.

## Command-line queries

For the NetworkX graph:

```bash
python step5_query_networkx_ipl.py
```

For Neo4j:

```bash
python step5_query_neo4j_ipl.py
```

## Docker

Build and run the Streamlit app:

```bash
docker compose up --build
```

The app is available at `http://localhost:8501`. Docker reads the local `.env`
file through the volume configured in `docker-compose.yml`.

## Project files

- `data/` - IPL team source text
- `step1_load_documents.py` - loads and splits source documents
- `step2_extract_entities.py` - extracts entities with an LLM
- `step3_map_relationships.py` - extracts relationships and writes `graph.json`
- `step4_store_networkx_ipl.py` - creates the NetworkX graph and image
- `step4_store_neo4j_ipl.py` - stores the graph in Neo4j
- `step5_query_networkx_ipl.py` - queries the NetworkX graph
- `step5_query_neo4j_ipl.py` - queries Neo4j
- `app_ipl.py` - Streamlit interface
- `past_captains.csv` - historical captain data
