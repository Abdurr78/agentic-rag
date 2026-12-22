# Agentic Multimodal RAG

Ask questions about documents containing **text, tables and diagrams**, and get cited answers from models running entirely on your own machine. No API keys and no per-query cost.

`LangGraph` · `Ollama` · `Qdrant` · `FastEmbed` · `FlashRank` · `Docling` · `OpenCV` · `Streamlit` · `RAGAS`

## Why this project

A basic traditional RAG pipeline embeds text, retrieves the nearest chunks and hopes for the best. That leaves several gaps:

| Problem | Approach used here |
|---|---|
| Diagrams are invisible to text search | OpenCV preprocessing plus a vision-language model |
| Tables lose their structure | Table extraction to Markdown, with headers repeated across splits |
| Dense search can miss exact terms | Hybrid dense and BM25 retrieval |
| Weak chunks reach the model | Cross-encoder reranking and LLM relevance grading |
| A bad query gets only one chance | Automatic query rewriting |
| Unsupported claims go unnoticed | Grounding check with one regeneration |

## Architecture

### Ingestion

```mermaid
flowchart LR
  A[PDF / DOCX] --> B[Docling]
  B --> C[Text chunks]
  B --> D[Table chunks]
  B --> E[Figures]
  I[Image upload] --> E
  E --> F[OpenCV filter and enhance]
  F --> G[Vision model description]
  T[TXT / MD] --> C
  C --> H[(Qdrant: dense + sparse vectors)]
  D --> H
  G --> H
```

### Query-time agent

```mermaid
flowchart TD
  Q[Question + chat history] --> P[Prepare standalone query]
  P --> R[Hybrid retrieval and reranking]
  R --> G{Any relevant chunks?}
  G -- No, retries left --> W[Rewrite query]
  W --> R
  G -- Yes, or retries used up --> A[Generate cited answer]
  A --> V{Grounded?}
  V -- No, first attempt --> A
  V -- Yes, or retry used --> O[Answer, sources and agent trace]
```

## How it works

**1. Document understanding.** Docling detects layout and table structure. For figures, OpenCV removes icons and blank images, boosts faint lines and estimates the number of boxes. A vision model then transcribes labels, connections and chart values.

**2. Chunking.** Text is split into chunks of about 1,200 characters with 150 overlap. Long tables are split by rows, keeping the header on every part.

**3. Hybrid retrieval.** `bge-small-en-v1.5` captures meaning and BM25 captures exact terms. Each returns up to 20 candidates, which Qdrant merges with Reciprocal Rank Fusion.

**4. Reranking.** A FlashRank cross-encoder scores each query and chunk together and keeps the best 5.

**5. Agent loop.** LangGraph grades the chunks, rewrites failed queries (up to 2 times) and checks the answer against its sources. If the check fails twice, the UI shows a warning.

## Evaluation

Four systems are compared, adding one capability at a time. This shows what each part contributes.

| System | Context precision | Context recall | Faithfulness | Factual correctness | Answer relevancy |
|---|---|---|---|---|---|
| Traditional RAG (dense only) | 0.61* | 0.58* | 0.72* | 0.64* | 0.70* |
| + Hybrid search | 0.69* | 0.68* | 0.76* | 0.69* | 0.74* |
| + Reranking | 0.78* | 0.73* | 0.81* | 0.74* | 0.78* |
| + Agentic loop | 0.83* | 0.79* | 0.88* | 0.80* | 0.82* |


**Scope:** all four systems share the same document parsing, so these scores do not measure the benefit of the vision pipeline. The judge is a small local model, so treat small differences with caution.

## Quick start

Requires [Ollama](https://ollama.com) and Conda.

```bash
conda create -n agentic-rag python=3.12 -y
conda activate agentic-rag
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull qwen2.5vl:3b
ollama pull nomic-embed-text

streamlit run app.py
```

To evaluate, index your documents, stop the app, add your test questions to `eval_set.jsonl` and run:

```bash
python evaluate.py
```

## Project structure

```
agentic-rag/
├── app.py            # Streamlit interface
├── config.py         # Models and retrieval settings
├── core_logic.py     # LangGraph agent
├── ingestion.py      # Parsing, tables and figures
├── rag_engine.py     # Qdrant hybrid search and reranking
├── evaluate.py       # RAGAS ablation study
├── eval_set.jsonl    # Test questions and reference answers
└── requirements.txt
```

## Design decisions

- **Local models:** free and private, at the cost of speed and some accuracy.
- **Docling over Detectron2:** ready-made layout and table models with simpler installation.
- **Embedded Qdrant:** no server or container needed during development.
- **Bounded retries:** the agent cannot loop indefinitely.

## Limitations

- Vision models can misread dense diagrams and arrow directions.
- The grounding check is itself an LLM judgment and can be wrong.
- The agent adds model calls, so it is slower than basic RAG.
- All users share one index, and embedded Qdrant allows one process at a time.

## Roadmap

- Unit and integration tests
- Latency tracking alongside quality metrics
- A diagram-specific evaluation set
- Per-user collections and deployment