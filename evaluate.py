"""Ablation study with RAGAS. Stop the Streamlit app first (Qdrant file lock)."""
import json

import pandas as pd
from langchain_ollama import OllamaEmbeddings
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference,
                           LLMContextRecall, ResponseRelevancy)

from config import CFG
from core_logic import build_graph, generate_answer, json_llm
from rag_engine import RagEngine

engine = RagEngine()
graph = build_graph(engine)

def static(hybrid, rerank):
    def run(q):
        docs = engine.search(q, hybrid=hybrid, rerank=rerank)
        return generate_answer(q, docs), docs
    return run

def agentic(q):
    out = graph.invoke({"question": q})
    return out["answer"], out["relevant"]

SYSTEMS = {"1_traditional_dense": static(False, False), "2_hybrid": static(True, False),
           "3_hybrid_rerank": static(True, True), "4_agentic": agentic}

with open("eval_set.jsonl") as f:
    cases = [json.loads(line) for line in f if line.strip()]

summary = {}
for name, system in SYSTEMS.items():
    rows = []
    for c in cases:
        answer, docs = system(c["question"])
        rows.append({"user_input": c["question"], "reference": c["ground_truth"],
                     "response": answer,
                     "retrieved_contexts": [d["text"] for d in docs] or [""]})
    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=[LLMContextPrecisionWithReference(), LLMContextRecall(), Faithfulness(),
                 FactualCorrectness(), ResponseRelevancy()],
        llm=LangchainLLMWrapper(json_llm),
        embeddings=LangchainEmbeddingsWrapper(OllamaEmbeddings(model=CFG.eval_embed_model)),
        run_config=RunConfig(timeout=600, max_workers=1))
    df = result.to_pandas()
    df.to_csv(f"results_{name}.csv", index=False)
    scores = df.mean(numeric_only=True)
    summary[name] = {**scores.to_dict(), "failed_scores": int(df[scores.index].isna().sum().sum())}

table = pd.DataFrame(summary).T.round(3)
table.to_csv("results_summary.csv")
print(table.to_string())
