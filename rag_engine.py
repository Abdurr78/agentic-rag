"""Qdrant hybrid index (dense + BM25, fused with RRF) and FlashRank reranking."""
import uuid

from fastembed import SparseTextEmbedding, TextEmbedding
from flashrank import Ranker, RerankRequest
from qdrant_client import QdrantClient, models

from config import CFG

class RagEngine:
    def __init__(self):
        self.client = QdrantClient(path=CFG.qdrant_path)   # embedded, no server
        self.dense = TextEmbedding(CFG.dense_model)
        self.sparse = SparseTextEmbedding(CFG.sparse_model)
        self.ranker = Ranker(model_name=CFG.rerank_model, max_length=512,
                             cache_dir="./models")
        if not self.client.collection_exists(CFG.collection):
            self.client.create_collection(
                CFG.collection,
                vectors_config={"dense": models.VectorParams(
                    size=CFG.dense_dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF)})

    def index(self, chunks: list[dict]) -> int:
        if not chunks:
            return 0
        source = chunks[0]["source"]
        self.client.delete(CFG.collection, models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="source",
                                        match=models.MatchValue(value=source))])))
        texts = [c["text"] for c in chunks]
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{i}")),
                vector={"dense": d.tolist(),
                        "sparse": models.SparseVector(**s.as_object())},
                payload=c)
            for i, (c, d, s) in enumerate(zip(
                chunks, self.dense.embed(texts), self.sparse.embed(texts)))]
        self.client.upsert(CFG.collection, points)
        return len(points)

    def search(self, query: str, hybrid=True, rerank=True) -> list[dict]:
        dense = next(iter(self.dense.query_embed(query))).tolist()
        limit = CFG.candidates if (hybrid or rerank) else CFG.top_k
        if hybrid:
            sparse = next(iter(self.sparse.query_embed(query)))
            result = self.client.query_points(
                CFG.collection,
                prefetch=[
                    models.Prefetch(query=dense, using="dense", limit=CFG.candidates),
                    models.Prefetch(query=models.SparseVector(**sparse.as_object()),
                                    using="sparse", limit=CFG.candidates)],
                query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit)
        else:
            result = self.client.query_points(
                CFG.collection, query=dense, using="dense", limit=limit)
        docs = [dict(p.payload) for p in result.points]
        if rerank and docs:
            passages = [{"id": i, "text": d["text"]} for i, d in enumerate(docs)]
            ranked = self.ranker.rerank(RerankRequest(query=query, passages=passages))
            docs = [{**docs[r["id"]], "score": float(r["score"])} for r in ranked]
        return docs[:CFG.top_k]
