from flashrank import Ranker, RerankRequest
import config

# Load once when the module is imported. The first run downloads the model;
# building the ONNX session is slow, so don't do it on every question.
_ranker = Ranker(model_name=config.RERANK_MODEL, cache_dir=config.RERANK_CACHE)

def rerank(question, docs, metas, top_n=config.N_RESULTS):
    if not docs:                      # flashrank crashes on an empty list
        return [], []

    candidates = [
        {"id": meta["chunk_number"], "text": doc, "meta": meta}
        for doc, meta in zip(docs, metas)
    ]
    results = _ranker.rerank(RerankRequest(query=question, passages=candidates))[:top_n]

    return [r["text"] for r in results], [r["meta"] for r in results]