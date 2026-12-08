import re
from rank_bm25 import BM25Okapi
import config

def tokenize(text):
    # Basic normalization: lowercase and keep words/numbers
    return re.findall(r"\b\w+\b", text.lower())



# Build the BM25 index from tokenized passages
def search(collection, where, question, n_results=config.CANDIDATES):

    data = collection.get(where=where)
    if not data["documents"]:
        return [], [], []

    tokenized_chunks = [tokenize(p) for p in data["documents"]]
    bm25 = BM25Okapi(tokenized_chunks) #to score each chunk against the question

    # Search
    scores = bm25.get_scores(tokenize(question))

    # Sort passages by score, highest first
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    order = [i for i in order if scores[i] > 0][:n_results]

    retrieved_ids = [data["ids"][i] for i in order]
    retrieved_docs = [data["documents"][i] for i in order]
    retrieved_metadata = [data["metadatas"][i] for i in order]
    return retrieved_docs, retrieved_metadata, retrieved_ids
        