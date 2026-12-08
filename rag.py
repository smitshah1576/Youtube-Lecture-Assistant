import embedding, vector_store, config, keyword_search, filtering, reranker
import ollama

def rrf(*result_lists, k=60, top_n=config.RERANK_CANDIDATES):
    
    scores = {}
    lookup = {}

    for ids, docs, metas in result_lists:
        for rank, (chunk_id, doc, meta) in enumerate(zip(ids, docs, metas), start=1): #enumerate gives (index, item) pairs starting index from 1 in this case
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
            lookup[chunk_id] = (doc, meta)

    top_ids = sorted(scores, key=scores.get, reverse=True)[:top_n]# .get returns score for the id."sort the ids according to their corresponding score in decsending order"

    fused_docs = [lookup[cid][0] for cid in top_ids]
    fused_metas = [lookup[cid][1] for cid in top_ids]
    return fused_docs, fused_metas



def expand_with_neighbours(collection, video_id, metas, radius=1):
    wanted = set()
    for m in metas:
        n = m["chunk_number"]
        wanted.update(k for k in range(n - radius, n + radius + 1) if k >= 0)

    data = collection.get(ids=[f"{video_id}_{k}" for k in wanted])  # missing ids are skipped
    rows = sorted(zip(data["metadatas"], data["documents"]),
                  key=lambda r: r[0]["chunk_number"])                # get() doesn't keep order

    # Merge consecutive chunks into one passage so nothing is duplicated
    passages = []
    for meta, doc in rows:
        if passages and meta["chunk_number"] == passages[-1]["last"] + 1:
            p = passages[-1]
            p["text"] += " " + doc
            p["end"], p["last"] = meta["end"], meta["chunk_number"]
        else:
            passages.append({"text": doc, "start": meta["start"],
                             "end": meta["end"], "last": meta["chunk_number"]})
    return passages

def retrieve(collection, question, video_id, duration):
    question_embedding = embedding.embed(question)
    where, is_filtered = filtering.build_where(video_id, question, duration)
    
    semantic_docs,semantic_metadata, semantic_ids = vector_store.search(collection, where, question_embedding)
    keyword_docs, keyword_meta_data, keyword_ids = keyword_search.search(collection, where, question)

    if is_filtered and len(set(semantic_ids) | set(keyword_ids)) < config.N_RESULTS:
        fallback = {"video_id": video_id}
        semantic_docs, semantic_metadata, semantic_ids = vector_store.search(collection, fallback, question_embedding)
        keyword_docs, keyword_meta_data, keyword_ids = keyword_search.search(collection, fallback, question)

    retrieved_docs, retrieved_metadata = rrf((semantic_ids,semantic_docs,semantic_metadata), (keyword_ids, keyword_docs, keyword_meta_data))

    #reranking
    retrieved_docs, retrieved_metadata = reranker.rerank(question, retrieved_docs, retrieved_metadata)
    return retrieved_docs, retrieved_metadata


def answer_question(collection, question, video_id, lecture_metadata):

    #apply expansion with neighbour of the retrieved docs
    
    retrieved_docs, retrieved_metadata = retrieve(collection, question, video_id, lecture_metadata["duration"])
    passages = expand_with_neighbours(collection, video_id, retrieved_metadata) # still in accordance with chunk_no
    

    context = ""

    for p in passages:
        context += (
            f"\n\n"
            f"[Timestamp: {p['start']:.0f} to {p['end']:.0f} seconds]\n"
            f"{p['text']}"
        )

    for key, value in lecture_metadata.items():
        
        context += (
            f"\n\n"
            f"[{key}: {value}]"
        )


    # Create RAG prompt

    prompt = f"""
You are answering questions about a YouTube lecture.

Use ONLY the context below.

If the answer is not present in the context,
say "I don't know based on this video."

Context:
{context}


Question:
{question}
"""

    # Generate answer

    answer = ollama.chat(
        model=config.LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={"num_ctx": 8192}
    )

    return answer["message"]["content"], passages