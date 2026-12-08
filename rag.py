import embedding, vector_store, config, keyword_search, filtering
import ollama

def rrf(*result_lists, k=60, top_n=config.N_RESULTS):
    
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


def answer_question(collection, question, video_id, lecture_metadata):
    
    question_embedding = embedding.embed(question)
    where, is_filtered = filtering.build_where(video_id, question, lecture_metadata["duration"])
    
    semantic_docs,semantic_metadata, semantic_ids = vector_store.search(collection, where, question_embedding)
    keyword_docs, keyword_meta_data, keyword_ids = keyword_search.search(collection, where, question)

    if is_filtered and len(set(semantic_ids) | set(keyword_ids)) < config.N_RESULTS:
        semantic_docs,semantic_metadata, semantic_ids = vector_store.search(collection, video_id, question_embedding, {"video_id": video_id})
        keyword_docs, keyword_meta_data, keyword_ids = keyword_search.search(collection, video_id, question, {"video_id": video_id})

    retrieved_docs, retrieved_metadata = rrf((semantic_ids,semantic_docs,semantic_metadata), (keyword_ids, keyword_docs, keyword_meta_data))

    context = ""

    for i, doc in enumerate(retrieved_docs):

        timestamp = retrieved_metadata[i]["start"]

        context += (
            f"\n\n"
            f"[Timestamp: {timestamp} seconds]\n"
            f"{doc}"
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
        ]
    )

    return answer["message"]["content"], retrieved_metadata