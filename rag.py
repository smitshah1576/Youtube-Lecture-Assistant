import embedding, vector_store, config
import ollama

def answer_question(collection, question, video_id, lecture_metadata):
    
    question_embedding = embedding.embed(question)
    retrieved_docs, retrieved_metadata = vector_store.search(collection, video_id, question_embedding)

    # Create context for LLM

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