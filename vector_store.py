import chromadb
import config, embedding

def get_collection(path=config.CHROMA_PATH):

    client = chromadb.PersistentClient(
        path=path
    )


    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine"
        }
    )

# collection2 = client.get_or_create_collection(
#     name="lecture_metadata"
#     metadata={
#         "hnsw:space": "cosine"
#     }
# )

def store_chunks(video_id, chunks, collection):
    # Create embeddings and store

    documents = []
    embeddings = []
    metadatas = []
    ids = []


    print("Creating embeddings...")


    for i, chunk in enumerate(chunks):

        print(f"Embedding chunk {i+1}/{len(chunks)}")

        documents.append(chunk["text"])


        embeddings.append(embedding.embed(chunk["text"]))


        metadatas.append(
            {
                "video_id": video_id,
                "start": chunk["start"],
                "end": chunk["end"],
                "chunk_number": i
            }
        )


        ids.append(
            f"{video_id}_{i}"
        )

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    # collection2.upsert(
    #     ids=[
    #         lecture_metadata["video_id"]
    #     ],

    #     documents=[
    #     f"""
    #     Title: {lecture_metadata["title"]}

    #     Channel: {lecture_metadata["channel"]}

    #     Description:
    #     {lecture_metadata["description"]}
    #     """
    #     ],

    #     metadatas=[
    #         {
    #             "duration": lecture_metadata["duration"],
    #             "upload_date": lecture_metadata["upload_date"],
    #             "url": lecture_metadata["url"]
    #         }
    #     ]
    # )


    print("Stored in ChromaDB")

def search(collection, where, question_embedding, n_results=config.CANDIDATES):
    # Retrieve chunks
    
    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=n_results,
        where=where
    
    )

    # for doc in results["documents"][0]:
    #     print(doc)


    # results2 = collection2.query(
    #     query_embeddings=[
    #         question_embedding
    #     ],
    #     n_results=3
    # )


    retrieved_docs = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]
    retrieved_ids = results["ids"][0]

    return retrieved_docs, retrieved_metadata, retrieved_ids

def has_video(collection, video_id):
    return bool(collection.get(where={"video_id": video_id}, limit=1)["ids"])