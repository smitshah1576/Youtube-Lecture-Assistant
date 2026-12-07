import sys
import config, youtube, chunking, vector_store, rag



def main():

    video_url = input("Enter YouTube video url: ")

    try:
        video_id = youtube.extract_video_id(video_url)
        snippets = youtube.fetch_transcript(video_id)
    except (ValueError, youtube.TranscriptError) as e:
        print(e)
        sys.exit(1)

    print(f"Fetched {len(snippets)} transcript snippets")


    collection = vector_store.get_collection(config.CHROMA_PATH)
    if vector_store.has_video(collection, video_id):
        print("Already indexed, skipping ingestion")
    else:
        chunks = chunking.chunk_transcript(snippets, config.WINDOW, config.OVERLAP)
        print(f"Created {len(chunks)} chunks")
        vector_store.store_chunks(video_id, chunks, collection)


    lecture_metadata = youtube.get_video_metadata(video_url)

    # Question answering loop

    while True:

        print("\n---------------------------")

        question = input("Ask a question (q to quit): ")


        if question.lower() == "q":
            break

        # Embed question

        answer, retrieved_metadata = rag.answer_question(collection, question, video_id, lecture_metadata)


        print("\n====================")
        print("Answer:")
        print(answer)

        # Show timestamps

        print("\nRelevant timestamps:")

        for chunk_meta in retrieved_metadata:

            print(
                "-",
                chunk_meta["start"],
                "seconds"
            )

if __name__ == "__main__":
    main()