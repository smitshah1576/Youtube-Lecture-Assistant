from youtube_transcript_api import YouTubeTranscriptApi
import chromadb
import ollama


# -----------------------------
# Configuration
# -----------------------------

video_id = "negoPPUbk4M"

window = 60
overlap = 10

embedding_model = "mxbai-embed-large"


# -----------------------------
# Fetch transcript
# -----------------------------

ytt_api = YouTubeTranscriptApi()

try:
    fetched_transcript = ytt_api.fetch(video_id)

except Exception as e:
    print("Could not fetch transcript:")
    print(e)
    exit()


snipps = fetched_transcript.snippets


# -----------------------------
# Create chunks
# -----------------------------

chunks = []

i = 0

while i < len(snipps):

    start = snipps[i].start

    j = i

    while j < len(snipps) and snipps[j].start < start + window:
        j += 1


    text = " ".join(
        s.text.replace("\n", " ")
        for s in snipps[i:j]
    )


    chunks.append(
        {
            "text": text,
            "start": start
        }
    )


    if j == len(snipps):
        break


    next_i = i + 1

    while (
        next_i < j
        and snipps[next_i].start < start + window - overlap
    ):
        next_i += 1


    i = next_i



print(f"Created {len(chunks)} chunks")


# -----------------------------
# Connect to ChromaDB
# -----------------------------

client = chromadb.PersistentClient(
    path="./chroma_db"
)


collection = client.get_or_create_collection(
    name="youtube_transcripts",
    metadata={
        "hnsw:space": "cosine"
    }
)


# -----------------------------
# Generate embeddings
# -----------------------------

documents = []
embeddings = []
metadatas = []
ids = []


for i, chunk in enumerate(chunks):

    print(f"Embedding chunk {i+1}/{len(chunks)}")


    response = ollama.embed(
        model=embedding_model,
        input=chunk["text"]
    )


    documents.append(
        chunk["text"]
    )


    embeddings.append(
        response["embeddings"][0]
    )


    metadatas.append(
        {
            "video_id": video_id,
            "start": chunk["start"],
            "chunk_number": i
        }
    )


    ids.append(
        f"{video_id}_{i}"
    )



# -----------------------------
# Store in ChromaDB
# -----------------------------

collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)


print("\nFinished indexing!")
print(
    "Total chunks in database:",
    collection.count()
)