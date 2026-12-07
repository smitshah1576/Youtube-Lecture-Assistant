from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL
import chromadb
import ollama
from urllib.parse import parse_qs, urlparse

def get_video_metadata(url):

    options = {
        "quiet": True,
        "skip_download": True
    }

    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=False)

    metadata = {
        "title": info.get("title"),
        "channel": info.get("channel"),
        "description": info.get("description"),
        "duration": info.get("duration"),
        "upload_date": info.get("upload_date"),
        "thumbnail": info.get("thumbnail"),
        "video_id": info.get("id")
    }

    return metadata

# Configuration
window = 60
overlap = 10
embedding_model = "mxbai-embed-large"
llm_model = "llama3.2"

# Get video ID

video_url = input(
    "Enter YouTube video url: "
)

parsed = urlparse(video_url)
video_id = ''

# Handles https://youtu.be...
if "youtu.be" in parsed.netloc:
    video_id = parsed.path.lstrip("/").split("/")[0]

# Handles https://youtube.com
if "youtube.com" in parsed.netloc:
    if parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v")
        video_id = video_id[0] if video_id else None
    # Also handles /shorts/ID or /embed/ID
    if parsed.path.startswith(("/shorts/", "/embed/")):
        video_id = parsed.path.split("/")[2]

# Fetch transcript
ytt_api = YouTubeTranscriptApi()

try:
    fetched_transcript = ytt_api.fetch(video_id)

except Exception as e:
    print("Transcript error:")
    print(e)
    exit()

"""
FetchedTranscript(
    snippets=[
        FetchedTranscriptSnippet(
            text="Hey there",
            start=0.0,
            duration=1.54,
        ),
        FetchedTranscriptSnippet(
            text="how are you",
            start=1.54,
            duration=4.16,
        ),
        # ...
    ],
    video_id="12345",
    language="English",
    language_code="en",
    is_generated=False,
)
"""


snipps = fetched_transcript.snippets


print(
    f"Fetched {len(snipps)} transcript snippets"
)

# Chunk transcript

chunks = []
i = 0

while i < len(snipps):

    start = snipps[i].start

    j = i


    while (j < len(snipps) and snipps[j].start < start + window):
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


    while (next_i < j and snipps[next_i].start < start + window - overlap):
        next_i += 1


    i = next_i



print(
    f"Created {len(chunks)} chunks"
)

# ChromaDB setup

client = chromadb.PersistentClient(
    path="./chroma_db"
)


collection = client.get_or_create_collection(
    name="youtube_transcripts",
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

# Create embeddings and store

documents = []
embeddings = []
metadatas = []
ids = []


print("Creating embeddings...")


for i, chunk in enumerate(chunks):

    print(
        f"Embedding chunk {i+1}/{len(chunks)}"
    )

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

lecture_metadata = get_video_metadata(video_url)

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

# Question answering loop

while True:

    print("\n---------------------------")

    question = input(
        "Ask a question (q to quit): "
    )


    if question.lower() == "q":
        break

    # Embed question

    response = ollama.embed(
        model=embedding_model,
        input=question
    )


    question_embedding = response["embeddings"][0]


    # Retrieve chunks

    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=4,
        where={
            "video_id":video_id
        }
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
        model=llm_model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )


    print("\n====================")
    print("Answer:")
    print(
        answer["message"]["content"]
    )

    # Show timestamps

    print("\nRelevant timestamps:")

    for metadata in retrieved_metadata:

        print(
            "-",
            metadata["start"],
            "seconds"
        )