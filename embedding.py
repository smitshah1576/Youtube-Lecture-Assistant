import config, ollama


def embed(text):
    """Return the embedding vector (list of floats) for a piece of text."""
    response = ollama.embed(
        model=config.EMBEDDING_MODEL,
        input=text
    )
    return response["embeddings"][0]
