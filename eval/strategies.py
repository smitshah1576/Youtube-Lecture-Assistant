import chunking

def chunk_by_words(snipps, max_words, overlap_words):
    chunks = []
    i = 0
    while i < len(snipps):
        # grow the chunk snippet by snippet until it reaches max_words
        j, words = i, 0
        while j < len(snipps) and words < max_words:
            words += len(snipps[j].text.split())
            j += 1

        last = snipps[j - 1]
        chunks.append({
            "text": " ".join(s.text.replace("\n", " ") for s in snipps[i:j]),
            "start": snipps[i].start,
            "end": last.start + last.duration,
        })
        if j == len(snipps):
            break

        # step back from j until ~overlap_words are covered; next chunk starts there
        k, back = j, 0
        while k > i + 1 and back < overlap_words:
            k -= 1
            back += len(snipps[k].text.split())
        i = k            # k > i guaranteed, so the loop always moves forward
    return chunks


SETUPS = {
    "time_60_10":   lambda s: chunking.chunk_transcript(s, 60, 10),
    "time_120_20":  lambda s: chunking.chunk_transcript(s, 120, 20),
    "words_150_25": lambda s: chunk_by_words(s, 150, 25),
    "words_300_50": lambda s: chunk_by_words(s, 300, 50),
}