
# Chunk transcript

def chunk_transcript(snipps, window, overlap):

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
                "start": start,
                "end": snipps[j-1].start + snipps[j-1].duration
            }
        )


        if j == len(snipps):
            break


        next_i = i + 1


        while (next_i < j and snipps[next_i].start < start + window - overlap):
            next_i += 1


        i = next_i

    return chunks