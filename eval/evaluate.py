import json, csv, os
from types import SimpleNamespace
import youtube, vector_store, rag
from eval.strategies import SETUPS

EVAL_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(EVAL_DIR, "eval_db")
TRANSCRIPTS = os.path.join(EVAL_DIR, "transcripts")
RESULTS     = os.path.join(EVAL_DIR, "results")


def load_snippets(video_id):
    """Fetch once from YouTube, then reuse the cached JSON."""
    path = os.path.join(TRANSCRIPTS, f"{video_id}.json")
    if not os.path.exists(path):
        os.makedirs(TRANSCRIPTS, exist_ok=True)
        snips = youtube.fetch_transcript(video_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([{"text": s.text, "start": s.start, "duration": s.duration} for s in snips], f)
    with open(path, encoding="utf-8") as f:
        # SimpleNamespace gives .text/.start/.duration, so the chunkers work unchanged
        return [SimpleNamespace(**d) for d in json.load(f)]


def is_hit(meta, q):
    return meta["end"] >= q["answer_start"] and meta["start"] <= q["answer_end"]


def main():
    with open(os.path.join(EVAL_DIR, "test_questions.json"), encoding="utf-8") as f:
        questions = json.load(f)

    snippets = {vid: load_snippets(vid) for vid in {q["video_id"] for q in questions}}
    durations = {vid: s[-1].start + s[-1].duration for vid, s in snippets.items()}

    rows = []
    for name, chunker in SETUPS.items():
        collection = vector_store.get_collection(DB_PATH, name=name)

        for vid, snips in snippets.items():              # index once, reuse on later runs
            if not vector_store.has_video(collection, vid):
                vector_store.store_chunks(vid, chunker(snips), collection)

        for q in questions:
            docs, metas = rag.retrieve(collection, q["question"], q["video_id"], durations[q["video_id"]])
            rank = next((r for r, m in enumerate(metas, 1) if is_hit(m, q)), None)
            rows.append({
                "setup": name, "id": q["id"], "type": q["type"],
                "hit": rank is not None,
                "rr": 1 / rank if rank else 0.0,
                "words": sum(len(d.split()) for d in docs),
            })

    # --- save raw results ---
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    # --- summary table ---
    print("\n| Setup | Hit@4 | MRR | Avg words |\n|---|---|---|---|")
    for name in SETUPS:
        r = [x for x in rows if x["setup"] == name]
        print(f"| {name} | {sum(x['hit'] for x in r)}/{len(r)} "
              f"| {sum(x['rr'] for x in r)/len(r):.2f} "
              f"| {sum(x['words'] for x in r)/len(r):.0f} |")

    # --- per-question table (this is where the "why" comes from) ---
    print("\n| Question | Type | " + " | ".join(SETUPS) + " |")
    print("|---|---|" + "---|" * len(SETUPS))
    for q in questions:
        marks = [next(("✓" if x["hit"] else "✗") for x in rows
                      if x["setup"] == s and x["id"] == q["id"]) for s in SETUPS]
        print(f"| {q['id']} | {q['type']} | " + " | ".join(marks) + " |")


if __name__ == "__main__":
    main()