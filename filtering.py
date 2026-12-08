import re

TIME = r"(\d{1,2}:\d{2}(?::\d{2})?)"          # 12:30 or 1:02:30
MINS = r"(\d+)\s*(?:minutes?|mins?)"           # 10 minutes / 10 min
WHOLE = r"(?:video|lecture|talk|class)"

def to_seconds(ts):
    secs = 0
    for part in ts.split(":"):
        secs = secs * 60 + int(part)
    return secs

def parse_time_range(question, duration):
    q = question.lower()

    # Order matters: check the most specific patterns first
    if m := re.search(rf"between\s+{TIME}\s+and\s+{TIME}", q):
        return to_seconds(m.group(1)), to_seconds(m.group(2))
    if m := re.search(rf"first\s+{MINS}", q):
        return 0, int(m.group(1)) * 60
    if m := re.search(rf"(?:after|from)\s+{TIME}", q):
        return to_seconds(m.group(1)), duration or float("inf")
    if m := re.search(rf"before\s+{TIME}", q):
        return 0, to_seconds(m.group(1))
    if m := re.search(rf"(?:at|around|near)\s+{TIME}", q):
        t = to_seconds(m.group(1))
        return max(0, t - 60), t + 60

    # Rules below need the video's duration
    if not duration:
        return None
    if m := re.search(rf"last\s+{MINS}", q):
        return max(0, duration - int(m.group(1)) * 60), duration
    if re.search(rf"(?:beginning|start|intro\w*)\s+of\s+the\s+{WHOLE}", q):
        return 0, 0.15 * duration
    if re.search(rf"(?:end|conclusion)\s+of\s+the\s+{WHOLE}", q):
        return 0.85 * duration, duration
    return None

def build_where(video_id, question, duration):
    base = {"video_id": video_id}
    rng = parse_time_range(question, duration)
    if rng is None:
        return base, False
    lo, hi = rng
    # overlap test: chunk ends after lo AND starts before hi
    return {"$and": [base, {"end": {"$gte": lo}}, {"start": {"$lte": hi}}]}, True