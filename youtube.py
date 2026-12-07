from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL
from urllib.parse import parse_qs, urlparse

def extract_video_id(video_url):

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
            parts = parsed.path.split("/")
            video_id = parts[2] if len(parts) > 2 else None

    if video_id:
        return video_id
    else:
        raise ValueError(f"Not a valid YouTube URL: {video_url!r}")

class TranscriptError(Exception):
    """Raised when a video's transcript cannot be fetched."""


def fetch_transcript(video_id):
    try:
        return YouTubeTranscriptApi().fetch(video_id).snippets
    except Exception as e:
        raise TranscriptError(
            f"Could not fetch transcript for {video_id}: {e}"
        ) from e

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