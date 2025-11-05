from __future__ import annotations

import re
import glob
import os
import tempfile
from typing import List, Dict, Optional, Tuple

# youtube-transcript-api has been stable, but offer fallbacks across versions
try:
    from youtube_transcript_api import YouTubeTranscriptApi
    from youtube_transcript_api._errors import (  # type: ignore
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
        TooManyRequests,
    )
except Exception:  # pragma: no cover - very old/new versions
    from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore
    TranscriptsDisabled = Exception  # type: ignore
    NoTranscriptFound = Exception  # type: ignore
    VideoUnavailable = Exception  # type: ignore
    TooManyRequests = Exception  # type: ignore

# Optional yt-dlp fallback
try:
    import yt_dlp as ytdlp  # type: ignore
except Exception:  # pragma: no cover
    ytdlp = None  # type: ignore


def extract_video_id(url_or_id: str) -> str:
    """Extract a YouTube video ID from URL or return as-is if already an ID.

    Supports typical formats:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - https://www.youtube.com/embed/VIDEO_ID
    - Plain 11-char ID
    """
    candidate = url_or_id.strip()
    # If it's already an 11-char ID
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", candidate):
        return candidate

    patterns = [
        r"(?:v=)([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"/embed/([a-zA-Z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, candidate)
        if m:
            return m.group(1)
    # Fallback: last path segment if looks like ID
    tail = candidate.rstrip('/').split('/')[-1]
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", tail):
        return tail
    raise ValueError(f"Could not extract YouTube video ID from: {url_or_id}")


def _join_transcript(transcript_items: List[Dict]) -> Tuple[str, List[Dict]]:
    """Join transcript items into one text and return items with index."""
    lines = []
    items_with_index = []
    for idx, it in enumerate(transcript_items):
        text = (it.get("text") or "").strip()
        if not text:
            continue
        lines.append(text)
        enriched = dict(it)
        enriched["index"] = idx
        items_with_index.append(enriched)
    full_text = "\n".join(lines)
    return full_text, items_with_index


def fetch_transcript(
    url_or_id: str,
    languages: Optional[List[str]] = None,
    allow_translation: bool = True,
) -> Tuple[str, List[Dict]]:
    """
    Fetch a YouTube transcript and return (full_text, items).

    - Tries exact-language transcripts first (languages or ['en']).
    - If not found and allow_translation=True, tries translated transcripts.
    - Is robust to youtube-transcript-api differences by attempting
      list_transcripts() first and falling back to get_transcript().

    Raises exceptions when unavailable or rate-limited.
    """
    vid = extract_video_id(url_or_id)
    langs = languages or ["en"]

    # Try using list_transcripts() API (newer, more flexible) if available
    if hasattr(YouTubeTranscriptApi, "list_transcripts"):
        try:
            transcripts = YouTubeTranscriptApi.list_transcripts(vid)  # type: ignore[attr-defined]
            # Try to find exact transcript in preferred languages
            try:
                t = transcripts.find_transcript(langs)
                items = t.fetch()
                return _join_transcript(items)
            except Exception:
                if allow_translation:
                    try:
                        t = transcripts.find_transcript(transcripts._manually_created_languages)  # type: ignore[attr-defined]
                    except Exception:
                        # Fall back to any available transcript to translate
                        t = next(iter(transcripts), None)  # type: ignore
                    if t is not None and hasattr(t, "translate"):
                        try:
                            t_en = t.translate(langs[0])
                            items = t_en.fetch()
                            return _join_transcript(items)
                        except Exception:
                            pass
            # If we reached here, list_transcripts path failed to return
        except (TranscriptsDisabled, VideoUnavailable, TooManyRequests) as e:
            raise e
        except Exception:
            # Fall back to get_transcript()
            pass

    # Fallback path(s): older get_transcript API or plural get_transcripts
    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        try:
            items = YouTubeTranscriptApi.get_transcript(vid, languages=langs)  # type: ignore[attr-defined]
            return _join_transcript(items)
        except NoTranscriptFound:
            if allow_translation:
                try:
                    # try any language as a last resort
                    items = YouTubeTranscriptApi.get_transcript(vid)  # type: ignore[attr-defined]
                    return _join_transcript(items)
                except Exception as e:
                    raise e
            raise
        except (TranscriptsDisabled, VideoUnavailable, TooManyRequests) as e:
            raise e

    # Final fallback: get_transcripts for multiple IDs, then pick this video
    if hasattr(YouTubeTranscriptApi, "get_transcripts"):
        try:
            res = YouTubeTranscriptApi.get_transcripts([vid], languages=langs)  # type: ignore[attr-defined]
            # res may be a dict or a (dict, errors) tuple depending on version
            data = res[0] if isinstance(res, tuple) else res
            items = None
            if isinstance(data, dict):
                items = data.get(vid)
                if items is None and len(data) > 0:
                    # take any available transcript
                    items = next(iter(data.values()))
            if items:
                return _join_transcript(items)
        except (TranscriptsDisabled, VideoUnavailable, TooManyRequests) as e:
            raise e
        except Exception:
            pass

    # Try yt-dlp fallback if available
    last_error = None
    try:
        if ytdlp is not None:
            text, items = _fetch_with_ytdlp(vid, langs)
            if text:
                return text, items
    except Exception as e:
        # Log but don't fail if yt-dlp also unavailable
        import sys
        print(f"[yt-dlp fallback failed]: {e}", file=sys.stderr)
        last_error = str(e)

    # If all strategies fail
    err_msg = "Could not fetch transcript with available methods (youtube-transcript-api and yt-dlp fallbacks)."
    if last_error:
        err_msg += f" Last error: {last_error}"
    raise NoTranscriptFound(err_msg)


def _fetch_with_ytdlp(video_id: str, languages: List[str]) -> Tuple[str, List[Dict]]:
    """Use yt-dlp to download subtitles (manual or auto) and parse WebVTT into transcript items.

    Returns (full_text, items). Raises on hard failures.
    """
    if ytdlp is None:
        raise RuntimeError("yt-dlp not installed")

    url = f"https://www.youtube.com/watch?v={video_id}"
    tmpdir = tempfile.mkdtemp(prefix="yt_subs_")

    # Try preferred languages; yt-dlp expects lowercase language codes
    # Don't request 'all' to avoid rate limits
    langs = [l.lower() for l in languages] if languages else ["en"]

    ydl_opts = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitlesformat": "vtt",
        "subtitleslangs": langs,  # only request specific languages
        "outtmpl": os.path.join(tmpdir, f"%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "http_headers": {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        },
        "sleep_interval": 1,  # be gentle with rate limits
    }

    try:
        # Run download to fetch only subtitles
        with ytdlp.YoutubeDL(ydl_opts) as ydl:  # type: ignore
            # Some versions need download() to actually write subtitles when skip_download=True
            ydl.download([url])
    except Exception as e:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        err_msg = str(e)
        if "429" in err_msg or "Too Many Requests" in err_msg:
            raise RuntimeError(
                f"YouTube rate limit (429). Please wait a few minutes before trying again. "
                f"You can also try a different video or check if subtitles are available directly on YouTube."
            )
        raise RuntimeError(f"yt-dlp download failed: {e}")

    # Find any VTT file for this video id
    vtts = glob.glob(os.path.join(tmpdir, f"{video_id}*.vtt"))
    # If none, try any vtt written
    if not vtts:
        vtts = glob.glob(os.path.join(tmpdir, "*.vtt"))
    if not vtts:
        # cleanup temp dir before raising
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise NoTranscriptFound(f"yt-dlp did not produce any subtitle files in {tmpdir}. Video may not have subtitles or they are disabled.")

    # Prefer en if multiple
    def _pref_key(path: str) -> int:
        base = os.path.basename(path).lower()
        return 0 if any(lang in base for lang in ("en", "english")) else 1

    vtts.sort(key=_pref_key)
    vtt_file = vtts[0]

    items = _parse_webvtt(vtt_file)
    
    # cleanup temp dir
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    
    text, items = _join_transcript(items)
    return text, items


def _parse_webvtt(path: str) -> List[Dict]:
    """Minimal WebVTT parser -> list of items {text, start, duration}.

    We avoid extra deps; parse cues of the form:
    00:00:01.000 --> 00:00:03.000
    Text line 1
    Text line 2
    """
    def to_seconds(ts: str) -> float:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s.replace(",", "."))

    items: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or "-->" not in line:
            continue
        # Time range line
        try:
            left, right = [x.strip() for x in line.split("-->")]
            start = to_seconds(left)
            end = to_seconds(right.split(" ")[0])
        except Exception:
            # skip malformed
            continue
        # Gather text lines until blank
        texts: List[str] = []
        while i < len(lines) and lines[i].strip():
            texts.append(lines[i].strip())
            i += 1
        # Skip the blank separator
        while i < len(lines) and not lines[i].strip():
            i += 1
        text = " ".join(texts).strip()
        if text:
            items.append({"text": text, "start": start, "duration": max(0.0, end - start)})
    return items
