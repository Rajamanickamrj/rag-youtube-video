#!/usr/bin/env python
"""Quick test script to verify transcript fetching works."""

import sys
from src.rag_youtube.transcript import fetch_transcript

# Test with a popular video that should have subtitles
# Using Rick Astley - Never Gonna Give You Up (classic test video)
test_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

print(f"Testing transcript fetch for: {test_url}")
print("-" * 60)

try:
    text, items = fetch_transcript(test_url, languages=["en"], allow_translation=True)
    print(f"✓ Success! Got {len(items)} transcript items")
    print(f"✓ Total text length: {len(text)} characters")
    print(f"\nFirst 500 characters:")
    print(text[:500])
    print("\n" + "=" * 60)
    print("Transcript fetch is working!")
except Exception as e:
    print(f"✗ Failed: {e}")
    print("\nPlease check:")
    print("1. Internet connection")
    print("2. YouTube video has subtitles/captions enabled")
    print("3. yt-dlp is properly installed")
    sys.exit(1)
