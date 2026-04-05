"""
chunking.py
Chunks cleaned_text.txt and saves to data/chunks.json
Usage: python chunking.py (from code/ folder)
"""

import re
import json
import hashlib
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


def detect_story_segments(text):
    lines = text.split("\n")
    segments = []
    current_title = "Main Text"
    current_lines = []

    for line in lines:
        stripped = line.strip()

        # Basic heading: starts with Devanagari, no verse markers, short
        is_heading = (
            0 < len(stripped) < 120
            and re.match(r"^[\u0900-\u097F]", stripped)
            and not stripped.startswith('"')
            and not stripped.startswith("'")
            and not stripped.startswith("(")
            and not re.search(r"[।॥]", stripped)
            and len(stripped.split()) < 10
        )

        # Also detect titles like "शीतं बहु बाधति । The cold..." (Devanagari + English after ।)
        is_heading = is_heading or (
            0 < len(stripped) < 120
            and re.match(r"^[\u0900-\u097F]", stripped)
            and "।" in stripped
            and re.search(r"[a-zA-Z]", stripped)  # has English = title with translation
            and len(stripped.split()) < 12
            and not stripped.startswith('"')
            and not stripped.startswith("'")
        )

        if is_heading:
            segment_text = "\n".join(current_lines).strip()
            if segment_text:
                segments.append({"title": current_title, "text": segment_text})
            current_title = stripped
            current_lines = []
        else:
            current_lines.append(line)

    # last segment
    remaining = "\n".join(current_lines).strip()
    if remaining:
        segments.append({"title": current_title, "text": remaining})

    if not segments:
        segments = [{"title": "Main Text", "text": text}]

    return segments


def build_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=150,
        separators=["\n\n", "॥", "।", "\n", " ", ""]
    )

    segments = detect_story_segments(text)
    all_chunks = []
    idx = 0

    for seg in segments:
        raw_chunks = splitter.split_text(seg["text"])
        for raw in raw_chunks:
            raw = raw.strip("। ॥\n").strip()
            if not raw:
                continue

            chunk_id = "chunk_{:04d}_{}".format(
                idx,
                hashlib.md5(raw[:50].encode()).hexdigest()[:8]
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "story_title": seg["title"],
                "text": raw,
                "char_count": len(raw),
                "has_verse": bool(re.search(r"[।॥]", raw))
            })
            idx += 1

    return all_chunks


if __name__ == "__main__":
    input_path = Path("../data/cleaned_text.txt")
    output_path = Path("../data/chunks.json")

    print("Reading cleaned text...")
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    print("Chunking...")
    chunks = build_chunks(text)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    stories = set(c["story_title"] for c in chunks)
    avg_size = sum(c["char_count"] for c in chunks) / len(chunks)
    print(f"Total chunks   : {len(chunks)}")
    print(f"Story segments : {len(stories)}")
    for s in stories:
        print(f"  - {s}")
    print(f"Avg chunk size : {avg_size:.0f} chars")
    print(f"Saved to data/chunks.json")