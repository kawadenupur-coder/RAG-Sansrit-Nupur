"""
preprocessing.py
Cleans raw_text.txt and saves to data/cleaned_text.txt
Usage: python preprocessing.py (from code/ folder)
"""

import re
import unicodedata
from pathlib import Path


def clean_text(text):
    
    # 1. NFC unicode normalization for consistent Devanagari
    text = unicodedata.normalize("NFC", text)

    # 2. Remove emails
    text = re.sub(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", "", text)

    # 3. Remove author attribution till end of line only
    text = re.sub(r"\s*by:\s*[A-Za-z\s,\.]+$", "", text, flags=re.MULTILINE)

    # 4. Normalize ASCII verse markers to Devanagari
    text = re.sub(r"//", "॥", text)

    # 5. Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # 6. Collapse 2+ spaces to 1
    text = re.sub(r" {2,}", " ", text)

    # 7. Strip
    return text.strip()


if __name__ == "__main__":
    input_path = Path("../data/raw_text.txt")
    output_path = Path("../data/cleaned_text.txt")

    print("Reading raw text...")
    with open(input_path, "r", encoding="utf-8") as f:
        raw = f.read()

    print("Cleaning and normalizing...")
    cleaned = clean_text(raw)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    print(f"Done! {len(cleaned)} characters saved to ../data/cleaned_text.txt")