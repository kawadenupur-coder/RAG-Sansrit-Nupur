"""
ingestion.py
Loads .docx/.txt/.pdf from data/ folder and saves raw text to data/raw_text.txt
Usage: python code/ingestion.py
"""

from pathlib import Path

def load_docx(path):
    import docx
    doc = docx.Document(path)
    return "\n".join([para.text for para in doc.paragraphs if para.text])

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_pdf(path):
    import pypdf
    reader = pypdf.PdfReader(path)
    pages = [page.extract_text() for page in reader.pages if page.extract_text()]
    return "\n\n".join(pages)

def load_document(path):
    ext = Path(path).suffix.lower()
    if ext == ".docx":
        return load_docx(path)
    elif ext == ".txt":
        return load_txt(path)
    elif ext == ".pdf":
        return load_pdf(path)
    else:
        raise ValueError(f"Unsupported format: {ext}")

if __name__ == "__main__":
    # path to your document
    input_path = "data/Rag-docs.docx"
    
    print(f"Loading {input_path}...")
    raw = load_document(input_path)
    
    output_path = Path("data/raw_text.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(raw)
    
    print(f"Done! {len(raw)} characters saved to data/raw_text.txt")