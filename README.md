# Sanskrit Document RAG System

**Intern:** Nupur  
**Folder:** `RAG_Sanskrit_Nupur`

End-to-end Retrieval-Augmented Generation (RAG) pipeline for Sanskrit documents. Supports queries in Sanskrit (Devanagari), transliterated Sanskrit, and English. Runs fully on CPU.

---

## Quick Start (after cloning)

```bash
git clone <repo-url>
cd RAG_Sanskrit_Nupur

# create and activate virtual environment
python -m venv env
# Windows
env\Scripts\activate
# macOS / Linux
source env/bin/activate

# install dependencies
pip install -r requirements.txt

# launch the app
cd code
streamlit run app.py
```

Open **http://localhost:8501** in your browser. The app guides you through 3 steps.

---

## App Walkthrough

### Step 1 — Load Document

**Tab A — Upload new document**

Upload any `.txt`, `.pdf`, or `.docx` Sanskrit document. The app automatically runs the full pipeline:
- Text extraction → cleaning → chunking → embedding → vector index build

A progress bar shows each stage. Takes ~30–60 seconds on CPU for the embedding step.

**Tab B — Use existing corpus** *(easiest for evaluators)*

The repo includes a pre-built `data/chunks.json`. Click **Load Existing Corpus →**.

> **Note for fresh clones:** `data/chroma_db/` is not committed to git. The app detects this, shows a warning, and rebuilds the vector index automatically (~30s). No manual step needed.

---

### Step 2 — Choose LLM

| Option | Speed | Requires |
|--------|-------|----------|
| **Groq API** (recommended) | ~0.7s / answer | Free API key |
| **Local Ollama** (offline) | ~90s / answer | Local install |

**Option A — Groq API (recommended)**

1. Get a free key at **https://console.groq.com**
2. Paste key in the app → validated instantly → click **Use Groq API →**

Alternatively set it in `.env` so it auto-fills every time:
```
GROQ_API_KEY=gsk_your_key_here
```

**Option B — Local Ollama**

1. Download Ollama:
   - Windows: https://ollama.com/download/OllamaSetup.exe
   - macOS: https://ollama.com/download/Ollama-darwin.zip
   - Linux: `curl -fsSL https://ollama.com/install.sh | sh`

2. Pull model and start server:
```bash
ollama pull gemma2:2b
ollama serve
```

3. In app: click **Check Connection** → **Use Ollama →**

---

### Step 3 — Ask Questions

- Click any sample question button or type your own
- Ask in **Sanskrit (Devanagari)**, **transliterated Sanskrit**, or **English**
- Retrieved chunks are shown with RRF, BM25, and semantic rank scores
- The answer is generated in the same language as the question

**Example questions:**
```
गोवर्धनदासः किमर्थम् कुपितः?
वृद्धा घण्टाकर्णं कथम् अजयत्?
कालीदासः चतुरः आसीत् कथम्?
Who was Shankhanaad and what did he do?
What did King Bhoja offer to poets?
```

---

## Folder Structure

```
RAG_Sanskrit_Nupur/
├── code/
│   ├── app.py              # Streamlit web UI  ← run this
│   ├── ingestion.py        # Load .docx/.txt/.pdf → raw text
│   ├── preprocessing.py    # Clean and normalize text
│   ├── chunking.py         # Story-aware chunking
│   ├── retrieval.py        # Hybrid BM25 + ChromaDB + RRF retriever
│   ├── generator.py        # Groq / Ollama generation
│   └── evaluation.py       # Retrieval + generation evaluation script
├── data/
│   ├── Rag-docs.docx       # Source Sanskrit document (committed)
│   ├── chunks.json         # Pre-built chunks (committed)
│   ├── evaluation_results.json
│   ├── generation_results.json
│   └── chroma_db/          # Vector index (NOT committed — auto-rebuilt)
├── report/
│   └── report.md           # Technical report
├── config.yaml             # Pipeline configuration
├── requirements.txt
├── .env                    # API key — create this yourself (not committed)
└── README.md
```

---

## Command-line Usage (alternative to app)

All scripts run from the `code/` directory:

```bash
cd code

# full pipeline from scratch
python ingestion.py       # extract text from data/Rag-docs.docx
python preprocessing.py   # clean text
python chunking.py        # build chunks.json

# interactive Q&A in terminal
python generator.py

# run evaluation (10 retrieval + 5 generation questions)
python evaluation.py
```

---

## Configuration

Edit `config.yaml` to change pipeline parameters:

| Key | Default | Description |
|-----|---------|-------------|
| `chunking.chunk_size` | 700 | Max characters per chunk |
| `chunking.chunk_overlap` | 150 | Overlap between chunks |
| `embedding.model_name` | paraphrase-multilingual-mpnet-base-v2 | Sentence transformer |
| `retriever.top_k` | 5 | Retrieval candidates before RRF |

---

## System Requirements

| | Requirement |
|--|-------------|
| Python | 3.9+ |
| RAM | 4 GB minimum (8 GB recommended) |
| CPU | Any modern x86-64 (no GPU needed) |
| Disk | ~2 GB (sentence-transformer model) |
| Internet | First run only (model download) + Groq API calls |

---

## Architecture

```
Query (Sanskrit / English)
    │
    ▼
Query Enrichment
    ├── English proper noun → Devanagari  (Shankhanaad → शंखनाद)
    └── IAST/HK transliteration → Devanagari
    │
    ▼
Hybrid Retrieval
    ├── ChromaDB  semantic search   weight 0.50 (Sanskrit) / 0.80 (English)
    ├── BM25      keyword search    weight 0.35 (Sanskrit) / 0.00 (English)
    └── Title match boost           weight 0.15 (Sanskrit) / 0.20 (English)
    │
    ▼
RRF Fusion → Top-k chunks
    │
    ▼
LLM Generation
    ├── Primary:  Groq API  — llama-3.3-70b-versatile  (~0.7s)
    └── Fallback: Ollama    — gemma2:2b  (local CPU, ~90s)
    │
    ▼
Answer in query language
```
