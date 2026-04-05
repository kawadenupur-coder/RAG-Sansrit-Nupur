"""
app.py  —  Sanskrit RAG  |  Streamlit UI
Usage:  streamlit run app.py   (from any directory)
"""

import sys
import os
import time
import tempfile
import json
import requests
import streamlit as st

# ── path fix ──────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, "..", "data")
sys.path.insert(0, APP_DIR)
os.chdir(APP_DIR)

st.set_page_config(
    page_title="Sanskrit RAG System",
    page_icon="🕉️",
    layout="wide",
)

# ── constants ─────────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:2b"
GROQ_MODEL   = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a Sanskrit literature expert assistant.
You are given context chunks from Sanskrit documents and a question.
Rules:
- Answer in the same language as the question
- If the question is in Devanagari Sanskrit, answer in Devanagari Sanskrit
- If the question is in English, answer in English
- Use only the provided context; do not make up information
- Keep the answer to 2-3 sentences"""

# ── session defaults ──────────────────────────────────────────────────────────
for k, v in {"step": 1, "backend": None, "api_key": "",
             "retriever": None, "corpus_info": None, "history": []}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── helpers ───────────────────────────────────────────────────────────────────
def build_prompt(query, chunks):
    ctx = ""
    for i, c in enumerate(chunks, 1):
        ctx += f"\n--- Chunk {i} (from: {c['story_title']}) ---\n{c['text']}\n"
    return f"Context:\n{ctx}\nQuestion: {query}\n\nAnswer based only on the above context:"

def generate_groq(query, chunks, api_key):
    from groq import Groq
    t = time.time()
    resp = Groq(api_key=api_key).chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user",   "content": build_prompt(query, chunks)}],
        temperature=0.1, max_tokens=300,
    )
    return resp.choices[0].message.content.strip(), round(time.time() - t, 2)

def generate_ollama(query, chunks):
    t = time.time()
    resp = requests.post(OLLAMA_URL, json={
        "model": OLLAMA_MODEL, "prompt": build_prompt(query, chunks),
        "system": SYSTEM_PROMPT, "stream": False,
        "options": {"temperature": 0.1, "num_predict": 200}}, timeout=180)
    resp.raise_for_status()
    return resp.json().get("response", "").strip(), round(time.time() - t, 2)

def ollama_running():
    try:
        requests.get("http://localhost:11434", timeout=3); return True
    except: return False

def ollama_has_model():
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        return any(OLLAMA_MODEL.split(":")[0] in m["name"] for m in r.json().get("models", []))
    except: return False

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🕉️ Sanskrit RAG")
    st.markdown("---")
    for i, label in enumerate(["1 · Upload Document", "2 · LLM Setup", "3 · Ask Questions"], 1):
        icon = "✅" if st.session_state.step > i else ("▶️" if st.session_state.step == i else "⬜")
        st.markdown(f"{icon} {label}")
    st.markdown("---")
    if st.session_state.corpus_info:
        info = st.session_state.corpus_info
        st.markdown("**Corpus**")
        st.caption(f"Chunks: {info['n_chunks']}  \nStories: {info['n_stories']}  \nAvg size: {info['avg_chars']} chars")
        st.markdown("---")
    if st.session_state.step > 1:
        if st.button("↩ Restart"):
            for k in ["step","backend","api_key","retriever","corpus_info","history"]:
                del st.session_state[k]
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — UPLOAD DOCUMENT
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.step == 1:
    st.title("🕉️ Sanskrit RAG System")
    st.markdown("### Step 1 — Load your Sanskrit Document")

    tab_upload, tab_existing = st.tabs(["📤 Upload new document", "📂 Use existing corpus"])

    # ── upload new ────────────────────────────────────────────────────────────
    with tab_upload:
        st.markdown("Upload a Sanskrit document and the pipeline will process it automatically.")
        uploaded = st.file_uploader(
            "Choose a file", type=["txt", "pdf", "docx"],
            help="Supported: .txt · .pdf · .docx",
        )

        if uploaded:
            st.success(f"**{uploaded.name}** — {uploaded.size // 1024} KB")

            if st.button("Process Document →", type="primary"):
                suffix = os.path.splitext(uploaded.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name

                progress = st.progress(0)
                msg = st.empty()
                try:
                    msg.info("📄 Loading document...")
                    progress.progress(10)
                    from ingestion import load_document
                    raw = load_document(tmp_path)

                    msg.info("🧹 Preprocessing text...")
                    progress.progress(25)
                    from preprocessing import clean_text
                    cleaned = clean_text(raw)
                    with open(os.path.join(DATA_DIR, "cleaned_text.txt"), "w", encoding="utf-8") as f:
                        f.write(cleaned)

                    msg.info("✂️ Chunking document...")
                    progress.progress(45)
                    from chunking import build_chunks
                    chunks = build_chunks(cleaned)
                    with open(os.path.join(DATA_DIR, "chunks.json"), "w", encoding="utf-8") as f:
                        json.dump(chunks, f, ensure_ascii=False, indent=2)

                    msg.info("🧠 Loading embedding model (downloads ~400 MB on first run)...")
                    progress.progress(60)
                    from retrieval import HybridRetriever
                    retriever = HybridRetriever()

                    msg.info("🔍 Building vector index...")
                    progress.progress(80)
                    retriever.build_index(chunks)

                    progress.progress(100)
                    msg.success("✅ Document processed successfully!")

                    stories = list({c["story_title"] for c in chunks})
                    st.session_state.retriever = retriever
                    st.session_state.corpus_info = {
                        "n_chunks": len(chunks),
                        "n_stories": len(stories),
                        "avg_chars": int(sum(c["char_count"] for c in chunks) / len(chunks)),
                    }
                    with st.expander("Detected story segments"):
                        for s in stories:
                            st.markdown(f"- {s}")

                    st.session_state.step = 2
                    time.sleep(1)
                    st.rerun()

                except Exception as e:
                    msg.error(f"Processing failed: {e}")
                    st.exception(e)
                finally:
                    os.unlink(tmp_path)

    # ── existing corpus ───────────────────────────────────────────────────────
    with tab_existing:
        chunks_path = os.path.join(DATA_DIR, "chunks.json")
        if os.path.exists(chunks_path):
            with open(chunks_path, encoding="utf-8") as f:
                existing = json.load(f)
            stories = list({c["story_title"] for c in existing})

            chroma_missing = not os.path.exists(os.path.join(DATA_DIR, "chroma_db"))
            if chroma_missing:
                st.warning(
                    "**First run detected** — vector index not found (normal after cloning).  \n"
                    "Clicking Load will build it automatically (~30–60s)."
                )
            else:
                st.info(f"**{len(existing)} chunks** across **{len(stories)} story segments** ready.")

            with st.expander("Story segments in corpus"):
                for s in stories:
                    st.markdown(f"- {s}")

            if st.button("Load Existing Corpus →", type="primary"):
                msg = st.empty()
                msg.info("🧠 Loading embedding model (downloads ~400 MB on first run)...")
                from retrieval import HybridRetriever
                r = HybridRetriever()
                msg.info("🔍 Loading / rebuilding vector index...")
                r.load(DATA_DIR)
                msg.success("✅ Corpus loaded!")
                st.session_state.retriever = r
                st.session_state.corpus_info = {
                    "n_chunks": len(existing),
                    "n_stories": len(stories),
                    "avg_chars": int(sum(c["char_count"] for c in existing) / len(existing)),
                }
                st.session_state.step = 2
                time.sleep(1)
                st.rerun()
        else:
            st.warning("No existing corpus found. Please upload a document.")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LLM SETUP
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.step == 2:
    st.title("🕉️ Sanskrit RAG System")
    st.markdown("### Step 2 — Choose LLM for Answer Generation")

    col1, col2 = st.columns(2, gap="large")

    # ── Option A: Groq API ────────────────────────────────────────────────────
    with col1:
        st.markdown("#### 🌐 Option A — Groq API *(recommended)*")
        st.markdown(
            "- Free API key, no local install\n"
            "- Model: `llama-3.3-70b-versatile`\n"
            "- Fast: ~0.7s per answer\n"
            "- Needs internet"
        )
        st.markdown("Get a free key → **https://console.groq.com**")

        groq_key = st.text_input(
            "Paste your Groq API Key",
            type="password",
            placeholder="gsk_...",
            value=os.environ.get("GROQ_API_KEY", ""),
        )

        if st.button("Use Groq API →", type="primary", disabled=not groq_key):
            with st.spinner("Validating API key..."):
                try:
                    from groq import Groq
                    Groq(api_key=groq_key).models.list()
                    st.session_state.api_key = groq_key
                    st.session_state.backend = "groq"
                    st.session_state.step = 3
                    st.rerun()
                except Exception as e:
                    st.error(f"Invalid API key: {e}")

    # ── Option B: Ollama local ────────────────────────────────────────────────
    with col2:
        st.markdown("#### 💻 Option B — Local Ollama *(offline)*")
        st.markdown(
            "- Fully offline after setup\n"
            "- Model: `gemma2:2b` (~1.6 GB)\n"
            "- Slower: ~90s per answer on CPU\n"
            "- No API key needed"
        )

        st.markdown("**1. Download & install Ollama:**")
        tab_w, tab_m, tab_l = st.tabs(["Windows", "macOS", "Linux"])
        with tab_w:
            st.markdown("[⬇️ Download OllamaSetup.exe](https://ollama.com/download/OllamaSetup.exe)")
        with tab_m:
            st.markdown("[⬇️ Download Ollama for macOS](https://ollama.com/download/Ollama-darwin.zip)")
        with tab_l:
            st.code("curl -fsSL https://ollama.com/install.sh | sh", language="bash")

        st.markdown("**2. Pull the model:**")
        st.code("ollama pull gemma2:2b", language="bash")

        st.markdown("**3. Start the server:**")
        st.code("ollama serve", language="bash")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Check Connection"):
                if not ollama_running():
                    st.error("Not running. Start with `ollama serve`.")
                elif not ollama_has_model():
                    st.warning("Running but `gemma2:2b` not found. Run `ollama pull gemma2:2b`.")
                else:
                    st.session_state.backend = "ollama"
                    st.success("Ready ✓")
        with c2:
            if st.button("Use Ollama →", type="primary",
                         disabled=(st.session_state.backend != "ollama")):
                st.session_state.step = 3
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — ASK QUESTIONS
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.step == 3:
    st.title("🕉️ Sanskrit Document Q&A")
    info = st.session_state.corpus_info or {}
    st.caption(
        f"Backend: **{st.session_state.backend.upper()}**  ·  "
        f"Chunks: **{info.get('n_chunks','?')}**  ·  "
        f"Stories: **{info.get('n_stories','?')}**"
    )

    with st.expander("⚙️ Retrieval settings", expanded=False):
        top_k      = st.slider("Chunks to retrieve", 1, 5, 3)
        show_chunks = st.checkbox("Show retrieved chunks", value=True)

    st.markdown("#### Sample questions")
    samples = [
        "गोवर्धनदासः किमर्थम् कुपितः?",
        "वृद्धा घण्टाकर्णं कथम् अजयत्?",
        "कालीदासः चतुरः आसीत् कथम्?",
        "भक्तः जले किमर्थम् मृतवान्?",
        "Who was Shankhanaad and what did he do?",
        "What did King Bhoja offer to poets?",
    ]
    cols = st.columns(3)
    selected = None
    for i, q in enumerate(samples):
        if cols[i % 3].button(q[:38] + ("…" if len(q) > 38 else ""), key=f"sq_{i}"):
            selected = q

    st.markdown("---")
    query = st.text_input(
        "प्रश्नः / Your Question",
        value=selected or "",
        placeholder="Type in Sanskrit (Devanagari) or English…",
    )

    if st.button("Ask ➤", type="primary", disabled=not query.strip()):
        retriever = st.session_state.retriever

        with st.spinner("Retrieving relevant chunks…"):
            chunks = retriever.retrieve(query, top_k=5, final_k=top_k)

        if show_chunks:
            st.markdown("#### Retrieved context")
            for i, chunk in enumerate(chunks, 1):
                with st.expander(
                    f"Rank {i} — {chunk['story_title']}  |  RRF: {chunk['rrf_score']}",
                    expanded=(i == 1),
                ):
                    c1, c2 = st.columns(2)
                    c1.metric("BM25 rank", chunk.get("bm25_rank", "—"))
                    c2.metric("Semantic rank", chunk.get("semantic_rank", "—"))
                    st.text(chunk["text"])

        st.markdown("#### Answer")
        try:
            with st.spinner("Generating answer…"):
                if st.session_state.backend == "groq":
                    answer, elapsed = generate_groq(query, chunks, st.session_state.api_key)
                    model_label = f"Groq · {GROQ_MODEL}"
                else:
                    answer, elapsed = generate_ollama(query, chunks)
                    model_label = f"Ollama · {OLLAMA_MODEL}"

            st.markdown(
                f'<div style="background:#f0f4ff;border-left:4px solid #4a90d9;'
                f'padding:14px 18px;border-radius:6px;font-size:1.05rem;line-height:1.8">'
                f'{answer}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Model: {model_label}  ·  Latency: {elapsed}s")
            st.session_state.history.append({"q": query, "a": answer, "model": model_label})

        except Exception as e:
            st.error(f"Generation failed: {e}")

    if st.session_state.history:
        st.markdown("---")
        st.markdown("#### Session history")
        for item in reversed(st.session_state.history[-6:]):
            st.markdown(f"**Q:** {item['q']}")
            st.markdown(
                f'<div style="background:#f9f9f9;padding:10px 14px;border-radius:5px;'
                f'margin-bottom:8px">{item["a"]}</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Model: {item['model']}")
