"""
generator.py
Primary: Ollama gemma2:2b (local CPU)
Fallback: Groq llama-3.3-70b-versatile (API)
Usage: python generator.py (from code/ folder)
"""

import os
import time
import json
import requests
from dotenv import load_dotenv
from groq import Groq
from retrieval import HybridRetriever, BM25

# load .env
load_dotenv("../.env")

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:2b"
GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a Sanskrit literature expert assistant.
You will be given context chunks from Sanskrit documents and a question.

Rules:
- Answer in the same language as the question
- If question is in Devanagari Sanskrit, answer in Devanagari Sanskrit
- If question is in English, answer in English
- Use the provided context to answer accurately
- Extract relevant information from context
- Keep answer to 2-3 sentences
- Do not make up information not present in context
"""


def build_prompt(query, chunks):
    context = ""
    for i, chunk in enumerate(chunks, 1):
        context += f"\n--- Chunk {i} (from: {chunk['story_title']}) ---\n"
        context += chunk["text"] + "\n"

    return f"""Context from Sanskrit documents:
{context}

Question: {query}

Answer based only on the above context:"""


def generate_ollama(query, chunks):
    """Try Ollama local generation."""
    prompt = build_prompt(query, chunks)
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 200,
        }
    }
    try:
        start = time.time()
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        elapsed = round(time.time() - start, 2)
        answer = response.json().get("response", "").strip()
        return answer, elapsed, "ollama"
    except Exception as e:
        print(f"  Ollama failed: {e}. Falling back to Groq...")
        return None, 0, None


def generate_groq(query, chunks):
    """Fallback to Groq API."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "Error: GROQ_API_KEY not found in .env", 0, "groq"

    prompt = build_prompt(query, chunks)
    client = Groq(api_key=api_key)

    try:
        start = time.time()
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=300,
        )
        elapsed = round(time.time() - start, 2)
        answer = response.choices[0].message.content.strip()
        return answer, elapsed, "groq"
    except Exception as e:
        return f"Error: {str(e)}", 0, "groq"


def generate_answer(query, chunks):
    """Primary: Groq API, Fallback: Ollama local."""
    answer, elapsed, source = generate_groq(query, chunks)
    if not answer or answer.startswith("Error"):
        answer, elapsed, source = generate_ollama(query, chunks)
    return answer, elapsed, source


def rag_pipeline(query, retriever):
    chunks = retriever.retrieve(query, top_k=5, final_k=3)
    answer, elapsed, source = generate_answer(query, chunks)
    return {
        "query": query,
        "retrieved_chunks": chunks,
        "answer": answer,
        "latency_seconds": elapsed,
        "model_used": source
    }


if __name__ == "__main__":
    print("Loading index...")
    with open("../data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    retriever = HybridRetriever()
    retriever.build_index(chunks)

    print("\nSanskrit RAG System Ready!")
    print("Primary: Ollama gemma2:2b | Fallback: Groq llama-3.3-70b")
    print("Type your question in Sanskrit or English. Type 'exit' to quit.\n")

    while True:
        query = input("प्रश्नः / Question: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue

        result = rag_pipeline(query, retriever)

        print(f"\nRetrieved from:")
        for i, chunk in enumerate(result["retrieved_chunks"], 1):
            print(f"  {i}. {chunk['story_title']} (rrf: {chunk['rrf_score']})")

        print(f"\nAnswer ({result['model_used']}, {result['latency_seconds']}s):")
        print(result['answer'])
        print("\n" + "=" * 60 + "\n")