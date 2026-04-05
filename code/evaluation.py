"""
evaluation.py
Tests hybrid retrieval and end-to-end generation.
Usage: python evaluation.py (from code/ folder)
"""

import json
from retrieval import HybridRetriever, BM25
from generator import generate_answer

QUESTIONS = [
    "मूर्खभृत्यस्य कथा का अस्ति?",
    "शंखनादः किम् अकरोत्?",
    "गोवर्धनदासः किमर्थम् कुपितः?",
    "कालीदासः चतुरः आसीत् कथम्?",
    "भोजराजः कविभ्यः किम् अयच्छत्?",
    "वृद्धा घण्टाकर्णं कथम् अजयत्?",
    "घण्टानादः कस्मात् अभवत्?",
    "भक्तः जले किमर्थम् मृतवान्?",
    "कालीदासः पालखीधारकः किमर्थम् अभवत्?",
    "शीतं बहु बाधति इति कः अवदत्?",
]

GEN_QUESTIONS = [
    "मूर्खभृत्यस्य कथा का अस्ति?",
    "गोवर्धनदासः किमर्थम् कुपितः?",
    "वृद्धा घण्टाकर्णं कथम् अजयत्?",
    "कालीदासः पालखीधारकः किमर्थम् अभवत्?",
    "Who was Shankhanaad and what did he do?",
]


if __name__ == "__main__":
    # load chunks
    print("Loading chunks...")
    with open("../data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("Building index...")
    retriever = HybridRetriever()
    retriever.build_index(chunks)

    # ── RETRIEVAL EVALUATION ──────────────────────────────────────────────────
    results = []
    print("=" * 70)
    for i, question in enumerate(QUESTIONS, 1):
        print(f"\nQ{i}: {question}")
        print("-" * 70)

        retrieved = retriever.retrieve(question, top_k=5, final_k=3)

        for rank, chunk in enumerate(retrieved, 1):
            print(f"  Rank {rank} | story: {chunk['story_title']} | rrf: {chunk['rrf_score']}")
            print(f"  Text: {chunk['text'][:150]}...")
            print()

        results.append({
            "question": question,
            "retrieved_chunks": retrieved
        })

    # summary table
    print("=" * 70)
    print(f"{'Q#':<4} {'Question':<35} {'Top Story':<15} {'RRF Score'}")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        top = r["retrieved_chunks"][0] if r["retrieved_chunks"] else {}
        print(f"Q{i:<3} {r['question'][:33]:<35} {str(top.get('story_title',''))[:14]:<15} {top.get('rrf_score','')}")

    with open("../data/evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nSaved to data/evaluation_results.json")

    # ── GENERATION EVALUATION ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("END TO END GENERATION EVALUATION")
    print("=" * 70)

    gen_results = []
    for i, question in enumerate(GEN_QUESTIONS, 1):
        print(f"\nQ{i}: {question}")
        print("-" * 70)

        retrieved = retriever.retrieve(question, top_k=5, final_k=3)
        answer, elapsed, source = generate_answer(question, retrieved)

        print(f"Answer: {answer}")
        print(f"Latency: {elapsed}s | Model: {source}")

        gen_results.append({
            "question": question,
            "answer": answer,
            "latency_seconds": elapsed,
            "model_used": source,
            "top_chunk_story": retrieved[0]["story_title"] if retrieved else ""
        })

    with open("../data/generation_results.json", "w", encoding="utf-8") as f:
        json.dump(gen_results, f, ensure_ascii=False, indent=2)
    print("\nSaved to data/generation_results.json")