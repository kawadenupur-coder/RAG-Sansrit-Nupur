"""
retrieval.py
Hybrid retrieval using ChromaDB + BM25 with RRF fusion
Usage: python retrieval.py (from code/ folder)
"""

import json
import math
import re
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


# ── TRANSLITERATION ───────────────────────────────────────────────────────────

TRANSLIT_MAP = {
    "aa": "आ", "ii": "ई", "uu": "ऊ",
    "ai": "ऐ", "au": "औ",
    "kh": "ख", "gh": "घ",
    "ch": "छ", "jh": "झ",
    "Th": "ठ", "Dh": "ढ",
    "th": "थ", "dh": "ध",
    "ph": "फ", "bh": "भ",
    "sh": "श", "Sh": "ष",
    "A": "आ", "I": "ई", "U": "ऊ",
    "a": "अ", "i": "इ", "u": "उ",
    "e": "ए", "o": "ओ",
    "k": "क", "g": "ग",
    "c": "च", "j": "ज",
    "t": "त", "d": "द",
    "p": "प", "b": "ब",
    "m": "म", "n": "न",
    "y": "य", "r": "र",
    "l": "ल", "v": "व",
    "s": "स", "h": "ह",
    "M": "ं", "H": "ः",
}

# Proper nouns from this corpus mapped to Devanagari
PROPER_NOUN_MAP = {
    "shankhanaad":   "शंखनाद",
    "shankhanaada":  "शंखनाद",
    "shankhanada":   "शंखनाद",
    "kalidasa":      "कालीदास",
    "kalidas":       "कालीदास",
    "kalidaasa":     "कालीदास",
    "bhoj":          "भोज",
    "bhoja":         "भोज",
    "bhojaraja":     "भोजराज",
    "govardhandas":  "गोवर्धनदास",
    "govardhandasa": "गोवर्धनदास",
    "govardhana":    "गोवर्धन",
    "ghantakarna":   "घण्टाकर्ण",
    "ghantakarn":    "घण्टाकर्ण",
    "ghantakarni":   "घण्टाकर्ण",
}


def inject_proper_nouns(query):
    """Append Devanagari equivalents for recognized English proper nouns."""
    if re.search(r"[\u0900-\u097F]", query):
        return query  # already has Devanagari
    words = re.findall(r"[a-zA-Z]+", query.lower())
    additions = [PROPER_NOUN_MAP[w] for w in words if w in PROPER_NOUN_MAP]
    if additions:
        return query + " " + " ".join(additions)
    return query


def convert_transliteration(query):
    """Convert HK/IAST query to Devanagari if no Devanagari present."""
    if re.search(r"[\u0900-\u097F]", query):
        return query
    if re.match(r'^[a-zA-Z\s\?\.\,]+$', query):
        return query
    if not any(marker in query for marker in ["AA", "II", "UU", "sh", "Sh", "kA", "rA", "aM", "aH"]):
        return query

    words = query.split()
    converted_words = []
    for word in words:
        converted = ""
        i = 0
        while i < len(word):
            matched = False
            if i + 1 < len(word):
                two = word[i:i+2]
                if two in TRANSLIT_MAP:
                    converted += TRANSLIT_MAP[two]
                    i += 2
                    matched = True
            if not matched:
                one = word[i]
                if one in TRANSLIT_MAP:
                    converted += TRANSLIT_MAP[one]
                else:
                    converted += one
                i += 1
        converted_words.append(converted)
    return " ".join(converted_words)


# ── SANSKRIT STEMMER ──────────────────────────────────────────────────────────

# Ordered longest-first so compound endings are caught before single-char ones
SANSKRIT_SUFFIXES = ["याः", "स्य", "ाय", "ात्", "ेन", "ान्", "ाम्", "म्", "ः", "ं", "ा", "े"]


def _strip_one(token):
    for suffix in SANSKRIT_SUFFIXES:
        if token.endswith(suffix) and len(token) > len(suffix) + 1:
            return token[:-len(suffix)]
    return token


def sanskrit_stem(token):
    """Two-pass suffix stripping for Sanskrit nominal forms."""
    return _strip_one(_strip_one(token))


# ── TOKENIZER ─────────────────────────────────────────────────────────────────

def tokenize(text):
    text = re.sub(r"[।॥,.!?;:()\[\]{}\"\'\-]", " ", text)
    tokens = []
    for t in text.split():
        if len(t) <= 1:
            continue
        # Apply Sanskrit stemming to Devanagari tokens; lowercase ASCII tokens
        if re.search(r"[\u0900-\u097F]", t):
            tokens.append(sanskrit_stem(t))
        else:
            tokens.append(t.lower())
    return tokens


# ── BM25 ──────────────────────────────────────────────────────────────────────

class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_tokens = []
        self.idf = {}
        self.avgdl = 0.0
        self.n_docs = 0

    def fit(self, corpus):
        self.corpus_tokens = [tokenize(doc) for doc in corpus]
        self.n_docs = len(self.corpus_tokens)
        self.avgdl = sum(len(t) for t in self.corpus_tokens) / max(self.n_docs, 1)

        df = {}
        for tokens in self.corpus_tokens:
            for term in set(tokens):
                df[term] = df.get(term, 0) + 1

        for term, freq in df.items():
            self.idf[term] = math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1)

    def score(self, query):
        q_tokens = tokenize(query)
        scores = []
        for tokens in self.corpus_tokens:
            dl = len(tokens)
            tf_map = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            s = 0.0
            for term in q_tokens:
                if term not in self.idf:
                    continue
                tf = tf_map.get(term, 0)
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += self.idf[term] * num / den
            scores.append(s)
        return scores


# ── HYBRID RETRIEVER ──────────────────────────────────────────────────────────

class HybridRetriever:
    RRF_K = 60
    # Weights for Sanskrit queries
    SEM_WEIGHT   = 0.50
    BM25_WEIGHT  = 0.35
    TITLE_WEIGHT = 0.15

    def __init__(self):
        self.model = SentenceTransformer("paraphrase-multilingual-mpnet-base-v2")
        self.bm25 = BM25()
        self.chunks = []
        self._title_stems = {}

        self.client = chromadb.PersistentClient(
            path="../data/chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = None

    def _build_title_stem_map(self):
        """Pre-compute stemmed token sets for each story title."""
        self._title_stems = {}
        for chunk in self.chunks:
            t = chunk["story_title"]
            if t not in self._title_stems:
                self._title_stems[t] = frozenset(tokenize(t))

    def build_index(self, chunks):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print("Building BM25 index...")
        self.bm25.fit(texts)
        self._build_title_stem_map()

        print("Building ChromaDB embeddings...")
        try:
            self.client.delete_collection("sanskrit_docs")
        except:
            pass

        self.collection = self.client.create_collection(
            name="sanskrit_docs",
            metadata={"hnsw:space": "cosine"}
        )

        embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        ).tolist()

        self.collection.add(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[{
                "story_title": c["story_title"],
                "char_count": c["char_count"],
                "has_verse": str(c["has_verse"])
            } for c in chunks]
        )

        print(f"Indexed {len(chunks)} chunks in ChromaDB.")

        with open("../data/bm25.pkl", "wb") as f:
            pickle.dump(self.bm25, f)
        with open("../data/chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def retrieve(self, query, top_k=5, final_k=3):
        # detect language before any injection
        is_english = not bool(re.search(r"[\u0900-\u097F]", query))

        # inject proper noun Devanagari equivalents for English queries
        enriched = inject_proper_nouns(query)
        converted = convert_transliteration(enriched)
        print(f"  Query: '{query}' → '{converted}'")

        # dynamic weights: BM25 hurts English queries (wrong story false signals)
        if is_english:
            sem_w, bm25_w, title_w = 0.80, 0.00, 0.20
        else:
            sem_w, bm25_w, title_w = self.SEM_WEIGHT, self.BM25_WEIGHT, self.TITLE_WEIGHT

        n = len(self.chunks)
        k = min(top_k, n)

        # semantic search via ChromaDB
        q_emb = self.model.encode([converted], normalize_embeddings=True).tolist()
        sem_results = self.collection.query(
            query_embeddings=q_emb,
            n_results=k
        )
        sem_ids = sem_results["ids"][0]
        sem_rank = {chunk_id: rank + 1 for rank, chunk_id in enumerate(sem_ids)}

        # BM25 search
        bm25_scores = self.bm25.score(converted)
        bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)[:k]
        bm25_rank = {self.chunks[idx]["chunk_id"]: rank + 1
                     for rank, idx in enumerate(bm25_order)}

        # title-match signal
        q_stems = set(tokenize(converted))
        matched_stories = {
            title for title, stems in self._title_stems.items()
            if q_stems & stems
        }
        title_rank = {
            c["chunk_id"]: (1 if c["story_title"] in matched_stories else k + 1)
            for c in self.chunks
        }

        # RRF fusion
        all_ids = set(sem_rank.keys()) | set(bm25_rank.keys())
        rrf_scores = {}
        for cid in all_ids:
            sem   = sem_w   / (self.RRF_K + sem_rank.get(cid, k + 1))
            bm25  = bm25_w  / (self.RRF_K + bm25_rank.get(cid, k + 1))
            title = title_w / (self.RRF_K + title_rank.get(cid, k + 1))
            rrf_scores[cid] = sem + bm25 + title

        top = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:final_k]

        chunk_map = {c["chunk_id"]: c for c in self.chunks}
        results = []
        for cid, score in top:
            chunk = dict(chunk_map[cid])
            chunk["rrf_score"] = round(score, 6)
            chunk["semantic_rank"] = sem_rank.get(cid)
            chunk["bm25_rank"] = bm25_rank.get(cid)
            results.append(chunk)

        return results

    def load(self, dir_path="../data"):
        with open(f"{dir_path}/chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        # Always re-fit BM25 with the current tokenizer — never trust stale pickle
        texts = [c["text"] for c in self.chunks]
        self.bm25.fit(texts)
        self._build_title_stem_map()
        # If ChromaDB collection missing (e.g. fresh clone), rebuild it automatically
        try:
            self.collection = self.client.get_collection("sanskrit_docs")
        except Exception:
            print("ChromaDB collection not found — rebuilding from chunks.json...")
            try:
                self.client.delete_collection("sanskrit_docs")
            except Exception:
                pass
            self.collection = self.client.create_collection(
                name="sanskrit_docs",
                metadata={"hnsw:space": "cosine"}
            )
            embeddings = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=True
            ).tolist()
            self.collection.add(
                ids=[c["chunk_id"] for c in self.chunks],
                embeddings=embeddings,
                documents=texts,
                metadatas=[{
                    "story_title": c["story_title"],
                    "char_count": c["char_count"],
                    "has_verse": str(c["has_verse"])
                } for c in self.chunks]
            )
            print("ChromaDB collection rebuilt.")
        print(f"Index loaded. {len(self.chunks)} chunks ready.")


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    with open("../data/chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    retriever = HybridRetriever()
    retriever.build_index(chunks)
    print("Done! Index saved.")
