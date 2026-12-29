import glob
import json
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorRAGStore:
    def __init__(
        self,
        kb_dir: str = os.path.join("data", "Knowledge_Base"),
        store_dir: str = os.path.join("outputs", "vector_store"),
        chunk_size: int = 280,
        overlap: int = 50,
    ):
        self.kb_dir = kb_dir
        self.store_dir = store_dir
        self.chunks = []
        self.sources = []

        self.api_key = os.getenv("GEMINI_API_KEY")
        self.genai_client = None
        if self.api_key:
            try:
                from google import genai
                self.genai_client = genai.Client(api_key=self.api_key)
            except Exception:
                self.genai_client = None

        self._load_and_chunk(chunk_size, overlap)
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
        )
        self.matrix = self.vectorizer.fit_transform(self.chunks) if self.chunks else None
        self._persist_store()

    def _load_and_chunk(self, chunk_size: int, overlap: int):
        for path in sorted(glob.glob(os.path.join(self.kb_dir, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                text = " ".join(f.read().split())
            if not text:
                continue
            start = 0
            while start < len(text):
                self.chunks.append(text[start : start + chunk_size])
                self.sources.append(fname)
                start += max(1, chunk_size - overlap)

    def _persist_store(self):
        os.makedirs(self.store_dir, exist_ok=True)
        records = [{"id": i, "source": self.sources[i], "text": self.chunks[i]} for i in range(len(self.chunks))]
        with open(os.path.join(self.store_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        if self.matrix is not None:
            np.savez(
                os.path.join(self.store_dir, "tfidf_index.npz"),
                data=self.matrix.data,
                indices=self.matrix.indices,
                indptr=self.matrix.indptr,
                shape=self.matrix.shape,
            )

    def retrieve(self, question: str, top_k: int = 3, threshold: float = 0.01):
        if not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        order = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "source": self.sources[i],
                "text": self.chunks[i],
                "score": round(float(sims[i]), 3),
            }
            for i in order
            if sims[i] >= threshold
        ]    

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question)
        if not hits:
            return {
                "answer": "Insufficient supporting information in the Knowledge_Base documents.",
                "citations": [],
                "mode": "fallback",
            }
        citations = sorted({h["source"] for h in hits})
        context = "\n".join([f"[{h['source']}] {h['text']}" for h in hits])

        if self.genai_client:
            try:
                prompt = (
                    "Answer strictly using the company policy context below. "
                    "Include source filenames in brackets and never invent facts.\n"
                    f"Context:\n{context}\n\nQuestion: {question}"
                )
                resp = self.genai_client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
                if resp and resp.text:
                    return {"answer": resp.text.strip(), "citations": citations, "mode": "gemini-rag"}
            except Exception:
                pass

        return {"answer": context, "citations": citations, "mode": "vector-tfidf-rag"}