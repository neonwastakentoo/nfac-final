"""Block 2: Hybrid Search & RAG (BM25 + char n-gram cosine) with live reindexing and grounded answering."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from invoiceguard.llm import LLMClient
from invoiceguard.schemas import RagChunk

WORD_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁәғқңөұүһіӘҒҚҢӨҰҮҺІ0-9]+")

STOPWORDS = {
    "в", "во", "на", "у", "и", "к", "по", "от", "до", "за", "из", "с", "со", "о", "об",
    "для", "при", "без", "или", "но", "а", "не", "ни", "ли", "же", "бы", "как", "что",
    "это", "все", "всё", "если", "то", "какой", "какая", "какие", "какое", "сколько",
    "где", "когда", "кто", "чем", "год", "года", "году", "the", "a", "an", "in", "on",
    "of", "to", "for", "with", "is", "are", "was", "what", "how", "and", "or",
}


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in WORD_RE.findall(text):
        tok = raw.lower()
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        # Keep numbers/IDs exact; stem long alphabetic words to 5-char prefix for RU/KZ morphology
        if tok.isalpha() and len(tok) >= 6:
            tokens.append(tok[:5])
        else:
            tokens.append(tok)
    return tokens


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    content = " ".join(_tokenize(text))
    if len(content) < n:
        return Counter([content]) if content else Counter()
    return Counter(content[i : i + n] for i in range(len(content) - n + 1))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class RagAnswer(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    has_answer: bool


class HybridRAG:
    """Hybrid BM25 + character trigram RAG engine supporting live update/delete reindexing."""

    def __init__(self, kb_dir: Path, min_score_threshold: float = 0.55) -> None:
        self.kb_dir = kb_dir
        self.min_score_threshold = min_score_threshold
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self.reindex()

    def _split_markdown(self, doc_id: str, text: str) -> list[dict[str, Any]]:
        """Split a Markdown document into coherent section chunks."""
        sections = re.split(r"\n(?=##\s)", text.strip())
        chunks: list[dict[str, Any]] = []
        header = ""
        for idx, sec in enumerate(sections):
            sec = sec.strip()
            if not sec:
                continue
            if idx == 0 and sec.startswith("# "):
                header = sec.splitlines()[0].lstrip("# ").strip()
            body = sec if idx == 0 or not header else f"{header}\n{sec}"
            chunks.append(
                {
                    "doc_id": doc_id,
                    "source": doc_id,
                    "chunk_index": len(chunks),
                    "text": body,
                    "tokens": _tokenize(body),
                    "ngrams": _char_ngrams(body),
                }
            )
        return chunks

    def reindex(self) -> int:
        """Rebuild the in-memory hybrid index from all .md files in kb_dir."""
        self._chunks = []
        if self.kb_dir.exists():
            for md_path in sorted(self.kb_dir.glob("*.md")):
                text = md_path.read_text(encoding="utf-8")
                self._chunks.extend(self._split_markdown(md_path.name, text))
        corpus = [c["tokens"] for c in self._chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        return len(self._chunks)

    def upsert_document(self, filename: str, content: str) -> int:
        """Add or update a KB document and immediately reindex."""
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        (self.kb_dir / filename).write_text(content, encoding="utf-8")
        return self.reindex()

    def delete_document(self, filename: str) -> int:
        """Delete a KB document and immediately reindex."""
        target = self.kb_dir / filename
        if target.exists():
            target.unlink()
        return self.reindex()

    def list_documents(self) -> list[str]:
        if not self.kb_dir.exists():
            return []
        return sorted(p.name for p in self.kb_dir.glob("*.md"))

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        *,
        simulate_empty: bool = False,
    ) -> list[RagChunk]:
        """Hybrid search returning top-k scored chunks (or [] if below relevance threshold)."""
        if simulate_empty or not self._chunks or self._bm25 is None:
            return []

        q_tokens = _tokenize(query)
        q_ngrams = _char_ngrams(query)
        if not q_tokens:
            return []

        bm25_scores = self._bm25.get_scores(q_tokens)

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(self._chunks):
            raw_bm = max(0.0, float(bm25_scores[idx]))
            # Saturating BM25 normalization (never inflates weak accidental matches to 1.0!)
            bm_sat = raw_bm / (raw_bm + 3.0) if raw_bm > 0 else 0.0
            cos = _cosine(q_ngrams, chunk["ngrams"])
            # Exact identifier/content boost
            exact_hits = sum(
                1 for tok in q_tokens if len(tok) >= 5 and tok in chunk["tokens"]
            )
            exact_boost = min(0.35, exact_hits * 0.15)
            score = round(0.55 * bm_sat + 0.45 * cos + exact_boost, 4)
            # Require at least one lexical or strong trigram signal
            if score >= self.min_score_threshold and (raw_bm > 0.3 or cos >= 0.28):
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            RagChunk(
                doc_id=ch["doc_id"],
                source=ch["source"],
                chunk_index=ch["chunk_index"],
                text=ch["text"],
                score=sc,
            )
            for sc, ch in scored[:top_k]
        ]

    def answer_question(
        self,
        query: str,
        llm: LLMClient,
        top_k: int = 3,
        *,
        simulate_empty: bool = False,
    ) -> tuple[RagAnswer, list[RagChunk]]:
        """Retrieve relevant chunks and produce a grounded answer (or explicit no-data refusal)."""
        chunks = self.retrieve(query, top_k=top_k, simulate_empty=simulate_empty)
        if not chunks:
            return (
                RagAnswer(
                    answer="В базе знаний нет данных для ответа на этот вопрос.",
                    sources=[],
                    has_answer=False,
                ),
                [],
            )

        context_block = "\n\n---\n\n".join(
            f"[Источник: {c.source}]\n{c.text}" for c in chunks
        )
        system_prompt = (
            "Ты финансовый ассистент. Отвечай СТРОГО на основе приведенных фрагментов базы знаний. "
            "Если ответа в фрагментах нет — верни has_answer=false и прямо скажи, что данных нет. "
            "Верни JSON: {\"answer\": str, \"sources\": [str], \"has_answer\": bool}."
        )
        user_prompt = f"Вопрос: {query}\n\nФрагменты базы знаний:\n{context_block}"
        ans, _ = llm.complete_structured(
            schema=RagAnswer,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            mock_hint={
                "task": "rag_answer",
                "chunks": [c.model_dump() for c in chunks],
            },
        )
        return ans, chunks
