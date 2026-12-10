"""
Vector store — ChromaDB (file-based, no server) replacing pgvector.
Carries over TopicBoostedRetriever + TOPIC_HINTS from bare_NutriChatbot.
"""
import os
import re
from typing import List, Set

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.embeddings import get_embedding_function

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "/mnt/ext/barebones_rag/data/chroma")

# ─────────────────────────────────────────────────────────────────────────────
# TOPIC TAXONOMY
# Maps query phrases → topic tags stored in chunk metadata.
# On a cache hit, chunks tagged with the matched topics get a score boost.
# Echocardiography / MI-focused taxonomy (replaces the nutrition-domain one
# this file was forked from). Tag your ingested PDFs' chunks with matching
# doc_topics metadata at ingest time for the boost to actually engage.
# ─────────────────────────────────────────────────────────────────────────────
TOPIC_HINTS = {
    # Myocardial infarction / ischemia
    "myocardial infarction":   {"MI", "myocardial infarction", "ischemia"},
    " mi ":                    {"MI", "myocardial infarction"},
    "heart attack":            {"MI", "myocardial infarction", "post-MI care"},
    "ischemia":                {"ischemia", "MI", "coronary artery disease"},
    "ischaemia":               {"ischemia", "MI", "coronary artery disease"},
    "infarct":                 {"MI", "myocardial infarction", "infarct zone"},
    "coronary artery disease": {"CAD", "coronary artery disease"},
    "coronary":                {"CAD", "coronary artery disease"},
    "angina":                  {"CAD", "stable angina"},
    " acs ":                   {"acute coronary syndrome", "MI"},

    # Wall motion / regional function
    "wall motion":             {"wall motion abnormality", "regional function"},
    "wall motion abnormality": {"wall motion abnormality", "regional function"},
    "hypokinesis":             {"wall motion abnormality", "hypokinesis"},
    "akinesis":                {"wall motion abnormality", "akinesis"},
    "dyskinesis":              {"wall motion abnormality", "dyskinesis"},
    "regional":                {"wall motion abnormality", "regional function"},
    "apical":                  {"apical segment", "wall motion abnormality"},
    "septal":                  {"septal wall", "wall motion abnormality"},
    "inferior wall":           {"inferior wall", "wall motion abnormality"},
    "anterior wall":           {"anterior wall", "wall motion abnormality"},

    # Global function / measurements
    "lvef":                    {"LVEF", "ejection fraction", "systolic function"},
    "ejection fraction":       {"LVEF", "ejection fraction", "systolic function"},
    "systolic function":       {"systolic function", "LVEF"},
    "diastolic function":      {"diastolic function"},
    "left ventricle":          {"left ventricle", "LV structure"},
    "lv":                      {"left ventricle", "LV structure"},
    "cardiomyopathy":          {"cardiomyopathy"},
    "left atrium":             {"left atrium", "chamber size"},
    "chamber size":            {"chamber size"},
    "hypertrophy":             {"hypertrophy", "LV structure"},

    # Valves
    "mitral valve":            {"mitral valve", "valvular disease"},
    "aortic valve":            {"aortic valve", "valvular disease"},
    "tricuspid":               {"tricuspid valve", "valvular disease"},
    "valve":                   {"valvular disease"},
    "regurgitation":           {"valvular disease", "regurgitation"},
    "stenosis":                {"valvular disease", "stenosis"},

    # Heart failure
    "heart failure":           {"heart failure", "HF management"},
    "hfref":                   {"heart failure", "HFrEF", "systolic function"},
    "hfpef":                   {"heart failure", "HFpEF", "diastolic function"},

    # Imaging/technical
    "echocardiogram":          {"echocardiography", "imaging technique"},
    "echo":                    {"echocardiography", "imaging technique"},
    "doppler":                 {"doppler", "imaging technique"},
    "strain":                  {"strain imaging", "wall motion abnormality"},

    # General CVD
    "cvd":                     {"CVD", "cardiovascular disease"},
    "cardiovascular":          {"CVD", "cardiovascular disease"},
    "heart disease":           {"CVD", "cardiovascular disease"},
}


def detect_query_topics(query: str) -> Set[str]:
    """Return the union of all topic tags matched by the query string.

    Uses regex word-boundary matching (\\b) rather than plain substring
    checks — this correctly handles phrases next to punctuation (e.g. "MI,"
    or "(MI") without needing every short entry manually space-padded, and
    without false-matching inside unrelated words (e.g. "administer").
    """
    q = query.lower()
    matched: Set[str] = set()
    for phrase, topics in TOPIC_HINTS.items():
        pattern = r"\b" + re.escape(phrase.strip().lower()) + r"\b"
        if re.search(pattern, q):
            matched.update(topics)
    return matched


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVERS
# ─────────────────────────────────────────────────────────────────────────────
class TopicBoostedRetriever(BaseRetriever):
    """
    Wraps a base retriever and re-ranks results by topic overlap.

    1. Fetch a wide candidate pool from the base retriever
    2. Detect query topics from TOPIC_HINTS + patient_conditions
    3. Score: base_rank_score + boost_factor * overlap_ratio
    4. Return top_k

    Chunks without topic metadata keep their embedding rank — the boost is
    additive, not exclusive.
    """
    base_retriever: BaseRetriever
    top_k: int = 5
    boost_factor: float = 0.5
    patient_conditions: List[str] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        candidates = self.base_retriever.invoke(query)
        if not candidates:
            return []

        query_topics = detect_query_topics(query)
        for cond in self.patient_conditions:
            query_topics |= detect_query_topics(cond)

        if not query_topics:
            return candidates[: self.top_k]

        scored = []
        for rank, doc in enumerate(candidates):
            base_score = 1.0 / (rank + 1)
            doc_topics = set(doc.metadata.get("doc_topics", []))
            overlap = len(query_topics & doc_topics) / len(query_topics) if query_topics else 0.0
            scored.append((base_score + self.boost_factor * overlap, rank, doc))

        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[: self.top_k]
        n_boosted = sum(
            1 for _, _, d in top
            if set(d.metadata.get("doc_topics", [])) & query_topics
        )
        print(
            f"[TopicBoost] topics={sorted(query_topics)} | "
            f"boosted {n_boosted}/{self.top_k}"
        )
        return [doc for _, _, doc in top]


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FACTORY
# ─────────────────────────────────────────────────────────────────────────────
_chroma_db = None


def _get_chroma() -> Chroma:
    global _chroma_db
    if _chroma_db is None:
        _chroma_db = Chroma(
            collection_name="knowledge",
            persist_directory=CHROMA_PATH,
            embedding_function=get_embedding_function(),
        )
    return _chroma_db


def get_retriever(patient_conditions: List[str] = None) -> BaseRetriever:
    """
    Returns a TopicBoostedRetriever over the single ChromaDB knowledge collection.
    patient_conditions adds extra topic signals for reranking (e.g. ["Hypertension", "T2DM"]).

    NOTE: MMR search was tried here and reverted — on narrow, specific
    queries (like a classifier-driven MI query) it pulled in off-topic
    chunks specifically BECAUSE they were diverse from the rest, not
    because they were relevant. Plain similarity + the topic boost below
    performed better in practice.
    """
    db = _get_chroma()
    base_retriever = db.as_retriever(search_kwargs={"k": 15}
)
    return TopicBoostedRetriever(
        base_retriever=base_retriever,
        top_k=5,
        boost_factor=0.5,
        patient_conditions=patient_conditions or [],
    )


def get_best_similarity_distance(query: str, k: int = 3) -> float:
    """Returns the smallest (best) L2 distance between the query and the top-k
    candidates — lower means more similar. Used as a pre-check gate so we can
    skip calling the LLM entirely when nothing genuinely relevant was found,
    rather than relying on prompt instructions alone to catch it."""
    db = _get_chroma()
    results = db.similarity_search_with_score(query, k=k)
    if not results:
        return float("inf")
    return min(score for _, score in results)


def get_chroma_for_ingest() -> Chroma:
    """Returns the Chroma instance for direct document ingestion."""
    return _get_chroma()
