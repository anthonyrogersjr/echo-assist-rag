import hashlib
import os
import uuid

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.ingestion import SUPPORTED_EXTENSIONS, chunk_text, extract_text
from app.rag import rag_stream
from app.vector_store import detect_query_topics, get_chroma_for_ingest
from app.video_classifier import classify_video
app = FastAPI(title="Barebones RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ─────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    question: str
    session_id: str = ""


class ChatResponse(BaseModel):
    answer: str
    session_id: str


# ── Endpoints ──────────────────────────────────────────────────────────────────


@app.get("/health")
def health():
    try:
        db = get_chroma_for_ingest()
        count = db._collection.count()
    except Exception:
        count = -1
    return {"status": "ok", "chunks_in_store": count}


@app.post("/chat")
def chat(body: ChatRequest):
    """Streaming SSE chat. Each chunk is `data: <text>\\n\\n`, ending with `data: [DONE]\\n\\n`."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    session_id = body.session_id or str(uuid.uuid4())

    def generate():
        for chunk in rag_stream(body.question, session_id):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"X-Session-ID": session_id},
    )


@app.post("/chat/sync", response_model=ChatResponse)
def chat_sync(body: ChatRequest):
    """Non-streaming version — returns the full answer as JSON."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    session_id = body.session_id or str(uuid.uuid4())
    answer = "".join(rag_stream(body.question, session_id))
    return ChatResponse(answer=answer, session_id=session_id)


@app.post("/diagnose")
async def diagnose(
    file: UploadFile,
    question: str = Form(default=""),
    session_id: str = Form(default=""),
):
    """
    Upload an echo video (.dcm), classify it (MI vs Normal), then stream a
    RAG-grounded explanation of the finding using the ingested CVD literature.

    The classifier result is sent first as a distinct SSE event so the UI can
    show it immediately (e.g. as a badge) before the explanation streams in.
    """
    content = await file.read()

    try:
        result = classify_video(content)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not process video: {e}")

    session_id = session_id or str(uuid.uuid4())

    finding_text = (
        f"Automated classifier result — Label: {result['label']}, "
        f"Confidence: {result['confidence']:.1%} "
        f"(MI probability: {result['per_class'].get('MI', 0):.1%}, "
        f"Normal probability: {result['per_class'].get('Normal', 0):.1%}). "
        f"This is a preliminary automated signal from a frame-based image "
        f"classifier, not a confirmed diagnosis."
    )
    user_question = question.strip() or (
        "Explain this finding and its clinical significance, and what it is "
        "typically associated with."
    )

    def generate():
        yield f"data: [CLASSIFIER] {result['label']} ({result['confidence']:.1%} confidence)\n\n"
        for chunk in rag_stream(user_question, session_id, classifier_finding=finding_text,
                                 classifier_label=result["label"]):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "X-Session-ID": session_id,
            "X-Classifier-Label": result["label"],
            "X-Classifier-Confidence": f"{result['confidence']:.4f}",
        },
    )


@app.post("/ingest")
async def ingest(file: UploadFile):
    """Upload a PDF, DOCX, TXT, or MD file and add it to the knowledge store."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported type: {ext}")

    content = await file.read()
    text = extract_text(ext, content)
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=422, detail="No text could be extracted from this file")

    file_hash = hashlib.sha256(content).hexdigest()[:16]
    ids = [f"{file_hash}_{i}" for i in range(len(chunks))]

    db = get_chroma_for_ingest()
    existing = set(db._collection.get(ids=ids)["ids"])
    new_chunks = [(c, i) for c, i in zip(chunks, ids) if i not in existing]

    if new_chunks:
        texts, new_ids = zip(*new_chunks)
        # Fixed to match ingest.py's CLI path: a chunk matching zero topic
        # keywords gets an empty doc_topics list, and ChromaDB rejects
        # empty-list metadata values outright — this was silently killing
        # ENTIRE file inserts (one bad chunk in a batch kills the whole
        # batch), the exact same bug that dropped the dyslipidaemia CPG
        # earlier tonight before ingest.py got this fix. This endpoint
        # never got the same fix at the time — now it matches.
        metadatas = [{"doc_topics": list(detect_query_topics(t)) or ["general"]} for t in texts]
        db.add_texts(list(texts), ids=list(new_ids), metadatas=metadatas)

    return {
        "filename": file.filename,
        "chunks_added": len(new_chunks),
        "chunks_skipped": len(chunks) - len(new_chunks),
    }
