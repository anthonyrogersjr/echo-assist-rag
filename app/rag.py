"""
RAG orchestration — stripped of CLaRa, patient auth, and multi-tenancy.
Exposes rag_stream() which yields LLM tokens for StreamingResponse.
"""
import re
from typing import Generator

from app.chain_factory import _format_docs, create_conversational_chain
from app.llm import get_direct_llm_response
from app.vector_store import get_best_similarity_distance, get_retriever


# Calibrate this once you have real distance numbers from your machine —
# see the calibration step. Below this value = confident match, proceed;
# above = too weak, decline without calling the LLM.
RELEVANCE_THRESHOLD = 0.80

# EXPERIMENTAL: if an answer lacks citations, automatically ask the model
# to rewrite it once with citations before falling back to the warning.
# Toggle this off to easily compare behavior with/without the retry.
ENABLE_CITATION_RETRY = True

# Matches "Source 1", "Source 2", "Sources 1 and 3", etc. — the citation
# format the grounding rules (chain_factory.py) instruct the model to use.
CITATION_PATTERN = re.compile(r"\bSources?\s+\d+", re.IGNORECASE)

# If the model's own generated text matches one of these, it's a legitimate
# self-decline (correctly following grounding rule 3) — these are SUPPOSED
# to have no citations, and should not be flagged as a violation.
SELF_DECLINE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"don'?t have (enough|grounded) information",
        r"retrieved (documents|evidence) don'?t cover",
        r"doesn'?t cover this",
        r"documents? don'?t (contain|cover|address)",
        r"cannot (determine|answer) this",
        r"insufficient (evidence|information)",
    ]
]

UNCITED_WARNING = (
    " [NOTE: This answer did not cite specific sources from the retrieved "
    "evidence, despite the system being instructed to do so. Treat this "
    "response with extra caution — it may contain claims not actually "
    "supported by the retrieved literature. Verify independently before "
    "relying on it.]"
)

FABRICATED_CITATION_WARNING = (
    " [NOTE: This answer cites a Source number that doesn't correspond to "
    "any actually-retrieved evidence for this question — the citation "
    "itself appears to be fabricated. Treat this response with extra "
    "caution and verify independently before relying on it.]"
)

FABRICATED_REFERENCE_WARNING = (
    " [NOTE: This answer includes a reference (e.g. an external citation, "
    "URL, or bibliography entry) that does not appear anywhere in the "
    "actual retrieved evidence — it appears to be invented. Treat this "
    "response with extra caution and verify independently before relying "
    "on it.]"
)


def _extract_cited_numbers(text: str) -> set:
    """Pulls out every integer following a 'Source'/'Sources' mention —
    handles both 'Source 2' and 'Sources 1 and 3' / 'Sources 1, 2, and 4'."""
    numbers = set()
    for match in re.finditer(r"\bSources?\s+((?:\d+\s*(?:,|and)?\s*)+)", text, re.IGNORECASE):
        for num in re.findall(r"\d+", match.group(1)):
            numbers.add(int(num))
    return numbers


def _has_fabricated_citation_numbers(text: str, real_doc_count: int) -> bool:
    """True if the answer cites a Source number outside the range of what
    was actually retrieved for this question — e.g. citing 'Source 5' when
    only 3 excerpts genuinely exist. Doesn't require trusting the model at
    all; it's a plain range check against a number we already know."""
    if real_doc_count <= 0:
        return False
    cited = _extract_cited_numbers(text)
    return any(n < 1 or n > real_doc_count for n in cited)


_URL_PATTERN = re.compile(r"https?://\S+")


def _has_fabricated_reference(text: str, context: str) -> bool:
    """True if the answer contains a URL that doesn't appear anywhere in
    the actual retrieved context — a cheap, reliable signal that the model
    invented an external-looking reference rather than citing what it was
    actually given (e.g. a plausible-sounding 'ACC guidelines' URL that
    was never in any retrieved excerpt)."""
    urls_in_answer = _URL_PATTERN.findall(text)
    return any(url not in context for url in urls_in_answer)


def identify_target_topic(question: str) -> str:
    """Lightweight LLM call to extract the primary echocardiography/CVD topic
    from the question (e.g. a measurement, structure, or condition), so the
    system prompt can be focused on it. Returns a generic fallback if the
    question doesn't clearly reference one."""
    prompt = (
        f'Identify the primary echocardiography or cardiovascular disease topic '
        f'in this question — e.g. a measurement ("LVEF", "aortic valve area"), '
        f'a structure ("mitral valve", "left ventricle"), or a condition '
        f'("aortic stenosis", "cardiomyopathy"). '
        f'If one is clearly mentioned, return only that name. '
        f'If none is mentioned, return "general cardiovascular assessment".\n'
        f'Question: "{question}"\nTopic:'
    )
    result = get_direct_llm_response(prompt)

    # The LLM is instructed to return a bare topic name, but nothing enforces
    # that — this result gets spliced directly into the system prompt via
    # f-string in chain_factory.get_system_template(), so cap it to a single
    # short line to avoid prompt injection / bloat if the model ever ignores
    # the instruction and returns something longer.
    if result:
        result = result.strip().splitlines()[0].strip().strip('"').strip("'")
        MAX_LEN = 80
        if len(result) > MAX_LEN:
            result = result[:MAX_LEN].rsplit(" ", 1)[0]

    target_topic = result or "general cardiovascular assessment"
    print(f"[RAG] target topic: {target_topic}")
    return target_topic


def _topic_from_label(label: str) -> str:
    """Map a classifier label directly to a focused retrieval/system-prompt
    topic — skips the guessing identify_target_topic() would otherwise do.

    "Normal" mapping updated: the original phrase ("normal echocardiographic
    findings and systolic function assessment") was found to embed poorly
    against genuinely relevant normal-reference-value content — that content
    is about chamber DIMENSIONS/structure, not systolic FUNCTION specifically,
    and the two don't embed close together despite both being "normal"
    findings. Verified via check_new_docs.py: the Mukherjee et al. chamber-
    dimensions reference paper ranked outside the top 30 for the old phrase,
    but rank 1-3 for phrasing that included "chamber dimensions" explicitly.
    Broadened to cover both so structure- and function-focused content can
    both surface.
    """
    mapping = {
        "MI": "myocardial infarction (MI) and regional wall motion abnormality assessment",
        "Normal": "normal echocardiographic findings, systolic function, and chamber dimensions",
    }
    return mapping.get(label, "general cardiovascular assessment")


def _attempt_citation_retry(question: str, context: str, first_answer: str, problem: str) -> str | None:
    """
    Given an answer with a citation problem (missing, fabricated number, or
    fabricated reference), tries ONE corrective regeneration — reusing the
    ALREADY-fetched context (see rag_stream) rather than re-running
    retrieval, and doing a single direct LLM call rather than going through
    the full conversational chain again (which would trigger a fresh,
    irrelevant retrieval keyed on the correction text itself — see
    chain_factory._retrieval_query — and would pollute the session's
    visible chat history with an internal correction turn).

    Returns the corrected answer text, or None if the retry itself failed.
    """
    try:
        correction_prompt = (
            f"Retrieved Evidence:\n{context}\n\n"
            f"Original Question: {question}\n\n"
            f"Your previous answer had a problem: {problem}\n"
            f"Previous answer:\n\"{first_answer}\"\n\n"
            f"Rewrite this answer so that every substantive claim cites which "
            f"Source number it actually comes from (e.g. \"Source 2 indicates...\"), "
            f"using ONLY the Source numbers that actually appear in the Retrieved "
            f"Evidence above. Do not invent external references, URLs, or "
            f"bibliography entries — the numbered Sources above are the only "
            f"citations that exist. Keep the same factual content — only fix "
            f"the citations, do not introduce new claims."
        )
        retry_text = get_direct_llm_response(correction_prompt)
        return retry_text.strip() if retry_text else None
    except Exception as e:
        print(f"[RAG] Citation retry failed ({e}) — falling back to original answer")
        return None


def rag_stream(
    question: str,
    session_id: str,
    classifier_finding: str | None = None,
    classifier_label: str | None = None,
) -> Generator[str, None, None]:
    """
    Embed → retrieve → stream tokens from the LCEL chain.
    Yields raw text chunks suitable for SSE or plain StreamingResponse.

    classifier_finding / classifier_label: see chain_factory.create_conversational_chain.

    Before calling the LLM, checks whether retrieval actually found anything
    relevant (via RELEVANCE_THRESHOLD). If not, declines directly rather than
    trusting the model's system-prompt instructions alone to catch it — this
    is a stronger anti-hallucination guarantee than prompt wording, since it
    prevents the LLM from ever being asked to generate on empty context.
    """
    try:
        if classifier_label:
            target_topic = _topic_from_label(classifier_label)
            print(f"[RAG] target topic (from classifier): {target_topic}")
        else:
            target_topic = identify_target_topic(question)

        # Mirrors chain_factory._retrieval_query exactly, so this pre-check
        # reflects what the chain will actually search on.
        retrieval_query = f"{target_topic}\n{question}" if classifier_finding else question
        best_distance = get_best_similarity_distance(retrieval_query)
        print(f"[RAG] Best retrieval distance: {best_distance:.3f}")

        if RELEVANCE_THRESHOLD is not None and best_distance > RELEVANCE_THRESHOLD:
            print(f"[RAG] Retrieval too weak ({best_distance:.3f} > {RELEVANCE_THRESHOLD}) — declining without calling LLM")
            yield (
                "I don't have grounded information on this in the retrieved documents, "
                "so I can't answer it reliably. This system is scoped to echocardiography/"
                "CVD topics covered by its ingested literature — for anything outside that "
                "(e.g. medication dosing), please consult a clinician or appropriate "
                "reference directly."
            )
            return

        # Fetch the real retrieved context ONCE here — reused for the
        # citation-number/reference validation below AND passed directly
        # to the retry function if needed, so we never re-run retrieval
        # redundantly and always validate against the actual evidence
        # count for THIS specific question.
        docs = get_retriever().invoke(retrieval_query)
        context = _format_docs(docs)
        real_doc_count = len(docs)

        chain = create_conversational_chain(target_topic, classifier_finding=classifier_finding)
    except Exception as e:
        print(f"[RAG error] failed to set up chain: {e}")
        yield "Sorry, something went wrong setting up your request. Please try again."
        return

    try:
        # Buffer the first attempt fully rather than streaming it live —
        # we need to see the complete answer before deciding whether a
        # citation retry is needed, so nothing is shown to the user until
        # the final chosen version is ready. Trades a slightly later start
        # for never showing two conflicting answers in sequence.
        def _diagnose(text: str):
            """Returns (problem_description, warning) or (None, None) if the
            answer is fine — checked in order: legitimate decline first
            (never flagged), then the three real problems."""
            if any(p.search(text) for p in SELF_DECLINE_PATTERNS):
                return None, None
            if not text.strip():
                return None, None
            if not CITATION_PATTERN.search(text):
                return "it had no source citations at all", UNCITED_WARNING
            if _has_fabricated_citation_numbers(text, real_doc_count):
                return (f"it cited a Source number that doesn't exist (only "
                         f"{real_doc_count} sources were actually retrieved)"), FABRICATED_CITATION_WARNING
            if _has_fabricated_reference(text, context):
                return "it included a reference/URL not found in the retrieved evidence", FABRICATED_REFERENCE_WARNING
            return None, None

        first_answer = "".join(chain.stream(
            {"question": question},
            config={"configurable": {"session_id": session_id}},
        ))

        problem, warning = _diagnose(first_answer)
        final_answer = first_answer

        if problem and ENABLE_CITATION_RETRY:
            print(f"[RAG] Answer had a citation problem ({problem}) — attempting one corrective retry")
            retry_text = _attempt_citation_retry(question, context, first_answer, problem)
            if retry_text:
                final_answer = retry_text
                problem, warning = _diagnose(final_answer)
                print(f"[RAG] Retry {'succeeded' if not problem else 'still had a problem: ' + problem}")

        # Simulate streaming for the final chosen answer (word-by-word),
        # since we already have the complete text at this point rather
        # than genuinely-live tokens.
        for word in final_answer.split(" "):
            yield word + " "

        if problem:
            print(f"[RAG] Final answer still had a problem ({problem}) — appending caution warning")
            yield warning
    except Exception as e:
        print(f"[RAG error] failed mid-stream: {e}")
        yield "\n\n[Sorry, an error occurred while generating the response.]"
