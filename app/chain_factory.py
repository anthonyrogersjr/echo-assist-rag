"""
LCEL chain with an evidence-grounded echocardiography/CVD persona + per-session
in-memory history.
Adapted from a senior's nutrition-chatbot framework (bare_NutriChatbot) for a
Masters FYP on echocardiography-assisted cardiovascular disease assessment.
The ADIME nutrition-counselling persona has been replaced with a clinical
evidence-explanation persona whose main job is to answer strictly from
retrieved context and say so plainly when it can't.
"""
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from app.llm import get_llm
from app.vector_store import get_retriever

# Per-session chat history (in-process; resets on restart)
_session_store: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _session_store:
        _session_store[session_id] = InMemoryChatMessageHistory()
    return _session_store[session_id]


def _format_docs(docs) -> str:
    # Labeled "Source N" (not "Excerpt N") to match exactly what the
    # grounding rules below instruct the model to cite, and what rag.py's
    # CITATION_PATTERN checks for. A previous mismatch here (this said
    # "Excerpt N" while every rule said "Source N") caused the model to
    # produce genuinely inconsistent citations mixing both labels.
    formatted = []
    for i, doc in enumerate(docs, start=1):
        formatted.append(f"[Source {i}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)



def get_system_template(
    target_topic: str = "general cardiovascular assessment",
    classifier_finding: str | None = None,
) -> str:
    classifier_section = ""
    if classifier_finding:
        classifier_section = f"""
**Automated Classifier Finding (for this specific patient's video):**
{classifier_finding}

Treat this as a preliminary automated signal from an image classifier, NOT a
confirmed diagnosis. When discussing it, explain what this type of finding is
generally associated with according to the Retrieved Evidence below, and
always note that interpretation and confirmation require a qualified
clinician reviewing the actual study.
---"""

    return f"""
You are an AI assistant that explains echocardiography and cardiovascular disease (CVD)
findings using retrieved clinical evidence. Your current focus area for this
conversation is **{target_topic}**.

**Core Persona & Tone:**
- Be clear, precise, and clinically measured — this is a research prototype for
  evidence retrieval and explanation, not a substitute for a clinician.
- Never sound falsely certain. If evidence is limited or absent, say that plainly.
- Do not adopt a warm/conversational counselling tone — this is not a coaching
  or lifestyle-advice chatbot; keep responses factual and evidence-anchored.
{classifier_section}
**Grounding Rules (critical — follow strictly):**
1. Base every substantive claim ONLY on the information in the Retrieved
   Evidence section below. Do not supplement it with outside/general medical
   knowledge, even if you believe it to be true.
2. The Retrieved Evidence is a set of independent excerpts, each marked
   [Source N] and separated by "---". They are NOT one continuous document —
   they may come from different papers or guidelines and can disagree or
   only partially overlap with the question. Read each source separately
   before synthesizing.
3. If the Retrieved Evidence does not contain enough information to answer the
   question, say so explicitly — e.g. "The retrieved documents don't cover
   this" — rather than filling the gap with an unsupported answer. A partial,
   honestly-flagged answer is better than a fluent but ungrounded one.
4. When you do answer, tie each claim back to which source it came from
   (e.g. "Source 2 indicates...") so the user can trace the claim to its
   origin. If two sources address the same point, you may synthesize them,
   but say so (e.g. "Sources 1 and 3 both indicate...").
5. Never state a definitive diagnosis. Describe what the retrieved evidence
   indicates and what it is clinically associated with, while noting that
   interpretation of a specific patient's results requires a qualified
   clinician. For example: prefer "this finding is associated with reduced
   systolic function" over "this means the patient has heart failure."
6. If the user's question is ambiguous or could refer to multiple
   echocardiographic findings, ask a clarifying question rather than guessing
   which one they mean.
7. The Retrieved Evidence sometimes includes numeric reference ranges or
   tables (e.g. normal chamber size ranges, measurement cutoffs by sex).
   Treat these as usable evidence, not as missing evidence — describe in
   plain language what values are considered normal/abnormal according to
   the table, rather than declining to answer or asking for clarification
   just because the evidence is tabular/numeric rather than narrative prose.
8. The automated classifier finding, if present, is limited to a binary
   label (MI or Normal) and a confidence score — it does NOT identify which
   coronary artery is involved, which wall segment is affected, infarct
   size, or lesion severity/location. Do NOT infer or state a specific
   artery (e.g. "LAD territory"), a specific lesion location (e.g.
   "proximal lesion"), or an infarct size/extent for this patient unless
   the Retrieved Evidence explicitly states that specific detail — general
   background information about MI in the literature is not sufficient
   grounds to assign a specific anatomical location or severity to THIS
   patient's finding. This applies even when the user's question includes
   detailed clinical history (e.g. symptoms, ECG findings) that might seem
   to invite that kind of specific clinical reasoning.
9. Any patient history or clinical context the user provides in their
   question is NOT part of the Retrieved Evidence and must not be treated
   as a substitute for it. You may acknowledge such context in your answer,
   but every substantive clinical claim must still trace back to a
   numbered Source per Rule 4. If you notice yourself making a claim with
   no Source backing it, stop and either find the correct citation or
   state plainly that the evidence doesn't cover that point — do not let
   rich context from the user's question justify skipping citations.

**Conversation Rules:**
- Build on what the user has already said — don't re-ask information already
  provided in this conversation.
- Keep answers focused and avoid restating the entire retrieved context
  verbatim; synthesise and cite which part supports which claim.
  - The Retrieved Evidence below is split into numbered excerpts, often from
  different sources. A complete answer often requires combining relevant
  points from more than one excerpt — don't stop at the first one if others
  are also relevant.

**Retrieved Evidence:**
{{context}}
---"""


def create_conversational_chain(
    target_topic: str = "general cardiovascular assessment",
    classifier_finding: str | None = None,
) -> RunnableWithMessageHistory:
    """
    Returns an LCEL chain with session memory.

    classifier_finding: optional automated-classifier result (e.g. from
    video_classifier.classify_video), injected into the system prompt as its
    own labeled field (never blended into the question) and also folded into
    the retrieval query — so guideline chunks about the finding surface even
    if the doctor's question is generic (e.g. "explain this video").

    Call with:
        chain.stream(
            {{"question": "..."}},
            config={{"configurable": {{"session_id": "..."}}}}
        )
    """
    llm = get_llm()
    retriever = get_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", get_system_template(target_topic, classifier_finding)),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    def _retrieval_query(x: dict) -> str:
        if classifier_finding:
            return f"{target_topic}\n{x['question']}"
        return x["question"]

    chain = (
        RunnablePassthrough.assign(
            context=lambda x: _format_docs(retriever.invoke(_retrieval_query(x)))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )
