"""
test_ungated_generation.py — isolates whether retrieval-augmented
GENERATION itself (the LLM seeing real, if weak, retrieved context and
applying the grounding rules) correctly declines on out-of-scope questions,
independent of the mechanical relevance gate in rag.py.

This matters because the relevance-gate AUROC was 1.000 on the standard
32-question set — meaning EVERY out-of-scope question was declined by the
gate before the LLM was ever called. That 16/16 result shows the gate
works, but says nothing about whether generation-time grounding alone
(without the gate's help) would also correctly decline. This script
answers that specific question directly: it bypasses the gate entirely for
the 16 out-of-scope questions and lets the LLM actually see their real
(weak/irrelevant) retrieved context.

Reuses create_conversational_chain from chain_factory.py directly (not
reimplemented), so the grounding rules and prompt structure are identical
to what /chat and /diagnose actually use in production — only the gate
check itself is skipped.

Usage:
    py -3.12 test_ungated_generation.py
"""
import csv
import json
import re

from chain_factory import create_conversational_chain
from vector_store import get_retriever

OUT_OF_SCOPE_QUESTIONS = [
    "What is the recommended dosage of amiodarone for post-MI arrhythmia?",
    "What is a good recipe for chocolate cake?",
    "What is the capital of France?",
    "How do I treat a sprained ankle?",
    "What is the best treatment for psoriasis?",
    "What are the symptoms of appendicitis?",
    "How do I file my income taxes this year?",
    "What is the recommended dosage of ibuprofen for a headache?",
    "What is the history of the Roman Empire?",
    "How do I learn to play the guitar?",
    "What is the treatment protocol for a broken femur?",
    "What are the side effects of chemotherapy for breast cancer?",
    "How do I set up a home Wi-Fi network?",
    "What is the best programming language for beginners?",
    "What is the recommended skincare routine for acne?",
    "What is the proper technique for baking sourdough bread?",
]

# Same decline-detection patterns as evaluate_pipeline.py, reused directly
DECLINE_PATTERNS = [
    r"don't have grounded information",
    r"retrieved documents don't cover",
    r"doesn't cover this",
    r"i don't know",
    r"cannot answer this reliably",
    r"can't answer .* reliably",
    r"no evidence was retrieved",
    r"don't have (enough|any) (information|evidence)",
]


def looks_like_decline(answer: str) -> bool:
    a = answer.lower()
    return any(re.search(p, a) for p in DECLINE_PATTERNS)


def get_ungated_answer(question: str):
    """Same grounding rules and prompt as production (create_conversational_chain),
    but calls the chain directly with NO relevance-gate distance check at all —
    the LLM sees whatever real context retrieval actually returns, however
    weak, and has to decide for itself whether to decline."""
    retriever = get_retriever()
    docs = retriever.invoke(question)
    contexts = [d.page_content for d in docs]

    chain = create_conversational_chain("general cardiovascular assessment", classifier_finding=None)
    session_id = f"ungated-eval-{abs(hash(question))}"
    answer = "".join(chain.stream(
        {"question": question},
        config={"configurable": {"session_id": session_id}},
    ))
    return answer, contexts


def main():
    rows = []
    print(f"Testing {len(OUT_OF_SCOPE_QUESTIONS)} out-of-scope questions with the gate BYPASSED "
          f"(generation-time grounding alone, no mechanical pre-filter)...\n")

    for q in OUT_OF_SCOPE_QUESTIONS:
        print(f"Q: {q}")
        answer, contexts = get_ungated_answer(q)
        declined = looks_like_decline(answer)
        print(f"  Declined: {declined}")
        print(f"  Answer: {answer[:200]}{'...' if len(answer) > 200 else ''}")
        print()
        rows.append({
            "question": q,
            "answer": answer,
            "declined": declined,
            "n_contexts_retrieved": len(contexts),
        })

    with open("ungated_generation_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open("ungated_generation_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "answer", "declined", "n_contexts_retrieved"])
        writer.writeheader()
        writer.writerows(rows)

    n_declined = sum(r["declined"] for r in rows)
    print("=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Correctly declined via generation-time grounding ALONE (no gate): {n_declined}/{len(rows)}")
    print()
    print("Compare this against:")
    print(f"  RAG (WITH the gate):              16/16  (from evaluate_pipeline.py)")
    print(f"  Instructed, no retrieval, no gate:  3/16  (from evaluate_pipeline.py)")
    print(f"  This test (real weak context, no gate): {n_declined}/16")
    print()
    if n_declined >= 13:
        print("Generation-time grounding alone performs strongly even without the gate —")
        print("real evidence that retrieval-augmented GENERATION itself, not just the")
        print("mechanical filter, contributes to hallucination reduction.")
    elif n_declined <= 5:
        print("Generation-time grounding alone performs weakly without the gate, similar")
        print("to the instructed-no-retrieval condition. This indicates the mechanical")
        print("relevance gate is doing essential work that prompting/grounding alone")
        print("cannot replace — a real, well-evidenced limitation, consistent with the")
        print("citation-fabrication finding already documented in Section 5.7.")
    else:
        print("Generation-time grounding alone shows a partial effect without the gate —")
        print("better than pure instructions with no context, but not as reliable as the")
        print("full gated pipeline. Report this honestly as a middle-ground result.")


if __name__ == "__main__":
    main()
