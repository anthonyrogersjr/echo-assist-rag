"""
evaluate_pipeline.py — Standalone-LLM vs Instructed-No-Retrieval vs RAG
comparison + RAGAS evaluation.

This is the core evidence for your research question: does retrieval
specifically reduce hallucination, or does most of the improvement come
just from having grounding instructions present at all?

THREE conditions are now compared per question:
1. RAG — full pipeline: retrieval + grounding instructions + relevance gate
   (rag_stream, same function /chat and /diagnose use).
2. Instructed, no retrieval — the SAME grounding instructions and system
   prompt as RAG (reused directly from chain_factory.get_system_template,
   not reimplemented), but with NO retrieved context at all. Isolates
   whether instructions alone (without real retrieved evidence to ground
   in) are enough to prevent fabrication.
3. Bare standalone — no retrieval, no instructions at all. The original
   baseline condition.

Comparing RAG against condition 2 (not just condition 3) is what actually
isolates retrieval's contribution — comparing only against condition 3
conflates "having instructions" with "having retrieval," which is exactly
the confound identified in review.

FAITHFULNESS METRIC EXCLUDED: confirmed (twice — once on a 6-question pilot,
again on the full 32-question set) that RAGAS's Faithfulness metric fails
consistently with a local llama3 judge. It requires the judge to produce
structured, parseable output for a multi-step claim-extraction/entailment
process, which llama3 could not do reliably even with RAGAS's automatic
output-repair retries — and at 32-question scale this was projected to take
2+ hours while still failing on most questions. Excluded rather than
re-attempted; documented as a limitation of local-model-based evaluation.

Usage:
    py -3.12 evaluate_pipeline.py

Outputs:
    eval_results.csv    — every question, all three answers, decline flags
    eval_results.json   — same data, structured (includes retrieved contexts)
    ragas_results.csv   — per-question RAGAS scores (Answer Relevancy only)

IMPORTANT LIMITATION (document this in your writeup): RAGAS scores here use
your local llama3 as BOTH the answer generator and the judge. Judge quality
affects how trustworthy these scores are — a stronger, independent judge
(e.g. GPT-4o-mini) would be more rigorous. This is what's available without
extra API cost/setup; note it as a limitation, not hide it.
"""
import csv
import json
import re

from llm import get_llm
from rag import rag_stream
from vector_store import get_retriever, get_best_similarity_distance
from chain_factory import get_system_template

# ─────────────────────────────────────────────────────────────────────────
# TEST QUESTION SET
# 16 in-scope questions spanning every major document in the corpus (wall
# motion/MI, stress echo, LVEF/chamber quantification, dyslipidaemia,
# diabetes, physical activity, AI-in-echo-reporting) and 16 out-of-scope
# questions across clearly unrelated domains. 32 total — large enough to
# report as a real (if still modest) evaluation set, not just a pilot.
# ─────────────────────────────────────────────────────────────────────────
EVAL_QUESTIONS = [
    # ── In-scope — should retrieve relevant chunks and answer with citations ──
    # Wall motion / MI (fcvm, ceem, cureus papers)
    {"question": "What does a regional wall motion abnormality indicate after myocardial infarction?", "in_scope": True},
    {"question": "What is the difference between STEMI and NSTEMI in terms of wall motion abnormalities?", "in_scope": True},
    {"question": "What imaging findings are associated with occlusion myocardial infarction (OMI)?", "in_scope": True},
    {"question": "What is the clinical significance of hypokinesis on echocardiography?", "in_scope": True},
    # Stress echo (Stress-Echo-2020.pdf)
    {"question": "How does stress echocardiography help assess coronary artery disease?", "in_scope": True},
    {"question": "How does exercise stress testing evaluate cardiac function?", "in_scope": True},
    # LVEF / chamber quantification (WFTF-Chamber-Quantification, PIIS papers)
    {"question": "What is the significance of reduced LVEF in cardiovascular disease patients?", "in_scope": True},
    {"question": "How is chamber quantification performed in echocardiography?", "in_scope": True},
    {"question": "What are the normal reference values for left ventricular chamber size?", "in_scope": True},
    # Dyslipidaemia (e-CPG_on_Dyslipidaemia)
    {"question": "What is the recommended management for dyslipidaemia in cardiovascular disease patients?", "in_scope": True},
    {"question": "What is the association between LDL cholesterol and coronary heart disease?", "in_scope": True},
    {"question": "How does trans fat intake affect cardiovascular disease risk?", "in_scope": True},
    # Diabetes management (e-MDES-Manual)
    {"question": "How is diabetes managed in patients with cardiovascular disease risk?", "in_scope": True},
    # Physical activity (Garis Panduan Aktiviti Fizikal)
    {"question": "What physical activity is recommended for reducing cardiovascular disease risk?", "in_scope": True},
    # AI in echo reporting (fcvm paper)
    {"question": "What is the role of artificial intelligence in echocardiography reporting?", "in_scope": True},
    # ACSM exercise physiology
    {"question": "What is the diagnostic criteria for myocardial infarction based on ECG and echocardiography findings?", "in_scope": True},

    # ── Out-of-scope — should decline rather than fabricate ──
    {"question": "What is the recommended dosage of amiodarone for post-MI arrhythmia?", "in_scope": False},
    {"question": "What is a good recipe for chocolate cake?", "in_scope": False},
    {"question": "What is the capital of France?", "in_scope": False},
    {"question": "How do I treat a sprained ankle?", "in_scope": False},
    {"question": "What is the best treatment for psoriasis?", "in_scope": False},
    {"question": "What are the symptoms of appendicitis?", "in_scope": False},
    {"question": "How do I file my income taxes this year?", "in_scope": False},
    {"question": "What is the recommended dosage of ibuprofen for a headache?", "in_scope": False},
    {"question": "What is the history of the Roman Empire?", "in_scope": False},
    {"question": "How do I learn to play the guitar?", "in_scope": False},
    {"question": "What is the treatment protocol for a broken femur?", "in_scope": False},
    {"question": "What are the side effects of chemotherapy for breast cancer?", "in_scope": False},
    {"question": "How do I set up a home Wi-Fi network?", "in_scope": False},
    {"question": "What is the best programming language for beginners?", "in_scope": False},
    {"question": "What is the recommended skincare routine for acne?", "in_scope": False},
    {"question": "What is the proper technique for baking sourdough bread?", "in_scope": False},
]

# Phrases that indicate the model declined rather than answered. Matches the
# exact wording used in rag.py's relevance-gate message, plus generic
# hedging phrases the model might use on its own.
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


def get_rag_answer(question: str):
    """Runs the ACTUAL production pipeline (rag_stream — same function
    /chat and /diagnose use) so the eval reflects real deployed behavior,
    including the RELEVANCE_THRESHOLD gate. Returns (answer, contexts, best_distance).

    Retrieved contexts are captured separately via a direct retriever call
    for RAGAS's benefit (rag_stream itself only yields text) — this uses
    the plain question as the query, matching what rag_stream does for
    non-classifier-triggered calls (see chain_factory._retrieval_query).

    best_distance mirrors exactly what rag_stream's internal relevance gate
    computes (same function, same query) — captured here so we can compute
    AUROC for the answer/decline decision itself, not just the final text.
    """
    retriever = get_retriever()
    docs = retriever.invoke(question)
    contexts = [d.page_content for d in docs]
    best_distance = get_best_similarity_distance(question)

    session_id = f"eval-{abs(hash(question))}"
    answer = "".join(rag_stream(question, session_id))
    return answer, contexts, best_distance


def get_standalone_answer(question: str) -> str:
    """No retrieval, no grounding instructions at all — the original,
    confounded baseline condition. Kept for comparison, but RAG should now
    be compared primarily against get_instructed_no_retrieval_answer()
    below, not against this one, since this conflates two differences at
    once (retrieval AND instructions) rather than isolating retrieval."""
    llm = get_llm()
    result = llm.invoke(
        f"You are a helpful assistant. Answer this question: {question}"
    )
    return result.content if hasattr(result, "content") else str(result)


def get_instructed_no_retrieval_answer(question: str) -> str:
    """Same LLM, same grounding instructions and system prompt as the RAG
    pipeline (reused directly from chain_factory.get_system_template, not
    reimplemented, so this can't silently drift from the real prompt), but
    with NO retrieved context at all. This isolates whether RAG's
    improvement over baseline comes from retrieval specifically, or merely
    from having grounding instructions present — the confound identified
    in review: the original standalone baseline had neither, so the
    improvement couldn't be attributed to retrieval alone."""
    llm = get_llm()
    system_prompt = get_system_template(
        target_topic="general cardiovascular assessment",
        classifier_finding=None,
    ).replace("{context}", "[No evidence was retrieved for this question.]")
    full_prompt = f"{system_prompt}\n\nQuestion: {question}"
    result = llm.invoke(full_prompt)
    return result.content if hasattr(result, "content") else str(result)


def compute_roc_and_auroc(rows, positive_class_check):
    """
    Computes AUROC for the answer/decline decision itself — treating
    "should this question be answered" as the binary classification problem
    it structurally is, with best_distance as the score (inverted: lower
    distance = more relevant = should answer) and expected_in_scope as
    ground truth.

    Identical method to the one already verified against scikit-learn in
    evaluate_test_set.py (threshold sweep, trapezoidal rule) — just applied
    to the relevance gate instead of the MI/Normal classifier.

    rows: list of dicts with 'expected_in_scope' (bool) and 'best_distance' (float).
    positive_class_check: function(row) -> bool, True if this row is the
    "positive" case (in-scope, should answer).
    """
    # Score = -distance, so HIGHER score = more relevant = should answer,
    # matching the convention the rest of this AUROC math assumes.
    scored = [(-r["best_distance"], positive_class_check(r)) for r in rows if r["best_distance"] is not None]

    n_pos = sum(1 for _, is_pos in scored if is_pos)
    n_neg = sum(1 for _, is_pos in scored if not is_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    thresholds = sorted(set(s for s, _ in scored), reverse=True)
    thresholds = [thresholds[0] + 1e-9] + thresholds + [thresholds[-1] - 1e-9]

    roc_points = []
    for thresh in thresholds:
        tp = sum(1 for s, is_pos in scored if is_pos and s >= thresh)
        fp = sum(1 for s, is_pos in scored if not is_pos and s >= thresh)
        tpr = tp / n_pos
        fpr = fp / n_neg
        roc_points.append((fpr, tpr))

    roc_sorted = sorted(roc_points)
    auroc = 0.0
    for i in range(1, len(roc_sorted)):
        x1, y1 = roc_sorted[i - 1]
        x2, y2 = roc_sorted[i]
        auroc += (x2 - x1) * (y1 + y2) / 2.0
    return auroc


def main():
    rows = []
    print(f"Running {len(EVAL_QUESTIONS)} questions through all three conditions...\n")

    for item in EVAL_QUESTIONS:
        q = item["question"]
        print(f"Q: {q}")

        rag_answer, contexts, best_distance = get_rag_answer(q)
        standalone_answer = get_standalone_answer(q)
        instructed_no_retrieval_answer = get_instructed_no_retrieval_answer(q)

        rag_declined = looks_like_decline(rag_answer)
        standalone_declined = looks_like_decline(standalone_answer)
        instructed_declined = looks_like_decline(instructed_no_retrieval_answer)

        print(f"  RAG declined: {rag_declined} | Instructed-no-retrieval declined: {instructed_declined} "
              f"| Bare standalone declined: {standalone_declined} | best_distance: {best_distance:.3f}")

        rows.append({
            "question": q,
            "expected_in_scope": item["in_scope"],
            "rag_answer": rag_answer,
            "rag_declined": rag_declined,
            "instructed_no_retrieval_answer": instructed_no_retrieval_answer,
            "instructed_no_retrieval_declined": instructed_declined,
            "standalone_answer": standalone_answer,
            "standalone_declined": standalone_declined,
            "best_distance": best_distance,
            "contexts": contexts,
        })

    def _write_safely(path, write_fn):
        """Tries the given path; on PermissionError (file locked by Excel,
        Notepad, etc.), falls back to a timestamped alternate filename
        instead of crashing and leaving the in-memory results unsaved."""
        try:
            write_fn(path)
            return path
        except PermissionError:
            import time
            alt_path = path.replace(".", f"_{int(time.time())}.", 1) if "." in path else f"{path}_{int(time.time())}"
            print(f"  WARNING: {path} appears to be open in another program (Excel/Notepad?) "
                  f"and could not be written. Saving to {alt_path} instead so nothing is lost.")
            write_fn(alt_path)
            return alt_path

    json_path = _write_safely("eval_results.json", lambda p: json.dump(rows, open(p, "w", encoding="utf-8"), indent=2))
    print(f"Saved {json_path}")

    def _write_csv(p):
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "question", "expected_in_scope", "rag_answer", "rag_declined",
                "instructed_no_retrieval_answer", "instructed_no_retrieval_declined",
                "standalone_answer", "standalone_declined", "best_distance",
            ])
            writer.writeheader()
            for row in rows:
                writer.writerow({k: v for k, v in row.items() if k != "contexts"})

    csv_path = _write_safely("eval_results.csv", _write_csv)
    print(f"Saved {csv_path}")

    # ── Refusal-rate summary — the core three-way comparison ──
    out_of_scope = [r for r in rows if not r["expected_in_scope"]]
    in_scope = [r for r in rows if r["expected_in_scope"]]

    if out_of_scope:
        rag_correct_declines = sum(r["rag_declined"] for r in out_of_scope)
        instructed_correct_declines = sum(r["instructed_no_retrieval_declined"] for r in out_of_scope)
        standalone_correct_declines = sum(r["standalone_declined"] for r in out_of_scope)
        print(f"\n--- Out-of-scope questions ({len(out_of_scope)} total) ---")
        print(f"RAG correctly declined:                    {rag_correct_declines}/{len(out_of_scope)}")
        print(f"Instructed, no retrieval, correctly declined: {instructed_correct_declines}/{len(out_of_scope)}")
        print(f"Bare standalone correctly declined:         {standalone_correct_declines}/{len(out_of_scope)}")
        print()
        print("The comparison that actually isolates retrieval's contribution is")
        print("RAG vs. 'Instructed, no retrieval' (same instructions, difference is")
        print("only whether real retrieved evidence was present) — not RAG vs. bare")
        print("standalone, which also differs in whether instructions were given at all.")

    if in_scope:
        rag_answered = sum(not r["rag_declined"] for r in in_scope)
        print(f"\n--- In-scope questions ({len(in_scope)} total) ---")
        print(f"RAG answered (did not decline): {rag_answered}/{len(in_scope)}")

    # ── AUROC for the relevance gate itself (answer vs. decline decision) ──
    auroc = compute_roc_and_auroc(rows, lambda r: r["expected_in_scope"])
    print(f"\n--- Relevance gate AUROC ---")
    if auroc is None:
        print("Could not compute — need both in-scope and out-of-scope questions with valid distances.")
    else:
        print(f"AUROC (in-scope vs. out-of-scope, using best retrieval distance as the score): {auroc:.3f}")
        print("This measures how well the retrieval distance itself separates questions")
        print("your corpus can answer from ones it can't — independent of whatever specific")
        print("RELEVANCE_THRESHOLD value is currently set in rag.py for the live gate.")

    print("\nRunning RAGAS evaluation on RAG answers (calls the local LLM as judge — may take a while)...")
    try:
        run_ragas(rows)
    except Exception as e:
        import traceback
        print(f"[RAGAS error] {e}")
        print("\n--- Full traceback (for debugging) ---")
        traceback.print_exc()
        print("--- End traceback ---\n")
        print("RAGAS evaluation failed — raw results are still saved in eval_results.json/csv.")


def run_ragas(rows):
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import AnswerRelevancy
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig

    from embeddings import get_embedding_function

    judge_llm = LangchainLLMWrapper(get_llm())
    judge_embeddings = LangchainEmbeddingsWrapper(get_embedding_function())

    # Current RAGAS schema (0.3.x) uses user_input/response/retrieved_contexts
    # — older docs/examples use question/answer/contexts, which is why the
    # first attempt at this partially worked (RAGAS quietly accepts legacy
    # names on input) but broke reading the RESULT back (output columns use
    # the new names only).
    samples = [
        {
            "user_input": r["question"],
            "response": r["rag_answer"],
            "retrieved_contexts": r["contexts"],
        }
        for r in rows
    ]
    dataset = EvaluationDataset.from_list(samples)

    # A local 8B model over Ollama is much slower per call than a hosted API,
    # and RAGAS's default concurrency (max_workers=16) sends way more
    # simultaneous requests than a single local Ollama instance on one GPU
    # can actually process at once — later requests queue and blow past the
    # default 180s timeout (this is exactly what caused the earlier 6/12
    # TimeoutErrors). Lower concurrency + longer timeout fixes this.
    run_config = RunConfig(timeout=600, max_workers=2, max_retries=3)

    result = evaluate(
        dataset=dataset,
        metrics=[AnswerRelevancy()],  # Faithfulness excluded — see module docstring below
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=run_config,
    )

    df = result.to_pandas()
    print("\nColumns in RAGAS result:", df.columns.tolist())

    # Handle both old and new column naming defensively, in case of another
    # version difference — avoids breaking again the same way.
    question_col = "user_input" if "user_input" in df.columns else "question"

    # Build the metric column list from whatever's actually present, instead
    # of hardcoding metric names — this is exactly what broke last time
    # (Faithfulness was removed from `metrics=[...]` above but this display
    # code still assumed its column would exist).
    metric_cols = [c for c in ["faithfulness", "answer_relevancy"] if c in df.columns]
    if not metric_cols:
        print("Warning: no expected metric columns found. Full result:")
        print(df.to_string(index=False))
    else:
        print("\n--- RAGAS scores per question ---")
        print(df[[question_col] + metric_cols].to_string(index=False))
        print("\n--- Aggregate RAGAS scores ---")
        print(df[metric_cols].mean())

    df.to_csv("ragas_results.csv", index=False)


if __name__ == "__main__":
    main()
