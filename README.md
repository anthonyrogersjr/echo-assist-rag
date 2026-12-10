# Echo Assist: Retrieval-Augmented Chatbot for Echocardiography-Assisted CVD Assessment

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-ee4c2c) ![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688) ![RAG](https://img.shields.io/badge/RAG-BGE--M3%20%7C%20ChromaDB%20%7C%20Llama3-purple)

**Echo Assist** is an end-to-end clinical decision-support prototype combining a **ResNet18 echocardiogram video classifier** (Myocardial Infarction vs. Normal) with an **evidence-grounded Retrieval-Augmented Generation (RAG) pipeline** and a dual-role (**Doctor / Patient**) web interface.

> **Disclaimer:** Research prototype developed for a Master of Bioinformatics dissertation at Universiti Malaya (2026). Intended for evidence retrieval and clinical explanation support—not autonomous clinical diagnosis.

---

## Key Engineering & Research Highlights

* **End-to-End Multimodal Clinical Pipeline:** Processes raw Apical 4-Chamber (A4C) DICOM echocardiogram videos via per-frame indexed decoding (`pydicom`), averages frame-level softmax probabilities across 16 sampled frames, and injects the prediction as an isolated, explicitly labeled clinical signal into the RAG prompt.
* **Leakage-Free Patient-Level Evaluation:** Stratified across **984 distinct patients (2,909 DICOM videos)** from MIMIC-IV-ECHO with verified zero patient overlap across train, validation, and held-out test splits. Decision thresholds were tuned strictly on validation data (`threshold = 0.60`) before single-pass evaluation on the held-out test set.
* **Programmatic Anti-Hallucination Guardrails:**
  * **Pre-LLM Similarity Gate (`distance <= 0.80`):** Rejects out-of-domain queries prior to generation (**AUROC = 1.000**; **16/16** out-of-scope refusals vs. **0/16** for a bare standalone LLM).
  * **Three-Way Ablation Proof:** Demonstrated that removing the relevance gate while keeping identical grounding prompts and retrieved context dropped out-of-scope refusals to **0/16**, proving programmatic verification—not prompting alone—drives dependable refusal.
  * **Non-LLM Citation Verifier:** Automatically detects missing citations, out-of-range `[Source N]` indices, and fabricated URLs, triggering a targeted corrective retry or appending a verification warning.
* **Quantitative Explainability & Probability Calibration:** Validated Grad-CAM spatial attention via batch occlusion perturbation across **8,727 frames / 984 patients** ($p = 8.95 \times 10^{-28}$) and evaluated confidence reliability via Brier score (**0.098**) and Expected Calibration Error (**0.067**).

---

## System Architecture

```text
[Clinical Guidelines & Literature] --> Chunking (800 words, 100 overlap) --> BGE-M3 --> ChromaDB
                                                                                        |
[DICOM Echo Video (.dcm)] --> ResNet18 Classifier (MI / Normal) --> Labeled Signal -----+--> TopicBoostedRetriever (Top-15 -> Top-5)
                                                                                        |               |
                                                                                        v               v
                                                                                Similarity Gate (<= 0.80)
                                                                                        |
                                                                                        v
                                                                          Local Llama-3 (Grounded Prompt)
                                                                                        |
                                                                                        v
                                                                         Mechanical Citation Verifier --> FastAPI SSE --> Doctor/Patient UI
```

---

## Evaluation Results

### 1. MI vs. Normal Video Classifier (Held-Out Test Set, n = 471 Videos)
Evaluated at the validation-locked threshold (`0.60`) with **2,000-iteration patient-level bootstrap 95% confidence intervals**:

| Metric | Point Estimate | 95% Patient-Level Bootstrap CI |
| :--- | :---: | :---: |
| **AUROC** | **0.859** | — |
| **PR-AUC (Average Precision)** | **0.961** | — |
| **Sensitivity (MI Recall)** | **0.910** | `[0.869, 0.945]` |
| **Specificity (Normal Recall)** | **0.563** | `[0.409, 0.708]` |
| **MI Precision (PPV)** | **0.922** | `[0.874, 0.959]` |
| **Balanced Accuracy** | **0.737** | `[0.659, 0.815]` |
| **Brier Score / ECE** | **0.098 / 0.067** | — |

| ROC & Precision-Recall Curves | Probability Calibration |
| :---: | :---: |
| ![ROC Curve](assets/roc_curve.png) | ![Reliability Diagram](assets/reliability_diagram.png) |

### 2. RAG Hallucination & Ablation Study (32 Evaluation Queries)

| System Configuration | Out-of-Scope Correctly Declined | In-Scope Answered | Mean Answer Relevancy (RAGAS) |
| :--- | :---: | :---: | :---: |
| **Bare Standalone LLM** (No retrieval, no rules) | 0 / 16 (0%) | 16 / 16 | — |
| **Instructed LLM, No Retrieval** (Rules only) | 3 / 16 (18.8%) | 16 / 16 | — |
| **Ungated RAG** (Rules + weak context, no gate) | 0 / 16 (0%) | 16 / 16 | — |
| **Full Gated RAG Pipeline** (Gate + TopicBoost + Verifier) | **16 / 16 (100%)** | **15 / 16 (93.8%)** | **0.888** |

---

## Quickstart

### 1. Prerequisites
* Python 3.12+
* [Ollama](https://ollama.com/) installed locally with Llama 3 pulled:
  ```bash
  ollama pull llama3
  ```

### 2. Installation
```bash
git clone https://github.com/anthonyrogersjr/echo-assist-rag.git
cd echo-assist-rag

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
copy .env.example .env
```

### 3. Ingest Clinical Literature & Start Server
```bash
# Ingest echocardiography guidelines & CVD PDFs into ChromaDB
python scripts/ingest.py path/to/clinical_pdfs/

# Launch FastAPI server
uvicorn app.main:app --reload
```
Open `frontend/index.html` in your browser to use the **Doctor** or **Patient** diagnostic interface, or visit `http://127.0.0.1:8000/docs` for the interactive Swagger API.

### 4. Run Automated Tests
```bash
pytest tests/
```
